"""Prepare explicit, unpadded FlashAR conditions and target VQ grids."""
from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import multiprocessing
import os
import re
from pathlib import Path
import sys
import time

# Direct execution can expose wm_fsdp/tokenizers as a top-level package and
# shadow Hugging Face's ``tokenizers`` dependency.
_TRAINING_SRC = Path(__file__).resolve().parents[1]
if sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)
if str(_TRAINING_SRC) not in sys.path:
    sys.path.insert(0, str(_TRAINING_SRC))

import numpy as np
from PIL import Image, ImageOps
import torch

from xr_u0_ar.image_tokens import format_image_string
from xr_u0_ar.task_prompts import T2I_PROMPT_TEMPLATE, T2I_UNCOND_PROMPT
from wm_fsdp.file_io import read_file_bytes, PreadFile, BoundedWriteFile
from wm_fsdp.flashar_data import current_condition_contract, token_cache_identity, reference_required

def sha(data):
    return hashlib.sha256(data).hexdigest()


def save_current_tokens(value, path):
    with BoundedWriteFile(path) as stream:
        torch.save(value, stream)
        stream.flush()
        import os
        os.fsync(stream.fileno())


def load_current_partition(path):
    # The shared mount can briefly expose zero-filled pages after a rename.
    # Reopen sealed parts instead of treating an invisible ZIP as legacy data.
    for attempt in range(20):
        try:
            with PreadFile(path) as stream:
                if stream.read(4) != b"PK\x03\x04":
                    raise OSError("Encoding token file is not yet visible on the shared mount: " + str(path))
                stream.seek(0)
                return torch.load(stream, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, EOFError):
            if attempt == 19:
                raise
            time.sleep(.5)


def select_transfer(pool, seed, task_count=8, train_per_episode=16, eval_per_episode=4):
    by_task = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in pool:
        if row["sample_id"] in seen:
            continue
        seen.add(row["sample_id"])
        task = "/".join(row["episode_id"].split("/")[:2])
        by_task[task][row["episode_id"]].append(row)
    def order(value):
        return sha(f"{seed}:{value}".encode())
    eligible = {task: episodes for task, episodes in by_task.items()
                if sum(len(rows) >= eval_per_episode for rows in episodes.values()) >= 3}
    base = sorted([task for task in eligible if task.startswith("base/")], key=order)
    ood = sorted([task for task in eligible if task.startswith("ood/")], key=order)
    chosen = base[:task_count // 2] + ood[:task_count - task_count // 2]
    if len(chosen) < task_count:
        chosen += [task for task in sorted(eligible, key=order) if task not in chosen][:task_count-len(chosen)]
    if not chosen:
        raise ValueError("No tasks have three distinct episodes in the candidate pool")
    selected = []
    for task in chosen:
        episodes = sorted([ep for ep, rows in eligible[task].items()
                           if len(rows) >= eval_per_episode], key=order)[:3]
        for index, episode in enumerate(episodes):
            split = "eval" if index == 2 else "train"
            limit = eval_per_episode if split == "eval" else train_per_episode
            rows = sorted(eligible[task][episode], key=lambda row: order(row["sample_id"]))[:limit]
            selected.extend([{**row, "split": split} for row in rows])
    return selected


def validate_transfer(row):
    expected_views = ["top_camera", "left_arm_camera", "right_arm_camera"]
    if row["view_layout"]["order"] != expected_views:
        raise ValueError(f"Unexpected camera order: {row['sample_id']}")
    refs = row["reference_inputs"]
    if len(refs) != 2 or [r["modality"] for r in refs] != ["rgb", "depth"]:
        raise ValueError("Transfer condition order must be appearance RGB, then depth")
    if refs[0]["controls_output_shape"] or not refs[1]["controls_output_shape"]:
        raise ValueError("Only depth may control output geometry")
    t, r = int(row["target_frame"]), int(row["reference_frame"])
    if t == r:
        raise ValueError("Reference and target must come from different times")
    paths = [refs[0]["path"], refs[1]["path"], row["target_image"]]
    for path in paths:
        if "/" + row["episode_id"] + "/" not in path:
            raise ValueError("Condition and target episode identities disagree")
    variant = row["target_variant"]
    for path in [paths[0], paths[2]]:
        if f"/rgb/{variant}/triptych/" not in path:
            raise ValueError("Reference and target appearance variants disagree")
    for path, frame in zip(paths, [r, t, t]):
        if Path(path).name != f"frame_{frame:06d}.png":
            raise ValueError("Declared time and image filename disagree")
    if sha(row["raw_prompt"].encode()) != row["raw_prompt_sha256"]:
        raise ValueError("Archived prompt hash mismatch")
    return paths


def transfer_prefixes(row, image_strings, bos, anchor):
    """Match the existing RoboTwin raw renderer, including its CFG condition."""
    marker = row["visual_placeholder"]
    supervised_start = row["supervised_start"]
    prefix = row["text_prompt"].split(supervised_start, 1)[0]
    if prefix.count(marker) != len(image_strings):
        raise ValueError("Condition placeholder count does not match typed references")
    condition = prefix
    for value in image_strings:
        condition = condition.replace(marker, value, 1)
    condition = ("" if condition.startswith(bos) else bos) + condition + supervised_start + anchor
    if not row.get("text_conditioning", True):
        return condition, condition
    if row.get("uncond_prompt") is not None:
        unconditional = row["uncond_prompt"]
        for value in image_strings:
            unconditional = unconditional.replace(marker, value, 1)
        unconditional = unconditional.replace(marker, "")
        unconditional = ("" if unconditional.startswith(bos) else bos) + unconditional.rstrip()
        return condition, unconditional + anchor
    # A leading lazy wildcard makes a no-match search over JSON prompts quadratic.
    # Locate the same first label directly; strip preserves the legacy CFG text.
    match = re.search(r"Scene Description:|Instruction:|Robot Arm Type:|Image Style:", prefix)
    text = prefix[:match.start()].strip() if match else prefix.strip().split("\n")[0]
    text = text.removeprefix(bos).strip()
    robot = re.search(r"(Robot Arm Type:[^.]*\.)\s*", prefix)
    if robot:
        text = f"{text} {robot.group(1).strip()}".strip()
    view = "<|extra_10|>" in prefix
    if view:
        text = f"{text} <|extra_10|>".strip()
    unconditional = bos + text + "".join(image_strings) + ("<|extra_11|>" if view else "")
    return condition, unconditional + supervised_start + anchor


def file_sha256(path):
    digest = hashlib.sha256()
    with PreadFile(path) as stream:
        while block := stream.read(512 * 1024):
            digest.update(block)
    return digest.hexdigest()


def select_current_frames(path, seed, eval_groups_per_task=1, expected_frame_pairs=41734,
                          input_modality="depth_selected_u8", *, runtime_prompt_dir=None, text_conditioning=True,
                          reference_pairings=None):
    """Use published external pairs, or retain the historical own-first-frame view."""
    from transfer_data.core import rows
    from transfer_data.frame_contract import transfer_samples
    frames = list(rows(path))
    if len(frames) != expected_frame_pairs or any(frame["dataset"] != "robotwin" for frame in frames):
        raise ValueError("Current RoboTwin frame-pool identity/cardinality mismatch")
    if len({frame["id"] for frame in frames}) != len(frames):
        raise ValueError("Duplicate current frame IDs")
    tasks = defaultdict(set)
    for frame in frames:
        tasks[frame["clean_id"].rsplit("/", 1)[0]].add(frame["split_group"])
        if frame["camera_order"] != current_condition_contract()["camera_order"] or frame["grid_hw"] != [15, 60] or frame["view_size_wh"] != [320, 240]:
            raise ValueError("Current RoboTwin cameras or native geometry mismatch")
    if reference_pairings is not None:
        from collections import Counter
        from transfer_data.robotwin.reference_pairs import expand_samples, load_pairings
        pairings = load_pairings(reference_pairings)
        counts = Counter(frame["clean_id"] for frame in frames)
        first_counts = Counter(frame["clean_id"] for frame in frames if frame["source_index"] == 0)
        if (set(counts) != set(pairings) or any(counts[eid] != p["prepared_frame_count"] or first_counts[eid] != 1
                                               for eid, p in pairings.items())):
            raise ValueError("Reference pairings belong to a different target frame pool")
        samples = transfer_samples(frames, appearance="clean/rgb", reference="first", input_modality=input_modality,
                                   runtime_prompt_dir=runtime_prompt_dir, text_conditioning=text_conditioning)
        return list(expand_samples(samples, pairings))
    if eval_groups_per_task < 1 or any(len(groups) <= eval_groups_per_task for groups in tasks.values()):
        raise ValueError("Each task needs disjoint train and eval Clean groups")
    holdout = {group for groups in tasks.values() for group in sorted(groups, key=lambda value: sha(f"{seed}:{value}".encode()))[:eval_groups_per_task]}
    samples = list(transfer_samples(frames, appearance="clean/rgb", reference="first", input_modality=input_modality,
                                    runtime_prompt_dir=runtime_prompt_dir, text_conditioning=text_conditioning))
    from transfer_data.core import digest
    for sample in samples:
        sample["split"] = "eval" if sample["split_group"] in holdout else "train"
        sample.pop("sample_binding_sha256")
        sample["sample_binding_sha256"] = digest(sample)
    return samples


def frozen_visual_ids(vq, tensor):
    """Return the frozen IBQ IDs, without materializing unused quantized images.

    Softmax preserves the maximum except for floating-point rounding of nearly
    equal logits. Keep the original softmax/max for those cases (and nonfinite
    logits); exact ties use the same first-index rule. Other tokenizer variants
    continue through their original encode method.
    """
    quantizer = getattr(vq, "quantize", None)
    if quantizer is None:
        return vq.encode(tensor)[2][-1]
    from xr_u0_ar.vision_tokenizer.modules.vqvae.quantize import IndexPropagationQuantize
    if (not isinstance(quantizer, IndexPropagationQuantize) or vq.training or quantizer.training
            or quantizer.remap is not None or tensor.dtype != torch.float32
            or quantizer.embedding.weight.dtype != torch.float32 or quantizer.n_e < 2
            or torch.is_autocast_enabled(tensor.device.type)):
        return vq.encode(tensor)[2][-1]
    hidden = vq.quant_conv(vq.encoder(tensor))
    embedding = quantizer.embedding.weight
    if quantizer.l2_normalize:
        hidden = torch.nn.functional.normalize(hidden, dim=1)
        embedding = torch.nn.functional.normalize(embedding, dim=1)
    logits = torch.einsum("b d h w, n d -> b n h w", hidden, embedding)
    # A contiguous class dimension also avoids the expensive strided reduction.
    candidates = logits.movedim(1, -1).contiguous()
    largest = candidates.topk(2, dim=-1).values
    indices = candidates.max(dim=-1).indices
    margin = largest[..., 0] - largest[..., 1]
    uncertain = (~torch.isfinite(largest[..., 0])) | ((margin > 0) & (margin <= 1e-5))
    if bool(uncertain.any()):
        original = torch.nn.functional.softmax(logits, dim=1).max(dim=1).indices
        indices = torch.where(uncertain, original, indices)
    return indices.reshape(-1)


def encode_current_canvas(sample, locator, role, vq, encoder_identity, cache, device, vocab, offset,
                          token_memo=None, locator_memo=None, visual_cache=None, source_frames_sha256=None,
                          reuse_token_cache=None):
    """Read lossless native arrays; cache identities include the selected contract."""
    from transfer_data.current_frames import load_canvas
    grid = tuple(sample.get("grid_hw", (15, 60)))
    canvas_hw = (grid[0] * 16, grid[1] * 16)
    if role == "geometry" and sample.get("input_modality") == "gray_mean" and locator["dataset"] != "gray_mean":
        raise ValueError("Current gray_mean must come from a single-channel HDF5 gray locator")
    if role == "geometry" and sample.get("input_modality") == "rgb" and locator["dataset"] != "rgb":
        raise ValueError("Current RGB must come from an HDF5 RGB locator")
    locator_key = json.dumps(locator, sort_keys=True)
    remembered = locator_memo.get(locator_key) if locator_memo is not None else None
    locator_path = None
    if visual_cache is not None and source_frames_sha256 is not None:
        locator_binding = {"vq": encoder_identity["vq"], "frames_sha256": source_frames_sha256, "locator": locator,
                           "execution": "frozen-ibq-ids-fp32-near-tie-fallback"}
        locator_path = Path(visual_cache) / (sha(json.dumps(locator_binding, sort_keys=True).encode()) + "-locator.pt")
        if remembered is None and locator_path.exists():
            entry = load_current_partition(locator_path)
            if entry["binding"] != locator_binding or entry["token_sha256"] != sha(entry["raw"].numpy().tobytes()):
                raise ValueError("Frame-index-bound visual locator cache mismatch")
            remembered = (entry["pixels_sha256"], entry["raw"])
    array = None
    if remembered is None:
        array = load_canvas(locator)
        if role == "geometry" and sample.get("input_modality") == "gray_mean" and (locator["dataset"] != "gray_mean" or array.ndim != 2):
            raise ValueError("Current gray_mean must come from a single-channel HDF5 gray locator")
        if array.dtype != np.uint8 or array.shape[:2] != canvas_hw:
            raise ValueError("Current input must match its native uint8 canvas")
        if role == "geometry" and sample.get("input_modality") == "rgb" and array.shape != (*canvas_hw, 3):
            raise ValueError("Current RGB must preserve three native channels")
        if array.ndim == 2:
            array = np.repeat(array[:, :, None], 3, axis=2)
        if array.shape != (*canvas_hw, 3):
            raise ValueError("Current input must have three RGB channels")
        pixels = sha(array.tobytes())
    else:
        pixels, remembered_raw = remembered
    identity, binding = token_cache_identity(sample, locator, role, encoder_identity, pixels)
    memo_key = (sha(json.dumps(encoder_identity, sort_keys=True).encode()), grid, pixels)
    path = cache / (identity + ".pt")
    read_path = path
    if not path.exists() and reuse_token_cache is not None:
        seeds=reuse_token_cache if isinstance(reuse_token_cache,(list,tuple)) else [reuse_token_cache]
        read_path=next((Path(seed)/path.name for seed in seeds if (Path(seed)/path.name).is_file()),path)
    if read_path.exists():
        entry = load_current_partition(read_path)
        if entry.get("binding") != binding:
            raise ValueError("Stale current visual-token cache")
        raw = entry["raw"]
        if entry.get("token_sha256") != sha(raw.numpy().tobytes()):
            raise ValueError("Current visual-token cache checksum mismatch")
    else:
        raw = remembered_raw if remembered is not None else token_memo.get(memo_key) if token_memo is not None else None
        visual_path = None
        if visual_cache is not None:
            visual_binding = {"vq": encoder_identity["vq"], "pixels_sha256": pixels, "grid_hw": list(grid),
                              "execution": "frozen-ibq-ids-fp32-near-tie-fallback"}
            visual_path = Path(visual_cache) / (sha(json.dumps(visual_binding, sort_keys=True).encode()) + ".pt")
            if raw is None and visual_path.exists():
                entry = load_current_partition(visual_path)
                raw = entry["raw"]
                if entry["binding"] != visual_binding or entry["token_sha256"] != sha(raw.numpy().tobytes()):
                    raise ValueError("Shared frozen visual-token cache binding/checksum mismatch")
        if raw is None:
            with torch.inference_mode():
                tensor = torch.from_numpy(array.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)
                raw = frozen_visual_ids(vq, tensor).reshape(grid).long().cpu().clone()
        if int(raw.min()) < 0 or int(raw.max()) >= vocab - offset:
            raise ValueError("Current VQ tokens violate the visual vocabulary")
        if visual_path is not None and not visual_path.exists():
            visual_temporary = visual_path.with_name(visual_path.name + f".{os.getpid()}.partial")
            torch.save({"binding": visual_binding, "raw": raw, "token_sha256": sha(raw.numpy().tobytes())}, visual_temporary)
            visual_temporary.replace(visual_path)
        temporary = path.with_name(path.name + f".{os.getpid()}.partial")
        torch.save({"binding": binding, "raw": raw, "token_sha256": sha(raw.numpy().tobytes())}, temporary)
        temporary.replace(path)
    if raw.dtype != torch.long or raw.shape != grid or int(raw.min()) < 0 or int(raw.max()) >= vocab - offset:
        raise ValueError("Current VQ tokens violate the native grid or visual vocabulary")
    if locator_path is not None and not locator_path.exists():
        temporary = locator_path.with_name(locator_path.name + f".{os.getpid()}.partial")
        torch.save({"binding": locator_binding, "pixels_sha256": pixels, "raw": raw,
                    "token_sha256": sha(raw.numpy().tobytes())}, temporary)
        temporary.replace(locator_path)
    if token_memo is not None:
        # Identical pixels under the same frozen encoder have identical IDs.
        # Persistent entries still receive their full per-sample bindings.
        token_memo[memo_key] = raw
        token_memo.move_to_end(memo_key)
        if len(token_memo) > 1024:
            token_memo.popitem(last=False)
    if locator_memo is not None:
        locator_memo[locator_key] = (pixels, raw)
        locator_memo.move_to_end(locator_key)
        if len(locator_memo) > 8192:
            locator_memo.popitem(last=False)
    return raw, identity


def partition_current_samples(samples, workers):
    """Keep each complete Clean group on one encoder, balancing frame counts."""
    if workers < 1:
        raise ValueError("At least one encoding worker is required")
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[sample["split_group"]].append((index, sample))
    partitions = [[] for _ in range(workers)]
    for group in groups.values():
        partitions[min(range(workers), key=lambda rank: len(partitions[rank]))].extend(group)
    return partitions


def cached_prefix_ids(prefix, images, tokenizer, memo):
    """Image blocks begin/end with special tokens, so text boundaries are preserved."""
    fragments = []
    for image in images:
        text, prefix = prefix.split(image, 1)
        fragments.extend((text, image))
    fragments.append(prefix)
    encoded = []
    for fragment in fragments:
        if fragment not in memo:
            memo[fragment] = torch.tensor(tokenizer.encode(fragment, add_special_tokens=False), dtype=torch.long)
        memo.move_to_end(fragment)
        encoded.append(memo[fragment])
        if len(memo) > 4096:
            memo.popitem(last=False)
    return torch.cat(encoded)


def encode_current_partition(indexed_samples, checkpoint, vq_path, device, encoder_identity,
                             condition_contract, cache, progress_path, part_path=None, visual_cache=None,
                             source_frames_sha256=None, reuse_token_cache=None):
    from transfer_data.core import write_json
    from xr_u0_ar.utils import build_text_tokenizer
    from xr_u0_ar.vision_tokenizer import build_vision_tokenizer
    if torch.device(device).type == "cuda":
        torch.cuda.set_device(device)
    tokenizer = build_text_tokenizer(checkpoint, local_files_only=True)
    model_config = json.loads(read_file_bytes(Path(checkpoint) / "config.json"))
    offset, vocab = int(model_config["visual_token_offset"]), int(model_config["vocab_size"])
    vq = build_vision_tokenizer("ibq", vq_path, device=device, local_files_only=True).eval().requires_grad_(False)
    records, token_memo, locator_memo, image_memo = [], OrderedDict(), OrderedDict(), OrderedDict()
    prefix_memo = OrderedDict()
    started = time.monotonic()
    for index, sample in indexed_samples:
        height, width = sample.get("grid_hw", (15, 60))
        anchor = f"{tokenizer.boi_token}{height}*{width}{tokenizer.img_token}"
        current_key = "gray" if sample.get("input_modality") == "gray_mean" else "rgb" if sample.get("input_modality") == "rgb" else "depth"
        reference_present = sample.get('runtime_conditions', {}).get('reference', True)
        if not reference_present and reference_required(sample):
            raise ValueError('Camera conversion requires a reference defining the target viewpoint')
        roles = ([('ref', 'appearance')] if reference_present else []) + [(current_key, 'geometry'), ('gt', 'target')]
        encoded = [encode_current_canvas(sample, sample[key], role, vq, encoder_identity, cache, device, vocab, offset,
                                         token_memo, locator_memo, visual_cache, source_frames_sha256,
                                         reuse_token_cache=reuse_token_cache)
                   for key, role in roles]
        images = []
        for raw, identity in encoded[:-1]:
            if identity not in image_memo:
                image_memo[identity] = format_image_string(tokenizer, raw)
            image_memo.move_to_end(identity)
            images.append(image_memo[identity])
            if len(image_memo) > 4096:
                image_memo.popitem(last=False)
        prefix, unconditional = transfer_prefixes(sample, images, tokenizer.bos_token, anchor)
        prefix_ids = cached_prefix_ids(prefix, images, tokenizer, prefix_memo)
        uncond_ids = cached_prefix_ids(unconditional, images, tokenizer, prefix_memo)
        context_limit = min(8192, int(model_config["max_position_embeddings"]))
        condition_length = max(prefix_ids.numel(), uncond_ids.numel())
        if condition_length + height * width > context_limit:
            raise ValueError("Current sample exceeds the context; no truncation allowed")
        records.append((index, {"id": sample["id"], "split": sample["split"], "split_group": sample["split_group"],
                        "episode_id": sample["episode_id"], "source_dataset": sample["source_dataset"], "height": height, "width": width,
                        "prefix_ids": prefix_ids, "uncond_ids": uncond_ids,
                        "target_ids": encoded[-1][0].reshape(-1) + offset,
                        "condition_contract": sample.get("condition_contract", condition_contract), "sample_binding_sha256": sample["sample_binding_sha256"],
                        "prompt_sha256": sample["prompt_sha256"], current_key: sample[current_key], "gt": sample["gt"],
                        "reference_present": reference_present,
                        "token_cache_ids": [identity for _, identity in encoded]}))
        if reference_present:
            records[-1][1]['ref'] = sample['ref']
        if "text_prompt_without_reference" in sample:
            if reference_required(sample):
                # Camera conversion has no valid reference-free request. Its
                # explicit keep-reference prompt retains both visual slots.
                records[-1][1]['prefix_without_reference_ids'] = prefix_ids
            else:
                absent = {**sample, "text_prompt": sample["text_prompt_without_reference"],
                          "uncond_prompt": sample["text_prompt_without_reference"].split(sample["supervised_start"])[0] + sample["supervised_start"]}
                absent_images = images[1:] if reference_present else images
                no_ref, _ = transfer_prefixes(absent, absent_images, tokenizer.bos_token, anchor)
                records[-1][1]["prefix_without_reference_ids"] = cached_prefix_ids(no_ref, absent_images, tokenizer, prefix_memo)
            records[-1][1]["sample_weight"] = 1.0
        if current_key in ("gray", "rgb"):
            records[-1][1]["input_modality"] = sample["input_modality"]
        from wm_fsdp.edit_classification import compiled_edit_supervision
        records[-1][1].update(compiled_edit_supervision(sample))
        # Prefix-end readout is already the classifier default. Do not persist a
        # stale index here: older recipes may replace their prefix during ref dropout.
        if "runtime_prompt_binding" in sample:
            records[-1][1]["runtime_prompt_binding"] = sample["runtime_prompt_binding"]
            from .short_history_prompt import CAMERA_PROMPT_VERSION
            if sample['runtime_prompt_binding']['version'] in ('sim-mid-camera-v1',CAMERA_PROMPT_VERSION):
                records[-1][1]['runtime_conditions'] = sample['runtime_conditions']
                if sample['runtime_prompt_binding']['version'] == CAMERA_PROMPT_VERSION:
                    records[-1][1].update(memory_count=sample['memory_count'],history_contract=sample['history_contract'],
                                          edit_readout_index=prefix_ids.numel()-1)
        for key in ("category", "target_frame_id", "reference_episode_id", "reference_selection", "reference_sampling_seed",
                    "training_mode", "input_form", "classification_evidence"):
            if key in sample:
                records[-1][1][key] = sample[key]
        if not sample.get("text_conditioning", True):
            records[-1][1]["text_conditioning"] = False
        if len(records) % 100 == 0 or len(records) == len(indexed_samples):
            progress = {"encoded_frames": len(records), "total": len(indexed_samples), "device": device,
                        "encoding_seconds": time.monotonic() - started}
            write_json(progress_path, progress)
            print(json.dumps(progress), flush=True)
    if part_path is None:
        return records
    temporary = part_path.with_suffix(".partial")
    save_current_tokens(records, temporary)
    temporary.replace(part_path)
    return str(part_path)


def merge_current_partitions(parts, expected_count):
    indexed = [row for part in parts for row in part]
    indexed.sort(key=lambda row: row[0])
    if [index for index, _ in indexed] != list(range(expected_count)):
        raise ValueError("Encoding partitions lost or duplicated source samples")
    return [record for _, record in indexed]


def reuse_current_records(path, samples, summary):
    """Reuse sealed records with identical sample and encoder bindings."""
    receipt = json.loads(read_file_bytes(Path(path).parent / "preparation.json"))
    if not receipt["complete"]:
        raise ValueError("Reuse bundle is not complete")
    bundle = load_current_partition(path)
    metadata = bundle["metadata"]
    for key in ("frames_sha256", "condition_contract", "text_conditioning", "runtime_prompt_binding", "encoder_identity"):
        if metadata.get(key) != summary.get(key) or receipt.get(key) != metadata.get(key):
            raise ValueError(f"Reuse bundle has a different {key}")
    if metadata["vq_execution"]["method"] != summary["vq_execution"]["method"]:
        raise ValueError("Reuse bundle has a different frozen VQ execution")
    source = {record["id"]: record for record in bundle["records"]}
    if len(source) != len(bundle["records"]):
        raise ValueError("Reuse bundle contains duplicate sample IDs")
    reused, pending = [], []
    for index, sample in enumerate(samples):
        record = source.pop(sample["id"], None)
        if record is None:
            pending.append((index, sample))
        elif record["sample_binding_sha256"] != sample["sample_binding_sha256"]:
            raise ValueError(f"Reuse sample binding mismatch: {sample['id']}")
        else:
            reused.append((index, record))
    if source:
        raise ValueError("Reuse bundle contains records outside the selected sample pool")
    summary["reuse_bundle"] = {"path": str(Path(path).resolve()), "dataset_sha256": receipt["dataset_sha256"],
                               "reused_records": len(reused), "new_records": len(pending)}
    return reused, pending


def prepare_current(args):
    input_modality = args.input_modality
    runtime_prompt_dir = getattr(args, "runtime_prompt_dir", None)
    text_conditioning = getattr(args, "text_conditioning", True)
    if not text_conditioning and runtime_prompt_dir is not None:
        raise ValueError("--runtime-prompt-dir conflicts with --no-text-conditioning")
    samples = select_current_frames(args.frames, args.seed, args.eval_groups_per_task, args.expected_frame_pairs,
                                    input_modality, runtime_prompt_dir=runtime_prompt_dir, text_conditioning=text_conditioning,
                                    reference_pairings=getattr(args, "reference_pairings", None))
    summary = {"mode": "current-transfer", "frame_pairs": len(samples),
               "condition_contract": current_condition_contract(input_modality=input_modality, text_conditioning=text_conditioning),
               "text_conditioning": text_conditioning,
               "frames": str(Path(args.frames).resolve()), "frames_sha256": file_sha256(args.frames),
               "train_unique": sum(row["split"] == "train" for row in samples),
               "eval_unique": sum(row["split"] == "eval" for row in samples),
               "split_policy": "complete split_group holdout per seed/task", "seed": args.seed,
               "eval_groups_per_task": args.eval_groups_per_task,
               "first_frames_retained": getattr(args, "reference_pairings", None) is None,
               "paid_api_calls": 0}
    if getattr(args, "reference_pairings", None) is not None:
        from transfer_data.core import file_record
        target_counts = defaultdict(int)
        for sample in samples:
            target_counts[sample["target_frame_id"]] += 1
        counts = set(target_counts.values())
        if len(counts) != 1:
            raise ValueError("Reference count differs between target frames")
        reference_count = counts.pop()
        summary.update(reference_pairings=file_record(args.reference_pairings),
                       references_per_trajectory=reference_count, source_frame_pairs=args.expected_frame_pairs,
                       target_frames=len(target_counts), external_references_per_trajectory=5,
                       self_references_per_trajectory=reference_count - 5,
                       split_policy="reuse audited complete trajectory assignment; five train-only external references, optional own first frame")
    if text_conditioning:
        from transfer_data.prompt_assets import prompt_bundle
        selected = prompt_bundle("robotwin", purpose=input_modality if input_modality in ("gray_mean", "rgb") else None,
                                 directory=runtime_prompt_dir)
        summary["runtime_prompt_directory"] = str(selected["directory"].resolve())
        summary["runtime_prompt_binding"] = samples[0]["runtime_prompt_binding"]
    return compile_current_samples(args, samples, summary)


def prepare_multiview(args):
    from transfer_data.core import rows
    from wm_fsdp.multiview import SCHEMA, load_prompt, render_sample_prompts, VIS, START, END, digest
    summary = json.loads(Path(args.frames).with_name('index.json').read_text())
    if not summary['complete']:
        raise ValueError('Multiview index is incomplete')
    if summary['condition_contract']['schema'] != SCHEMA:
        raise ValueError('Use an index bound to the source-independent multiview prompt contract')
    stat = Path(args.frames).stat()
    if summary['sample_index_file'] != {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}:
        raise ValueError('Multiview index changed after publication')
    instruction, binding = load_prompt(summary['prompt_directory'])
    if binding != summary['runtime_prompt_binding']:
        raise ValueError('Prompt changed after multiview index publication')
    samples = []
    for row in rows(args.frames):
        if digest({k:v for k,v in row.items() if k != 'sample_binding_sha256'}) != row['sample_binding_sha256']:
            raise ValueError('Multiview sample binding changed')
        from .short_history_prompt import CAMERA_PROMPT_VERSION, camera_k0_sample
        if summary.get('sample_transform') == 'camera-short-memory-k0-v1':
            row = camera_k0_sample(row,binding)
        if binding['version'] in ('sim-mid-v1', 'sim-mid-camera-v1', CAMERA_PROMPT_VERSION):
            from wm_fsdp.edit_classification import validate_edit_labels, validate_prompt_contract
            validate_edit_labels([row])
            validate_prompt_contract(summary, [row], version=binding['version'])
        prompt, no_ref, uncond = render_sample_prompts(row, instruction)
        samples.append({**row, 'text_prompt': prompt, 'text_prompt_without_reference': no_ref,
                        'uncond_prompt': uncond, 'visual_placeholder': VIS,
                        'supervised_start': START, 'supervised_end': END,
                        'prompt_sha256': sha(prompt.encode())})
    if len(samples) != summary['train_unique'] + summary['eval_unique']:
        raise ValueError('Multiview index cardinality mismatch')
    summary.update(mode='multiview-transfer', dataset='mixed', frame_pairs=len(samples), token_compiled=True)
    return compile_current_samples(args, samples, summary)


def compile_current_samples(args, samples, summary):
    """Shared encoding, worker partitioning and publication for native canvases."""
    from transfer_data.core import write_jsonl, write_json
    write_json(Path(args.token_cache).parent / "contract-check.json", summary)
    print(json.dumps(summary), flush=True)
    if args.dry_run:
        return
    output, cache = Path(args.output), Path(args.token_cache)
    shard_output = output / f"sharded{args.shard_world_size}"
    if (output / "dataset.pt").exists() or shard_output.exists():
        raise FileExistsError("Current bundle output already exists")
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    visual_cache = getattr(args, "visual_token_cache", None)
    if visual_cache is not None:
        Path(visual_cache).mkdir(parents=True, exist_ok=True)
        summary["visual_token_cache"] = str(Path(visual_cache).resolve())
    # Only tokenizer/config bytes affect prefix IDs; model weights stay frozen.
    encoder_identity = {"vq": {name: file_sha256(Path(args.vq) / name) for name in ("config.yaml", "model.ckpt")},
                        "text": {name: file_sha256(Path(args.checkpoint) / name) for name in
                                 ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                  "unis.tiktoken", "unis_vision_tokens.txt", "tokenization_unis.py")
                                 if (Path(args.checkpoint) / name).exists()}}
    summary["encoder_identity"] = encoder_identity
    summary["vq_execution"] = {"method": "frozen-ibq-ids-fp32-near-tie-fallback",
                               "preparation_source": str(Path(__file__).resolve()),
                               "preparation_source_sha256": file_sha256(__file__)}
    reused, pending = [], list(enumerate(samples))
    if getattr(args, "reuse_bundle", None) is not None:
        reused, pending = reuse_current_records(args.reuse_bundle, samples, summary)
        print(json.dumps(summary["reuse_bundle"]), flush=True)
    devices = getattr(args, "encoding_devices", None)
    devices = devices.split(",") if devices else [args.device]
    if len(set(devices)) != len(devices) or (len(devices) > 1 and any(torch.device(value).type != "cuda" for value in devices)):
        raise ValueError("Parallel encoding requires distinct CUDA devices")
    summary["vq_execution"]["devices"] = devices
    per_device = getattr(args, "encoding_workers_per_device", 1)
    if not 1 <= per_device <= 8 or (per_device > 1 and any(torch.device(value).type != "cuda" for value in devices)):
        raise ValueError("Encoding workers per CUDA device must be between one and eight")
    summary["vq_execution"]["workers_per_device"] = per_device
    devices = [device for device in devices for _ in range(per_device)]
    partitions = [[pending[index] for index, _ in part] for part in
                  partition_current_samples([sample for _, sample in pending], len(devices))]
    if pending and any(not part for part in partitions):
        raise ValueError("More encoding workers than complete sample groups")
    if not pending:
        records = merge_current_partitions([reused], len(samples))
    elif len(devices) == 1:
        indexed = encode_current_partition(partitions[0], args.checkpoint, args.vq, devices[0], encoder_identity,
                                          summary["condition_contract"], cache, cache.parent / "progress.json", visual_cache=visual_cache,
                                          source_frames_sha256=summary["frames_sha256"],
                                          reuse_token_cache=getattr(args,"reuse_token_cache",None))
        records = merge_current_partitions([reused, indexed], len(samples))
    else:
        parts_root = cache.parent / "encoded-parts"
        parts_root.mkdir(exist_ok=False)
        parts = [reused]
        with ProcessPoolExecutor(max_workers=len(devices), mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(encode_current_partition, part, args.checkpoint, args.vq, device, encoder_identity,
                                  summary["condition_contract"], cache, cache.parent / f"progress-{rank:02d}.json",
                                  parts_root / f"worker-{rank:02d}.pt", visual_cache=visual_cache,
                                  source_frames_sha256=summary["frames_sha256"],
                                  reuse_token_cache=getattr(args,"reuse_token_cache",None))
                       for rank, (device, part) in enumerate(zip(devices, partitions))]
            for future in as_completed(futures):
                parts.append(load_current_partition(future.result()))
        records = merge_current_partitions(parts, len(samples))
    write_json(cache.parent / "progress.json", {"encoded_frames": len(records), "total": len(samples), "complete": True})
    if summary["mode"] == "multiview-transfer":
        from wm_fsdp.multiview import validate_bundle
        validate_bundle(records, summary)
    save_current_tokens({"records": records, "metadata": summary}, output / "dataset.pt")
    write_jsonl(output / "sample_manifest.jsonl", samples)
    if args.shard_world_size:
        write_rank_shards(records, summary, output / "dataset.pt", shard_output, args.shard_world_size)
    dataset_path = output / "dataset.pt"
    info = dataset_path.stat()
    write_json(output / "preparation.json", {**summary, "complete": True, "dataset_sha256": file_sha256(dataset_path),
               "dataset_file": {"bytes": info.st_size, "mtime_ns": info.st_mtime_ns}})


def write_rank_shards(records, metadata, source, output, world):
    if world <= 0 or output.exists():
        raise ValueError("Invalid shard world size or existing output")
    train = [row for row in records if row["split"] == "train"]
    evaluation = [row for row in records if row["split"] == "eval"]
    if len(train) < world or not evaluation:
        raise ValueError("Every rank requires training data and disjoint evaluation")
    if {row["split_group"] for row in train} & {row["split_group"] for row in evaluation}:
        raise ValueError("split_group leakage before rank sharding")
    temporary = output.with_name(output.name + ".building")
    temporary.mkdir(exist_ok=False)
    shards = []
    for rank in range(world):
        local = train[rank::world]
        name = f"rank-{rank:02d}.pt"
        save_current_tokens({"records": local + evaluation, "metadata": {**metadata, "rank_shard": rank, "sharded_world_size": world}}, temporary / name)
        shards.append({"name": name, "sha256": file_sha256(temporary / name),
                       "train_count": len(local), "eval_count": len(evaluation)})
    (temporary / "manifest.json").write_text(json.dumps({"format": "flashar-rank-shards-v1", "world_size": world,
        "global_train_count": len(train), "global_eval_count": len(evaluation), "condition_contract": metadata["condition_contract"],
        "logical_dataset_sha256": file_sha256(source), "assignment": "source-order round-robin; local permutation per epoch", "shards": shards}, indent=2))
    temporary.rename(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["standard", "transfer", "current-transfer", "multiview-transfer"], required=True)
    parser.add_argument("--frames")
    parser.add_argument("--reference-pairings", type=Path)
    parser.add_argument("--visual-token-cache", type=Path)
    parser.add_argument("--reuse-token-cache", type=Path, action="append", help="Read-only cache seed, repeat newest first; new entries use --token-cache")
    parser.add_argument("--reuse-bundle", type=Path, help="Reuse completed records with identical sample and encoder bindings")
    parser.add_argument("--input-modality", choices=["depth_selected_u8", "gray_mean", "rgb"])
    parser.add_argument("--runtime-prompt-dir", type=Path)
    parser.add_argument("--text-conditioning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--token-cache")
    parser.add_argument("--eval-groups-per-task", type=int, default=1)
    parser.add_argument("--expected-frame-pairs", type=int, default=41734)
    parser.add_argument("--shard-world-size", type=int, default=8)
    parser.add_argument("--case-config")
    parser.add_argument("--candidate-pool")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vq", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encoding-devices", help="Comma-separated distinct CUDA devices for current-transfer encoding")
    parser.add_argument("--encoding-workers-per-device", type=int, default=1)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--task-count", type=int, default=8)
    parser.add_argument("--train-per-episode", type=int, default=16)
    parser.add_argument("--eval-per-episode", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.mode == 'multiview-transfer':
        if not args.frames or not args.token_cache or args.shard_world_size != 0:
            parser.error('Multiview requires --frames, --token-cache and --shard-world-size 0 (4B)')
        return prepare_multiview(args)
    if args.mode != "current-transfer" and (args.runtime_prompt_dir is not None or not args.text_conditioning):
        parser.error("Runtime prompt controls require --mode current-transfer")
    if args.mode == "current-transfer":
        if args.input_modality is None or args.reference_pairings is None:
            parser.error("Current transfer requires explicit --input-modality and --reference-pairings from the selected publication")
        if not args.frames or not args.token_cache or args.width or args.height:
            raise ValueError("Current transfer requires --frames / --token-cache and native dimensions")
        return prepare_current(args)
    from xr_u0_ar.utils import build_text_tokenizer
    from xr_u0_ar.vision_tokenizer import build_vision_tokenizer
    output = Path(args.output)
    if Path("/tmp") in output.resolve().parents:
        raise ValueError("Data output cannot be placed in /tmp")
    if args.mode == "standard":
        config = json.loads(Path(args.case_config).read_text())
        width, height = args.width or config["width"], args.height or config["height"]
        cases = config["cases"]
    else:
        pool = [json.loads(line) for line in read_file_bytes(args.candidate_pool).splitlines() if line.strip()]
        cases = select_transfer(pool, args.seed, args.task_count,
                                args.train_per_episode, args.eval_per_episode)
        width, height = args.width or 960, args.height or 240
        for row in cases:
            validate_transfer(row)
    if width % 16 or height % 16 or min(width, height) <= 0:
        raise ValueError("Image dimensions must be positive multiples of 16")
    if args.mode == "transfer" and width % 3:
        raise ValueError("RoboTwin's horizontal canvas must contain three equal views")
    summary = {"mode": args.mode, "train_unique": sum(r["split"] == "train" for r in cases),
               "eval_unique": sum(r["split"] == "eval" for r in cases),
               "width": width, "height": height, "source_root": args.source_root,
               "checkpoint": args.checkpoint, "vq": args.vq,
               "target_assisted_text": args.mode == "transfer", "paid_api_calls": 0}
    print(json.dumps(summary), flush=True)
    if args.dry_run:
        return
    if (output / "dataset.pt").exists():
        raise FileExistsError(output / "dataset.pt")
    output.mkdir(parents=True, exist_ok=True)
    (output / "media").mkdir(exist_ok=True)
    if args.mode == "transfer":
        (output / "selected_cases.jsonl").write_text("".join(json.dumps(row) + "\n" for row in cases))
    tokenizer = build_text_tokenizer(args.checkpoint, local_files_only=True)
    model_config = json.loads((Path(args.checkpoint) / "config.json").read_text())
    offset = int(model_config["visual_token_offset"])
    vocab = int(model_config["vocab_size"])
    vq = build_vision_tokenizer("ibq", args.vq, device=args.device, local_files_only=True)
    vq.eval().requires_grad_(False)
    grid_h, grid_w = height // 16, width // 16
    anchor = f"{tokenizer.boi_token}{grid_h}*{grid_w}{tokenizer.img_token}"
    encoded = {}
    source_paths = ([str((Path(args.source_root) / row["image"]).resolve()) for row in cases]
                    if args.mode == "standard" else
                    [str(Path(path).resolve()) for row in cases for path in validate_transfer(row)])
    read_pool = ThreadPoolExecutor(max_workers=16)
    source_reads = {path: read_pool.submit(read_file_bytes, path) for path in dict.fromkeys(source_paths)}

    @torch.inference_mode()
    def encode_image(path, role):
        key = str(Path(path).resolve())
        if key in encoded:
            return {**encoded[key], "role": role}
        data = source_reads.pop(key).result()
        image = Image.open(io.BytesIO(data)).convert("RGB")
        original_size = list(image.size)
        if args.mode == "transfer":
            if image.width % 3:
                raise ValueError(f"Invalid triptych canvas: {path}")
            # Resize each camera independently to preserve exact panel boundaries.
            panels = [image.crop((i * image.width // 3, 0, (i+1) * image.width // 3, image.height))
                      .resize((width // 3, height), Image.Resampling.BICUBIC) for i in range(3)]
            image = Image.new("RGB", (width, height))
            for i, panel in enumerate(panels):
                image.paste(panel, (i * width // 3, 0))
        else:
            image = ImageOps.fit(image, (width, height), method=Image.Resampling.BICUBIC)
        name = sha((key + f":{width}x{height}").encode())[:24] + ".png"
        image_path = output / "media" / name
        image.save(image_path)
        array = np.array(image, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(args.device)
        _, _, info = vq.encode(tensor)
        raw = info[-1].reshape(grid_h, grid_w).long().cpu()
        if int(raw.min()) < 0 or int(raw.max()) >= vocab - offset:
            raise ValueError("VQ indices exceed the checkpoint's visual vocabulary")
        result = {"raw": raw, "image": str(image_path), "source_image": key,
                  "source_sha256": sha(data), "source_dimensions": original_size,
                  "token_sha256": sha(raw.numpy().tobytes()), "role": role}
        encoded[key] = result
        return result

    records, manifest = [], []
    started = time.monotonic()
    for index, row in enumerate(cases):
        if args.mode == "standard":
            target = encode_image(Path(args.source_root) / row["image"], "target")
            prefix = T2I_PROMPT_TEMPLATE.format(text=row["prompt"]) + anchor
            uncond = T2I_UNCOND_PROMPT + anchor
            identity = {"id": row["id"], "split": row["split"], "prompt": row["prompt"]}
            conditions = []
        else:
            ref_path, depth_path, target_path = validate_transfer(row)
            reference = encode_image(ref_path, "appearance")
            depth = encode_image(depth_path, "geometry")
            target = encode_image(target_path, "target")
            image_strings = []
            for number, (reference_input, media) in enumerate(zip(row["reference_inputs"], [reference, depth]), 1):
                value = f"Reference input {number} role: {reference_input['role']}. " + format_image_string(tokenizer, media["raw"])
                image_strings.append(value)
            prefix, uncond = transfer_prefixes(row, image_strings, tokenizer.bos_token, anchor)
            identity = {"id": row["sample_id"], "split": row["split"],
                        "episode_id": row["episode_id"], "target_variant": row["target_variant"],
                        "target_frame": row["target_frame"], "reference_frame": row["reference_frame"],
                        "prompt": row["raw_prompt"], "annotation_sha256": row["annotation_sha256"],
                        "review": row["review"], "view_layout": row["view_layout"],
                        "target_assisted_text": True}
            conditions = [{k: v for k, v in media.items() if k != "raw"} for media in [reference, depth]]
        prefix_ids = torch.tensor(tokenizer.encode(prefix, add_special_tokens=False), dtype=torch.long)
        uncond_ids = torch.tensor(tokenizer.encode(uncond, add_special_tokens=False), dtype=torch.long)
        target_ids = target["raw"].reshape(-1) + offset
        if len(prefix_ids) + target_ids.numel() > int(model_config["max_position_embeddings"]):
            raise ValueError("Sample exceeds the model context; no silent truncation is allowed")
        record = {**identity, "height": grid_h, "width": grid_w, "prefix_ids": prefix_ids,
                  "uncond_ids": uncond_ids, "target_ids": target_ids,
                  "target_image": target["image"], "conditions": conditions}
        records.append(record)
        manifest.append({**identity, "height": height, "width": width,
                         "prefix_text": prefix, "prefix_tokens": len(prefix_ids),
                         "prefix_ids_sha256": sha(prefix_ids.numpy().tobytes()),
                         "target": {k: v for k, v in target.items() if k != "raw"},
                         "conditions": conditions})
        print(json.dumps({"encoded_cases": index + 1, "total": len(cases),
                          "unique_images": len(encoded), "seconds": round(time.monotonic()-started, 1)}), flush=True)
    torch.save({"records": records, "metadata": summary}, output / "dataset.pt")
    read_pool.shutdown(wait=True)
    (output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in manifest))
    summary.update(complete=True, unique_images=len(encoded), elapsed_seconds=time.monotonic()-started)
    (output / "preparation.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
