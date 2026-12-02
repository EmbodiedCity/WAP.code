"""CPU FlashAR inputs, deterministic rank schedules and current RoboTwin identity.

Shared by token preparation, training/evaluation and the isolated input benchmark;
this module never loads a model or initializes CUDA.
"""
from __future__ import annotations

import hashlib
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


REFERENCE_DROPOUT_POLICY = 'keep-camera-reference-v1'


def reference_required(record):
    """Camera conversion needs a target viewpoint, supplied by its RGB ref.

    Published 20261030 bundles omitted category. Their accepted Camera records
    retain the native RoboTwin locator or LIBERO category-qualified sample ID.
    New compilations keep category explicitly; no visual tokens need recoding.
    """
    current = record.get('gray' if record.get('input_modality') == 'gray_mean' else 'rgb', {})
    return (record.get('camera_mode') == 'match_reference_workspace'
            or record.get('runtime_conditions', {}).get('camera_mode') == 'match_reference_workspace'
            or (isinstance(record.get('category'), list) and 'camera' in record['category'])
            or record.get('category') == 'Camera Viewpoints'
            or current.get('timeline') == 'robotwin-camera-v1'
            or (record.get('source_dataset') == 'libero'
                and record['id'].startswith('libero/Camera Viewpoints/')))


def current_condition_contract(appearance="clean/rgb", reference="first", depth_modality="depth_selected_u8", *,
                               input_modality=None, text_conditioning=True):
    if input_modality not in (None, "depth_selected_u8", "gray_mean", "rgb", "rgb_gray"):
        raise ValueError("Unsupported current input modality")
    if input_modality == "rgb_gray":
        if (appearance, reference, text_conditioning) != ("clean/rgb", "first", True):
            raise ValueError("rgb_gray requires Clean first-frame RGB appearance and per-mode text")
        return {"schema": "fiction-robotwin-conditions-v4", "dataset": "robotwin",
                "input_modality": "rgb_gray", "appearance": appearance, "reference": reference,
                "modalities": ["rgb", "gray_mean"], "target": "current_clean_rgb",
                "camera_order": ["top_camera", "left_arm_camera", "right_arm_camera"],
                "canvas_wh": [960, 240], "grid_hw": [15, 60], "loss": "fused_target_token_ce",
                "routing": "task-policy", "sample_weight": 1.0,
                "record_contracts": {mode: current_condition_contract(input_modality=mode)
                                     for mode in ("rgb", "gray_mean")}}
    if input_modality == "rgb":
        if (appearance, reference) != ("clean/rgb", "first"):
            raise ValueError("rgb requires Clean first-frame RGB appearance")
        return {"schema": "fiction-robotwin-conditions-v3", "dataset": "robotwin",
                "appearance": appearance, "reference": reference, "input_modality": "rgb",
                "rgb_encoding": "accepted-hdf5-native-uint8-rgb",
                "condition_order": (["text"] if text_conditioning else []) + ["appearance", "current_ood_rgb"],
                "target": "current_clean_rgb", "camera_order": ["top_camera", "left_arm_camera", "right_arm_camera"],
                "canvas_wh": [960, 240], "grid_hw": [15, 60], "loss": "fused_target_token_ce"}
    if input_modality == "gray_mean":
        if (appearance, reference) != ("clean/rgb", "first"):
            raise ValueError("gray_mean requires Clean first-frame RGB appearance")
        return {"schema": "fiction-robotwin-conditions-v2", "dataset": "robotwin",
                "appearance": appearance, "reference": reference, "input_modality": "gray_mean",
                "gray_encoding": "accepted-hdf5-gray_mean-uint8-repeated-rgb",
                "condition_order": (["text"] if text_conditioning else []) + ["appearance", "current_ood_gray"],
                "target": "current_clean_rgb", "camera_order": ["top_camera", "left_arm_camera", "right_arm_camera"],
                "canvas_wh": [960, 240], "grid_hw": [15, 60], "loss": "fused_target_token_ce"}
    if input_modality == "depth_selected_u8":
        depth_modality = input_modality
    if depth_modality not in ("depth_selected_u8", "depth_inverse_u8"):
        raise ValueError("Unsupported current depth modality")
    return {"schema": "fiction-robotwin-conditions-v1", "dataset": "robotwin",
            "appearance": appearance, "reference": reference, "depth_modality": depth_modality,
            "depth_encoding": "fixed-1000mm-near-white-invalid-black" if depth_modality == "depth_selected_u8" else "per-camera-dynamic-inverse",
            "condition_order": (["text"] if text_conditioning else []) + ["appearance", "current_ood_depth"],
            "target": "current_clean_rgb", "camera_order": ["top_camera", "left_arm_camera", "right_arm_camera"],
            "canvas_wh": [960, 240], "grid_hw": [15, 60], "loss": "fused_target_token_ce"}


def token_cache_identity(sample, locator, role, encoder_identity, input_sha256):
    """Bind choices as well as pixels; no historical depth cache can match."""
    contract = sample.get("condition_contract")
    if contract is None:
        contract = current_condition_contract(sample["appearance_policy"], sample["reference_policy"],
                 sample.get("depth_modality", "depth_selected_u8"), input_modality=sample.get("input_modality"),
                 text_conditioning=sample.get("text_conditioning", True))
    value = {"schema": "fiction-current-vq-cache-v1", "role": role, "locator": locator,
             "condition_contract": contract,
             "input_sha256": input_sha256, "prompt_sha256": sample["prompt_sha256"],
             "encoder": encoder_identity}
    if sample.get("input_modality") in ("gray_mean", "rgb"):
        value["runtime_prompt_binding"] = sample["runtime_prompt_binding"]
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), value


def validate_current_bundle(records, metadata, input_modality, *, runtime_prompt_dir=None, text_conditioning=True):
    """Check the explicitly requested condition and its pinned runtime bytes."""
    from wm_fsdp.multiview import SCHEMA, validate_bundle
    if metadata.get("condition_contract", {}).get("schema") == SCHEMA:
        if input_modality != "rgb_gray" or runtime_prompt_dir is not None or not text_conditioning:
            raise ValueError("Multiview requires rgb_gray and its bundled prompt")
        validate_bundle(records, metadata)
        return
    expected = current_condition_contract(input_modality=input_modality, text_conditioning=text_conditioning)
    if metadata.get("condition_contract") != expected or metadata.get("text_conditioning", True) != text_conditioning:
        raise ValueError("Current RoboTwin bundle condition contract mismatch; recompile selected inputs")
    if input_modality == "rgb_gray":
        if runtime_prompt_dir is not None:
            raise ValueError("Mixed RGB/gray binds a separate prompt per mode in the bundle")
        task_modalities = metadata["task_modalities"]
        groups = {mode: [] for mode in expected["modalities"]}
        for record in records:
            mode = record["input_modality"]
            if (mode not in groups or mode not in task_modalities[record["task"]]
                    or record.get("sample_weight") != 1.0):
                raise ValueError("Mixed record violates task routing or unit sample weight")
            groups[mode].append(record)
        for mode, rows in groups.items():
            if not rows:
                raise ValueError(f"Mixed bundle has no {mode} records")
            validate_current_bundle(rows, {
                "condition_contract": expected["record_contracts"][mode],
                "text_conditioning": True,
                "runtime_prompt_directory": metadata["runtime_prompt_directories"][mode],
                "runtime_prompt_binding": metadata["runtime_prompt_bindings"][mode],
            }, mode)
        return
    binding = None
    directory = runtime_prompt_dir or metadata.get("runtime_prompt_directory")
    if not text_conditioning:
        if runtime_prompt_dir is not None or metadata.get("runtime_prompt_binding") is not None:
            raise ValueError("No-text bundle must not bind a runtime prompt")
    elif input_modality == "gray_mean":
        from transfer_data.prompt_assets import gray_runtime_binding
        binding = gray_runtime_binding(directory=directory) if directory is not None else gray_runtime_binding()
        if metadata.get("runtime_prompt_binding") != binding:
            raise ValueError("Current gray bundle does not bind the approved runtime prompt")
    elif input_modality == "rgb":
        from transfer_data.prompt_assets import prompt_bundle, runtime_prompt_binding
        binding = runtime_prompt_binding(prompt_bundle("robotwin", purpose="rgb", directory=directory))
        if metadata.get("runtime_prompt_binding") != binding:
            raise ValueError("Current RGB bundle does not bind the approved runtime prompt")
    elif directory is not None or metadata.get("runtime_prompt_binding") is not None:
        from transfer_data.prompt_assets import prompt_bundle, runtime_prompt_binding
        binding = runtime_prompt_binding(prompt_bundle("robotwin", directory=directory))
        if metadata.get("runtime_prompt_binding") != binding:
            raise ValueError("Current depth bundle runtime prompt mismatch; recompile selected inputs")
    for record in records:
        if (record.get("condition_contract") != expected or not record.get("split_group")
                or [record["height"], record["width"]] != expected["grid_hw"]
                or record.get("text_conditioning", True) != text_conditioning
                or (binding is not None and record.get("runtime_prompt_binding") != binding)):
            raise ValueError("Current RoboTwin record contract or native grid mismatch")
        if input_modality in ("gray_mean", "rgb"):
            current = "gray" if input_modality == "gray_mean" else "rgb"
            if (record.get("input_modality") != input_modality or record.get("runtime_prompt_binding") != binding
                    or "depth" in record or record[current]["dataset"] != input_modality
                    or record["ref"]["dataset"] != "rgb" or record["gt"]["dataset"] != "rgb"
                    or (record["ref"]["index"], record["ref"]["source_index"]) != (0, 0)
                    or any(record[current][key] != record["gt"][key] for key in ("index", "source_index"))
                    or any(record[key]["camera_order"] != expected["camera_order"] for key in ("ref", current, "gt"))):
                raise ValueError(f"Current {input_modality} record modality, time, cameras or prompt binding mismatch")


def epoch_position(step, rank, world, count):
    """A full epoch includes each example once; final filler ranks have weight zero."""
    if min(world, count) <= 0 or not 0 <= rank < world or step < 0:
        raise ValueError("Invalid sampler arguments")
    steps = (count + world - 1) // world
    epoch, batch = divmod(step, steps)
    position = batch * world + rank
    valid_count = min(world, count - batch * world)
    return epoch, min(position, count - 1), position < count, valid_count


def representative_eval_records(records, per_group):
    """Select ID-sorted temporal quantiles without changing the full holdout."""
    if per_group < 0:
        raise ValueError("eval-per-group must be nonnegative")
    if per_group == 0:
        return records
    groups = {}
    for record in records:
        groups.setdefault(record["split_group"], []).append(record)
    selected = []
    for key in sorted(groups):
        rows = sorted(groups[key], key=lambda row: row["id"])
        count = min(per_group, len(rows))
        selected.extend(rows[((2 * index + 1) * len(rows)) // (2 * count)] for index in range(count))
    return selected


class RecordDataset(Dataset):
    """Pageable CPU records; DataLoader pins only the requested input tensors."""

    def __init__(self, records):
        if not records:
            raise ValueError("Input dataset cannot be empty")
        if any(r[key].device.type != "cpu" for r in records for key in ("prefix_ids", "target_ids")):
            raise ValueError("Input dataset must remain on CPU")
        self.records = [{key: r[key] for key in ("id", "height", "width", "prefix_ids", "target_ids")} for r in records]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, selection):
        index, cursor, epoch, active, valid_count = selection
        record = self.records[index]
        return {key: record[key] for key in ("id", "height", "width", "prefix_ids", "target_ids")} | {
            "cursor": cursor, "epoch": epoch, "active": active, "valid_count": valid_count}


class RecordSampler(Sampler):
    """Historical rank order; iterator prefetch never changes the consumed cursor."""

    def __init__(self, count, *, rank, world, seed, start=0, stop=None,
                 global_count=None, sharded=False, complete_epochs=False, evaluation=False):
        if count <= 0 or world <= 0 or not 0 <= rank < world or start < 0:
            raise ValueError("Invalid sampler arguments")
        self.count, self.rank, self.world, self.seed = count, rank, world, seed
        self.start, self.stop = start, stop
        self.global_count = global_count if global_count is not None else count
        self.sharded, self.complete_epochs, self.evaluation = sharded, complete_epochs, evaluation

    def __iter__(self):
        cursor, previous_epoch, order = self.start, None, None
        while self.stop is None or cursor < self.stop:
            if self.evaluation:
                position = cursor * self.world + self.rank
                if cursor * self.world >= self.count:
                    return
                yield min(position, self.count - 1), cursor, 0, position < self.count, min(self.world, self.count - cursor * self.world)
                cursor += 1
                continue
            if self.complete_epochs:
                if self.sharded:
                    steps = (self.global_count + self.world - 1) // self.world
                    epoch, position = divmod(cursor, steps)
                    active = position < self.count
                    valid_count = min(self.world, self.global_count - position * self.world)
                else:
                    epoch, position, active, valid_count = epoch_position(cursor, self.rank, self.world, self.global_count)
            else:
                epoch, position = divmod(cursor * self.world + self.rank, self.count)
                active, valid_count = True, self.world
            if epoch != previous_epoch:
                order = np.random.default_rng(self.seed + epoch).permutation(self.count)
                previous_epoch = epoch
            yield int(order[min(position, self.count - 1)]), cursor, epoch, active, valid_count
            cursor += 1


def remaining_updates(cursor, stop, epoch_slots, batch_per_gpu):
    """Count updates without mixing the last slot of an epoch with its successor."""
    if batch_per_gpu <= 0 or epoch_slots <= 0 or not 0 <= cursor < stop:
        raise ValueError("Invalid campaign cursor or batch size")
    updates = 0
    while cursor < stop:
        boundary = min(stop, (cursor // epoch_slots + 1) * epoch_slots)
        updates += (boundary - cursor + batch_per_gpu - 1) // batch_per_gpu
        cursor = boundary
    return updates


class RecordBatchSampler(Sampler):
    """Group consecutive rank slots, retaining a fixed physical batch at the tail."""

    def __init__(self, sampler, batch_per_gpu):
        self.sampler, self.batch_per_gpu = sampler, batch_per_gpu

    def __iter__(self):
        batch = []
        for selection in self.sampler:
            if batch and selection[2] != batch[0][2]:
                yield self._padded(batch)
                batch = []
            batch.append(selection)
            if len(batch) == self.batch_per_gpu:
                yield batch
                batch = []
        if batch:
            yield self._padded(batch)

    def _padded(self, batch):
        index, cursor, epoch, _, _ = batch[-1]
        return batch + [(index, cursor, epoch, False, 0)] * (self.batch_per_gpu - len(batch))


def collate_records(records):
    height, width = records[0]["height"], records[0]["width"]
    if any((r["height"], r["width"]) != (height, width) for r in records):
        raise ValueError("A tensor batch requires a common native grid")
    prefixes = [r["prefix_ids"].reshape(-1) for r in records]
    prefix_ids = torch.nn.utils.rnn.pad_sequence(prefixes, batch_first=True, padding_value=0)
    lengths = torch.tensor([r.numel() for r in prefixes])
    result = {"id": [r["id"] for r in records], "height": height, "width": width,
            "prefix_ids": prefix_ids,
            "text_attention_mask": torch.arange(prefix_ids.shape[1])[None] < lengths[:, None],
            "target_ids": torch.stack([r["target_ids"].reshape(-1) for r in records]),
            "sample_weights": torch.tensor([float(r["active"]) for r in records]),
            "cursor": records[0]["cursor"],
            "next_cursor": records[0]["cursor"] + sum(r["valid_count"] > 0 for r in records),
            "epoch": records[0]["epoch"], "active": True,
            "valid_count": sum(r["valid_count"] for r in records), "batch_per_gpu": len(records)}
    if any("target_loss_weights" in r for r in records):
        if any("target_loss_weights" not in r for r in records):
            raise ValueError("Mask weights are missing from part of a tensor batch")
        weights = torch.stack([r["target_loss_weights"].reshape(-1) for r in records])
        if weights.shape != (len(records), height * width):
            raise ValueError("Mask weight grid does not match target grid")
        result["target_loss_weights"] = weights
    if any('edit_labels' in r for r in records):
        from wm_fsdp.edit_classification import validate_edit_labels
        validate_edit_labels(records)
        result['edit_labels'] = torch.tensor([r['edit_labels'] for r in records], dtype=torch.float32)
        result['edit_label_mask'] = torch.tensor([r['edit_label_mask'] for r in records], dtype=torch.float32)
    if any('edit_readout_index' in r for r in records):
        if any('edit_readout_index' not in r for r in records):
            raise ValueError('Classification boundary is missing from part of a batch')
        indices = torch.tensor([r['edit_readout_index'] for r in records], dtype=torch.long)
        if bool(((indices < 0) | (indices >= lengths)).any()):
            raise ValueError('Classification boundary falls outside the real condition prefix')
        result['edit_readout_indices'] = indices
    if any('camera_rays' in r for r in records):
        if any('camera_rays' not in r or 'camera_positions' not in r for r in records):
            raise ValueError('Camera calibration is missing from part of a batch')
        result['camera_rays'] = torch.stack([r['camera_rays'] for r in records])
        result['camera_positions'] = torch.stack([r['camera_positions'] for r in records])
    if any('camera_mask' in r for r in records):
        if any('camera_mask' not in r or 'camera_rays' not in r for r in records):
            raise ValueError('Mixed Camera batches require an explicit mask for every sample')
        result['camera_mask'] = torch.stack([r['camera_mask'] for r in records])
    return result


def record_loader(records, sampler, *, num_workers=0, pin_memory=True, batch_per_gpu=1):
    if num_workers < 0:
        raise ValueError("data-num-workers must be nonnegative")
    options = {"multiprocessing_context": "spawn", "prefetch_factor": 2} if num_workers else {}
    # A private RNG prevents loader construction from changing model/dropout RNG.
    generator = torch.Generator().manual_seed(sampler.seed + sampler.rank)
    if batch_per_gpu > 1:
        return DataLoader(RecordDataset(records), batch_sampler=RecordBatchSampler(sampler, batch_per_gpu),
                          collate_fn=collate_records, num_workers=num_workers, pin_memory=pin_memory,
                          generator=generator, **options)
    return DataLoader(RecordDataset(records), batch_size=None, sampler=sampler,
                      num_workers=num_workers, pin_memory=pin_memory, generator=generator, **options)


def move_record(record, device):
    return {**record, **{key: record[key].to(device, non_blocking=True)
                        for key in ("prefix_ids", "target_ids", "text_attention_mask", "sample_weights", "target_loss_weights",
                                    "edit_labels", "edit_label_mask", "edit_readout_indices",
                                    "camera_rays", "camera_positions", "camera_mask")
                        if key in record}}
