#!/usr/bin/env python3
"""Run Fiction 38B on a three-view RGB reference and encoded depth PNG."""

import argparse
import json
import os
from pathlib import Path


SIZE = (960, 240)
GRID = (15, 60)
VIS, START, END = "<|VIS_PLH|>", "<|extra_100|>", "<|extra_101|>"
VOCAB_SIZE = 131072


def load_inputs(reference, depth, prompt):
    import numpy as np
    from PIL import Image

    with Image.open(reference) as image:
        if image.mode != "RGB" or image.size != SIZE:
            raise ValueError("Reference must be a 960x240 RGB image")
        ref = np.array(image)
    with Image.open(depth) as image:
        if image.mode not in ("L", "RGB") or image.size != SIZE:
            raise ValueError("Depth must be a 960x240 uint8 grayscale image")
        geometry = np.array(image.convert("RGB"))
    if not (geometry[:, :, 0] == geometry[:, :, 1]).all() or not (
        geometry[:, :, 0] == geometry[:, :, 2]
    ).all():
        raise ValueError("Replicated depth channels must match")
    text = prompt.read_text(encoding="utf-8").strip()
    condition, boundary, target = text.partition(START)
    if not boundary or condition.count(VIS) != 2 or target.strip() != VIS + END:
        raise ValueError("Use the v1 prompt with two input placeholders and one output placeholder")
    return ref, geometry, text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "vq", "reference", "depth", "prompt", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    ref, depth, prompt = load_inputs(args.reference, args.depth, args.prompt)
    checkpoint = args.checkpoint.resolve()
    vq_path = args.vq.resolve()
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    missing = [name for name in sorted(set(index["weight_map"].values()))
               if not (checkpoint / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing checkpoint shards: {', '.join(missing)}")
    for name in ("config.yaml", "model.ckpt"):
        if not (vq_path / name).is_file():
            raise FileNotFoundError(vq_path / name)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    import numpy as np
    from PIL import Image
    import torch
    from cfg1_backend import install as install_static
    from vllm_backend import install as install_engine
    from wm_fsdp.prepare_flashar import frozen_visual_ids, transfer_prefixes
    from xr_u0_ar.image_tokens import format_image_string
    from xr_u0_ar.vision_tokenizer import build_vision_tokenizer
    from xr_u0_flashar.vllm import LLM

    if torch.cuda.device_count() < 2:
        raise RuntimeError("Expose the FlashAR GPU first and the IBQ GPU second")
    vq_device = "cuda:1"
    install_engine("piecewise", kv_bytes=3 * 2**30, inductor=False, single_cfg1=True)
    llm = LLM.from_pretrained(
        str(checkpoint), tokenizer_dir=str(checkpoint), max_model_len=8192,
        max_num_seqs=2, max_num_batched_tokens=2048, gpu_memory_utilization=0.9,
        enable_prefix_caching=False, local_files_only=True,
    )
    install_static(llm, "static")
    vq = build_vision_tokenizer("ibq", str(vq_path), device=vq_device,
                                local_files_only=True).eval().requires_grad_(False)
    tokenizer = llm.tokenizer
    with torch.inference_mode():
        image_strings = []
        for pixels in (ref, depth):
            x = torch.from_numpy(pixels.astype(np.float32) / 127.5 - 1)
            x = x.permute(2, 0, 1)[None].to(vq_device)
            ids = frozen_visual_ids(vq, x).reshape(GRID).long().cpu()
            image_strings.append(format_image_string(tokenizer, ids))

    anchor = f"{tokenizer.boi_token}{GRID[0]}*{GRID[1]}{tokenizer.img_token}"
    cond, _ = transfer_prefixes(
        {"text_prompt": prompt, "visual_placeholder": VIS, "supervised_start": START},
        image_strings, tokenizer.bos_token, anchor,
    )
    prompt_ids = tokenizer.encode(cond, add_special_tokens=False)
    if len(prompt_ids) + GRID[0] * GRID[1] > 8192:
        raise ValueError("Prompt and visual grids exceed the 8192-token context")
    result = llm._wrapper.generate_diagonal_batch(
        [prompt_ids], [""], [GRID[0]], [GRID[1]],
        cfg_scale=1, temperature=0, top_k=0, top_p=1, seeds=[20260917],
    )[0]
    grid = result["grid"]
    if result.get("warn") or tuple(grid.shape) != GRID:
        raise ValueError("Incomplete output grid")
    offset = int(json.loads((checkpoint / "config.json").read_text())["visual_token_offset"])
    raw = grid.long().to(vq_device) - offset
    if not (0 <= int(raw.min()) and int(raw.max()) < VOCAB_SIZE):
        raise ValueError("Output token outside the IBQ vocabulary")
    with torch.inference_mode():
        rgb = vq.decode_code(raw[None], shape=(1, *GRID, 256))
        rgb = ((rgb.float()[0].permute(1, 2, 0) + 1) * 127.5).clamp(0, 255)
        rgb = rgb.cpu().numpy().astype(np.uint8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
