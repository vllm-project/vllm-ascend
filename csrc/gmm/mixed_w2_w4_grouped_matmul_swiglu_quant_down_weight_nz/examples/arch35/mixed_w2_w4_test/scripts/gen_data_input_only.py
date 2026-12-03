#!/usr/bin/env python3
"""Input-only variant of gen_data.py for perf runs.

gen_data.py always writes the full golden set (golden_gate_up_bf16 +
golden_hidden_fp8/scale + golden_output_fp32 + golden_output), which is
~37G for the m1m case — it neither fits the ~27G of free disk nor is it
read by perf runs. This script reuses gen_data.py's own functions with the
IDENTICAL rng consumption order, so the input files are byte-identical to
a full gen_data.py run, but it skips every golden matmul and golden write.

CLI mirrors gen_data.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from gen_data import (
    pack_weight_w4_bitmap,
    compute_stage_mask,
    quantize_mxfp8,
    make_w2_weight,
    make_w4_weight,
    append_array,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one mixed W2/W4 GateUp+SwiGLUQuant+Down test case (inputs only)")
    parser.add_argument("G", type=int, help="expert count, >= 1")
    parser.add_argument("K", type=int, help="GateUp reduction K, multiple of 64")
    parser.add_argument("N", type=int, help="Gate+Up total width, multiple of 128")
    parser.add_argument("D", type=int, help="Down output width, multiple of 32")
    parser.add_argument("--group-list", required=True, help="comma-separated non-cumulative M_i")
    parser.add_argument("--is-gate-up-weight-w4", dest="gate_up_weight_is_w4", required=True)
    parser.add_argument("--is-down-weight-w4", dest="down_weight_is_w4", required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--swiglu-variant", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--x-mode", choices=("normal", "zero"), default="normal")
    return parser.parse_args()


def generate(g: int, k: int, n: int, d: int, group_list: np.ndarray,
             gate_up_weight_is_w4: np.ndarray, down_weight_is_w4: np.ndarray, seed: int,
             x_mode: str = "normal", swiglu_variant: int = 0) -> None:
    gen_module = __import__("gen_data")
    gen_module.validate_case(g, k, n, d, group_list, gate_up_weight_is_w4, down_weight_is_w4)
    if swiglu_variant not in (0, 1, 2):
        raise ValueError("swiglu_variant must be 0, 1 or 2")
    gen_module.validate_conversion()
    total_m = int(group_list.sum())
    hidden = n // 2
    input_dir = Path("input")
    input_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    if x_mode not in ("normal", "zero"):
        raise ValueError("x_mode must be normal or zero")
    x_source = (np.zeros((total_m, k), dtype=np.float32) if x_mode == "zero"
                else rng.standard_normal((total_m, k), dtype=np.float32))
    x, x_scale, _ = gen_module.quantize_mxfp8(x_source)
    supported_scales = np.asarray([0.5, 0.75, 1.0, 1.25, 1.5, 2.0], dtype=np.float32)
    gate_up_norm_scale_f32 = rng.choice(supported_scales, size=(g, n))
    down_norm_scale_f32 = rng.choice(supported_scales, size=(g, d))
    gate_up_norm_scale = gate_up_norm_scale_f32.view(np.uint32).astype(np.uint64)
    down_norm_scale = down_norm_scale_f32.view(np.uint32).astype(np.uint64)

    # Gate/Up weights: identical rng consumption and file layout as gen_data.generate.
    gate_up_weight_offsets, gate_up_weight_aux_offsets = [0], [0]
    with (input_dir / "input_gate_up_weight.bin").open("wb") as weight_file, \
         (input_dir / "input_gate_up_weight_aux.bin").open("wb") as table_file:
        for expert_id, group_m_value in enumerate(group_list):
            if int(gate_up_weight_is_w4[expert_id]):
                packed, table, _ = gen_module.make_w4_weight(rng, n, k, True)
            else:
                packed, table, _ = gen_module.make_w2_weight(rng, n, k, True)
            gate_up_weight_offsets.append(
                gate_up_weight_offsets[-1] + gen_module.append_array(weight_file, packed))
            gate_up_weight_aux_offsets.append(
                gate_up_weight_aux_offsets[-1] + gen_module.append_array(table_file, table))

    # Down weights: ditto. Reduction dim is hidden (= N/2).
    down_weight_offsets, down_weight_aux_offsets = [0], [0]
    with (input_dir / "input_down_weight.bin").open("wb") as weight_file, \
         (input_dir / "input_down_weight_aux.bin").open("wb") as table_file:
        for expert_id, group_m_value in enumerate(group_list):
            if int(down_weight_is_w4[expert_id]):
                packed, table, _ = gen_module.make_w4_weight(rng, d, hidden, False)
            else:
                packed, table, _ = gen_module.make_w2_weight(rng, d, hidden, False)
            down_weight_offsets.append(
                down_weight_offsets[-1] + gen_module.append_array(weight_file, packed))
            down_weight_aux_offsets.append(
                down_weight_aux_offsets[-1] + gen_module.append_array(table_file, table))

    is_gate_up_weight_w4 = pack_weight_w4_bitmap(gate_up_weight_is_w4)
    is_down_weight_w4 = pack_weight_w4_bitmap(down_weight_is_w4)
    stage_mask = compute_stage_mask(group_list, gate_up_weight_is_w4, down_weight_is_w4)
    group_list.astype(np.int64, copy=False).tofile(input_dir / "input_group_list.bin")
    x.tofile(input_dir / "input_x.bin")
    x_scale.tofile(input_dir / "input_x_scale.bin")
    gate_up_norm_scale.tofile(input_dir / "input_gate_up_norm_scale.bin")
    down_norm_scale.tofile(input_dir / "input_down_norm_scale.bin")
    is_gate_up_weight_w4.tofile(input_dir / "input_is_gate_up_weight_w4.bin")
    is_down_weight_w4.tofile(input_dir / "input_is_down_weight_w4.bin")

    metadata = {
        "experts": g,
        "group_list": group_list.tolist(),
        "group_list_semantics": "non-cumulative M_i",
        "total_m": total_m,
        "k": k,
        "n": n,
        "hidden": hidden,
        "d": d,
        "is_gate_up_weight_w4": gate_up_weight_is_w4.tolist(),
        "is_down_weight_w4": down_weight_is_w4.tolist(),
        "valid_routes": {"00": "W2+W2", "01": "W2+W4", "11": "W4+W4"},
        "weight_w4_bitmap_layout": "uint32 little-endian words; expert i is bit (i&31) of word (i>>5)",
        "weight_w4_bitmap_words": int(is_gate_up_weight_w4.size),
        "active_stage_mask": stage_mask,
        "gate_up_weight_offsets": gate_up_weight_offsets,
        "gate_up_weight_aux_offsets": gate_up_weight_aux_offsets,
        "down_weight_offsets": down_weight_offsets,
        "down_weight_aux_offsets": down_weight_aux_offsets,
        "x_shape": [total_m, k],
        "x_dtype": "float8_e4m3fn",
        "x_scale_shape": [total_m, k // 64, 2],
        "x_scale_dtype": "float8_e8m0",
        "output_shape": [total_m, d],
        "output_dtype": "bfloat16",
        "seed": seed,
        "x_mode": x_mode,
        "swiglu_variant": swiglu_variant,
        "stage_golden_gate_up_layout": "logical [Gate, Up], BF16",
        "stage_golden_hidden_layout": "[M,N/2] E4M3FN; scale [M,N/64] E8M0",
    }
    (input_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    routes = [f"{int(gate_up_weight_is_w4[i])}{int(down_weight_is_w4[i])}" for i in range(g)]
    print(f"group_list: {group_list.tolist()} (T={total_m})")
    print(f"routes:     {routes}")
    print(f"swigluVariant: {swiglu_variant}")
    print(f"stage mask: 0x{stage_mask:x} (GateW2/W4,DownW2/W4 bits 0..3)")
    print(f"W4 bitmap bytes: {is_gate_up_weight_w4.nbytes} each")
    print(f"Gate W/table bytes: {gate_up_weight_offsets[-1]}/{gate_up_weight_aux_offsets[-1]}")
    print(f"Down W/table bytes: {down_weight_offsets[-1]}/{down_weight_aux_offsets[-1]}")


if __name__ == "__main__":
    args = parse_args()
    group_list = np.asarray([int(v) for v in args.group_list.split(",")], dtype=np.int64)
    gate_up_w4 = np.asarray([int(v) for v in args.gate_up_weight_is_w4.split(",")], dtype=np.int64)
    down_w4 = np.asarray([int(v) for v in args.down_weight_is_w4.split(",")], dtype=np.int64)
    generate(args.G, args.K, args.N, args.D, group_list, gate_up_w4, down_w4,
             args.seed, args.x_mode, args.swiglu_variant)
