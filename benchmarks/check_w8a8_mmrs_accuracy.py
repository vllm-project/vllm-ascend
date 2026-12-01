# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure actual differences against QuantMatmul + BF16 ReduceScatter.

This is operator-level parity, with synthetic activations. --checkpoint
loads representative real W8A8 projection weights without starting the
full model. Statistics exclude token padding, which is checked separately.
"""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import torch_npu


def metrics(actual, expected):
    actual = actual.cpu().double().reshape(-1)
    expected = expected.cpu().double().reshape(-1)
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    diff = actual - expected
    absolute = diff.abs()
    worst = int(absolute.argmax())
    nonzero = expected != 0
    relative = torch.zeros_like(absolute)
    relative[nonzero] = absolute[nonzero] / expected[nonzero].abs()
    worst_relative = int(relative.argmax())
    return {
        "numel": actual.numel(),
        "sum_abs_error": float(absolute.sum()),
        "sum_squared_error": float(diff.square().sum()),
        "reference_sum_squared": float(expected.square().sum()),
        "actual_sum_squared": float(actual.square().sum()),
        "dot_product": float((actual * expected).sum()),
        "max_abs_error": float(absolute[worst]),
        "max_abs_reference": float(expected.abs().max()),
        "max_abs_error_actual": float(actual[worst]),
        "max_abs_error_reference": float(expected[worst]),
        "max_abs_error_flat_index": worst,
        "different_elements": int((actual != expected).sum()),
        "tolerance_violations": int((absolute > 0.125 + 0.02 * expected.abs()).sum()),
        "max_pointwise_relative_nonzero": float(relative[worst_relative]),
        "max_relative_error_actual": float(actual[worst_relative]),
        "max_relative_error_reference": float(expected[worst_relative]),
        "max_relative_error_flat_index": worst_relative,
        "zero_reference_count": int((~nonzero).sum()),
        "max_abs_error_zero_reference": float(absolute[~nonzero].max()) if (~nonzero).any() else 0.0,
    }


def aggregate(parts):
    result = {}
    sums = [
        "numel",
        "sum_abs_error",
        "sum_squared_error",
        "reference_sum_squared",
        "actual_sum_squared",
        "dot_product",
        "different_elements",
        "tolerance_violations",
        "zero_reference_count",
    ]
    for key in sums:
        result[key] = sum(p[key] for p in parts)
    for key in ["max_abs_error", "max_abs_reference", "max_pointwise_relative_nonzero", "max_abs_error_zero_reference"]:
        result[key] = max(p[key] for p in parts)
    n, squared, reference, actual = (
        result[k] for k in ["numel", "sum_squared_error", "reference_sum_squared", "actual_sum_squared"]
    )
    result["mean_abs_error"] = result["sum_abs_error"] / n
    result["rmse"] = math.sqrt(squared / n)
    result["reference_rms"] = math.sqrt(reference / n)
    result["relative_l2_error"] = math.sqrt(squared / reference) if reference else (math.inf if squared else 0.0)
    if reference and actual:
        result["cosine_similarity"] = max(-1.0, min(1.0, result["dot_product"] / math.sqrt(reference * actual)))
    else:
        result["cosine_similarity"] = 1.0 if reference == actual == 0 else 0.0
    result["equal_fraction"] = 1 - result["different_elements"] / n
    result["normalized_max_abs_error"] = (
        result["max_abs_error"] / result["max_abs_reference"] if result["max_abs_reference"] else 0.0
    )
    result["per_rank"] = parts
    return result


def _checkpoint_weights(checkpoint, rank):
    from safetensors import safe_open

    root = Path(checkpoint)
    index = json.loads((root / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for projection, name in [
        ("o_proj", "model.language_model.layers.3.self_attn.o_proj"),
        ("down_proj", "model.language_model.layers.0.mlp.down_proj"),
    ]:
        with safe_open(str(root / index[name + ".weight"]), framework="pt", device="cpu") as handle:
            full = handle.get_tensor(name + ".weight")
        with safe_open(str(root / index[name + ".weight_scale"]), framework="pt", device="cpu") as handle:
            scale = handle.get_tensor(name + ".weight_scale")
        assert full.dtype == torch.int8 and full.shape[1] % 2 == 0
        local_k = full.shape[1] // 2
        # RowParallelLinear shards checkpoint [N, K] over K, then the dynamic
        # scheme transposes to [K_local, N]. BF16 deployment parameters also
        # cast the checkpoint's FP32 scales to BF16 before loading completes.
        local = full[:, rank * local_k : (rank + 1) * local_k].t().contiguous()
        weights[projection] = (local, scale.flatten().to(torch.bfloat16), name)
    return weights


def worker(rank, label, port, output_dir, checkpoint, seeds):
    torch.set_num_threads(4)
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    cpu_group = dist.new_group(backend="gloo")
    backend = dist.distributed_c10d._get_default_group()._get_backend(torch.device("npu"))
    hcom = backend.get_hccl_comm_name(rank)
    rows = []
    shapes = [("padding", 17, 256, 256), ("o_proj_padding", 257, 3072, 5120)]
    shapes += [
        (projection, m, k, 5120)
        for projection, k in [("o_proj", 3072), ("down_proj", 8704)]
        for m in [128, 256, 512, 1024, 2048, 4096]
    ]
    weights = _checkpoint_weights(checkpoint, rank) if checkpoint else {}
    if checkpoint:
        shapes = [
            (projection, m, weight.shape[0], weight.shape[1])
            for projection, (weight, _, _) in weights.items()
            for m in [257, 2048, 4096]
        ]
    try:
        for fmt in [2, 29]:
            for seed in seeds:
                for projection, m, k, n in shapes:
                    torch.manual_seed(seed + rank)
                    padding = (-m) % 2
                    x = torch.randn(m, k, device="npu", dtype=torch.bfloat16) * (rank + 1)
                    if checkpoint:
                        cpu_weight, cpu_scale, weight_key = weights[projection]
                        weight = cpu_weight.to("npu")
                        weight_scale = cpu_scale.to("npu")
                    else:
                        weight = torch.randint(-8, 8, (k, n), device="npu", dtype=torch.int8)
                        weight_scale = torch.linspace(0.01, 0.04, n, device="npu").to(torch.bfloat16) * (rank + 1)
                        weight_key = None
                    weight = torch_npu.npu_format_cast(weight, fmt)
                    assert torch_npu.get_npu_format(weight) == fmt
                    quantized, token_scale = torch_npu.npu_dynamic_quant(x)
                    local = torch_npu.npu_quant_matmul(
                        quantized, weight, weight_scale, pertoken_scale=token_scale, output_dtype=torch.bfloat16
                    )
                    expected = torch.empty(((m + padding) // 2, n), device="npu", dtype=torch.bfloat16)
                    dist.reduce_scatter_tensor(expected, F.pad(local, (0, 0, 0, padding)))
                    actual = torch_npu.npu_mm_reduce_scatter_base(
                        F.pad(quantized, (0, 0, 0, padding)),
                        weight,
                        hcom,
                        2,
                        x1_scale=F.pad(token_scale.reshape(-1, 1), (0, 0, 0, padding), value=1.0),
                        x2_scale=weight_scale.float().reshape(1, -1),
                        output_dtype=torch.bfloat16,
                        comm_mode="aiv",
                    )
                    # Exclude the padded token row from reported statistics;
                    # independently verify that it is zero on both paths.
                    valid_rows = min(actual.shape[0], max(0, m - rank * actual.shape[0]))
                    assert bool((actual[valid_rows:] == 0).all()) and bool((expected[valid_rows:] == 0).all())
                    part = metrics(actual[:valid_rows], expected[:valid_rows])
                    part["rank"] = rank
                    part["peak_allocated_bytes"] = torch.npu.max_memory_allocated()
                    parts = [None, None]
                    dist.all_gather_object(parts, part, group=cpu_group)
                    result = aggregate(parts)
                    row = {
                        "weight_source": checkpoint or "random_int8",
                        "weight_key": weight_key,
                        "topology": label,
                        "visible_devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                        "format": "ND" if fmt == 2 else "NZ",
                        "seed": seed,
                        "projection": projection,
                        "M": m,
                        "K_local": k,
                        "N": n,
                        "padding": padding,
                        **result,
                    }
                    if rank == 0:
                        rows.append(row)
                        Path(output_dir, f"mmrs-error-{label}.json").write_text(json.dumps(rows, indent=2))
                        print(
                            json.dumps(
                                {
                                    key: row[key]
                                    for key in [
                                        "topology",
                                        "format",
                                        "seed",
                                        "projection",
                                        "M",
                                        "max_abs_error",
                                        "rmse",
                                        "relative_l2_error",
                                        "cosine_similarity",
                                        "equal_fraction",
                                        "tolerance_violations",
                                    ]
                                }
                            ),
                            flush=True,
                        )
                    assert result["tolerance_violations"] == 0, row
                    del x, weight, weight_scale, quantized, token_scale, local, expected, actual
                    torch.npu.empty_cache()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--output-dir", default="/workspace")
    p.add_argument("--checkpoint")
    p.add_argument("--seeds", type=int, nargs="+", default=[19, 123, 2026])
    a = p.parse_args()
    Path(a.output_dir).mkdir(parents=True, exist_ok=True)
    mp.spawn(worker, args=(a.label, a.port, a.output_dir, a.checkpoint, a.seeds), nprocs=2, join=True)
