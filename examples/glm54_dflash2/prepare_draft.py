# SPDX-License-Identifier: Apache-2.0
"""Replicate complete KV heads for equal TP partitions in an unquantized DFlash2 draft."""

import argparse
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def replicate_kv(tensor, kv_heads, head_dim, copies):
    if tensor.shape[0] != kv_heads * head_dim or tensor.dtype != torch.bfloat16:
        raise ValueError("Expected a BF16 projection with one contiguous row group per KV head")
    return tensor.unflatten(0, (kv_heads, head_dim)).repeat_interleave(copies, dim=0).flatten(0, 1)


def prepare(source: Path, destination: Path, tp: int):
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("architectures") != ["DFlash2DraftModel"]:
        raise ValueError("Expected a DFlash2 draft checkpoint")
    text = config["transformer_layer_config"]
    q, kv, dim = text["num_attention_heads"], text["num_key_value_heads"], text["head_dim"]
    if tp < 1 or q % tp or q % kv:
        raise ValueError("Query heads must be divisible by TP and the original KV head count")
    expanded = math.lcm(kv, tp)
    if kv % tp == 0 or tp % kv == 0:
        raise ValueError("This TP already supports the original KV heads. Use the original draft.")
    if text.get("quantization_config") or config.get("quantization_config"):
        raise ValueError("Quantized draft projections are not supported")
    weights = load_file(source / "model.safetensors", device="cpu")
    expected = {(i, projection) for i in range(text["num_hidden_layers"]) for projection in ("k_proj", "v_proj")}
    for name, weight in weights.items():
        parts = name.split(".")
        if len(parts) < 5 or parts[-3] != "self_attn":
            continue
        if parts[-2] == "qkv_proj":
            raise ValueError("Expected separate K and V projections")
        if parts[-2] not in ("k_proj", "v_proj"):
            continue
        if parts[-1] not in ("weight", "bias"):
            raise ValueError(f"Unexpected projection parameter {name}")
        if parts[-1] == "weight":
            expected.remove((int(parts[-4]), parts[-2]))
        weights[name] = replicate_kv(weight, kv, dim, expanded // kv)
    if expected:
        raise ValueError(f"Missing DFlash2 projection weights: {sorted(expected)}")
    text["num_key_value_heads"] = expanded
    destination.mkdir(parents=True, exist_ok=False)
    save_file(weights, destination / "model.safetensors", metadata={"format": "pt"})
    for name in ("config.py", "mask_embedding.pt", "generation_config.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, destination / name)
    (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tp", required=True, type=int)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.tp)
