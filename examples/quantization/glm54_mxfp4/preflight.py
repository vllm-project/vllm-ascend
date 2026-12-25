# SPDX-License-Identifier: Apache-2.0
"""Check GLM Loop metadata and local safetensors headers without materializing any tensor."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open

GROUP_SIZE = 32
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def check(root: Path, metadata_only: bool):
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != "glm_loop":
        raise ValueError("Expected a GLM Loop checkpoint")
    t = config["text_config"]
    q = config["quantization_config"]
    if q.get("quant_method") != "mxfp4" or not q.get("fp8_channelwise_layers") or "config_groups" in q:
        raise ValueError("Expected MXFP4 experts and channelwise FP8 projections")
    if q.get("group_size", GROUP_SIZE) != GROUP_SIZE or set(q["fp8_channelwise_layers"]).intersection(
        q.get("ignore", [])
    ):
        raise ValueError("Invalid group size or conflicting projection metadata")
    channels = set(q["fp8_channelwise_layers"])
    layers = t["num_hidden_layers"] + t.get("num_nextn_predict_layers", 0)
    experts = {
        f"model.language_model.layers.{idx}.mlp.experts.{expert}.{proj}"
        for idx in range(t["first_k_dense_replace"], layers)
        for expert in range(t["n_routed_experts"])
        for proj in PROJECTIONS
    }
    for idx in range(t["first_k_dense_replace"], layers):
        key = f"model.language_model.layers.{idx}.mlp.shared_experts.down_proj"
        if key not in channels:
            raise ValueError(f"Missing {key} in fp8_channelwise_layers")
    index = root / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"] if index.is_file() else None
    if metadata_only and not weight_map:
        raise ValueError("Metadata-only validation requires a weight index")
    headers = {}
    if not metadata_only:
        shards = set(weight_map.values()) if weight_map else {"model.safetensors"}
        for shard in sorted(shards):
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError(f"Invalid shard name {shard!r}")
            with safe_open(root / shard, framework="pt", device="cpu") as handle:
                for key in handle.keys():  # noqa: SIM118 - safe_open does not implement iteration.
                    if key in headers or (weight_map is not None and weight_map.get(key) != shard):
                        raise ValueError(f"Duplicate or misplaced tensor {key}")
                    view = handle.get_slice(key)
                    headers[key] = (view.get_dtype(), view.get_shape())
        if weight_map is not None and headers.keys() != weight_map.keys():
            raise ValueError("Checkpoint contents disagree with the weight index")
    keys = weight_map.keys() if weight_map else headers.keys()
    scales = {name.removesuffix(".weight_scale") for name in keys if name.endswith(".weight_scale")}
    if scales != experts | channels:
        raise ValueError(f"Unexpected or missing scale for {next(iter(scales ^ (experts | channels)))}")
    for name in experts | channels:
        if name + ".weight" not in keys:
            raise ValueError(f"Missing {name}.weight")
        if metadata_only:
            continue
        dtype, shape = headers[name + ".weight"]
        scale_dtype, scale_shape = headers[name + ".weight_scale"]
        if name in experts:
            n, k = t["moe_intermediate_size"], t["hidden_size"]
            if name.endswith(".down_proj"):
                n, k = k, n
            valid = (
                dtype == "U8"
                and shape == [n, k // 2]
                and scale_dtype in ("U8", "F8_E8M0")
                and scale_shape == [n, k // GROUP_SIZE]
            )
        else:
            valid = dtype == "F8_E4M3" and len(shape) == 2 and scale_dtype == "F32" and scale_shape == [shape[0], 1]
        if not valid:
            raise ValueError(f"Incompatible {name}: {dtype} {shape}, {scale_dtype} {scale_shape}")
    print(
        "Metadata only" if metadata_only else "Local headers",
        len(keys),
        "tensors,",
        len(experts),
        "MXFP4,",
        len(channels),
        "FP8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    check(args.model, args.metadata_only)
