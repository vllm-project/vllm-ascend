# SPDX-License-Identifier: Apache-2.0
"""Check SAIL MXFP4 expert and FP8 linear parameters during loading."""

from types import MethodType

import torch
from vllm.config import get_current_vllm_config_or_none


def _checkpoint_tensor(name: str, loaded: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.uint8 and name.endswith("weight_scale") and loaded.dtype == torch.float8_e8m0fnu:
        # Numeric conversion would destroy the UE8M0 exponent bytes.
        return loaded.view(torch.uint8)
    if loaded.dtype != dtype:
        raise ValueError(f"{name} expected {dtype}, got {loaded.dtype}")
    return loaded


def _load_linear(layer, param, loaded_weight, *args, **kwargs):
    name = "weight_scale" if param is layer.weight_scale else "weight"
    tensor = _checkpoint_tensor(name, loaded_weight, param.dtype)
    layer._sail_linear_loader(param, tensor, *args, **kwargs)
    shard = args[0] if args else kwargs.get("loaded_shard_id")
    shards = layer._sail_linear_shards if shard is None else (shard if isinstance(shard, tuple) else (shard,))
    layer._sail_loaded[name].update(shards)


def _load_expert(layer, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
    # The generic expert loader permits narrower tensors for padded kernels.
    # Validate against the unpadded checkpoint dimensions before TP slicing.
    config = layer.moe_config
    n, k = config.intermediate_size, config.hidden_dim_unpadded
    if shard_id == "w2":
        n, k = k, n
    is_scale = weight_name.endswith("weight_scale")
    expected = (n, k // (32 if is_scale else 2))
    if loaded_weight.shape != expected:
        raise ValueError(
            f"{weight_name} expert {expert_id} {shard_id} expected {expected}, got {tuple(loaded_weight.shape)}"
        )
    tensor = _checkpoint_tensor(weight_name, loaded_weight, torch.uint8)
    success = layer._sail_expert_loader(param, tensor, weight_name, shard_id, expert_id, return_success=True)
    if success:
        # Only the upstream loader knows which physical experts this EP rank owns.
        name = "weight_scale" if is_scale else "weight"
        layer._sail_loaded[f"{shard_id}.{name}"].add(expert_id)
    return success if return_success else None


# AutoWeightsLoader checks this flag before forwarding expert and shard IDs.
_load_expert.supports_moe_loading = True  # type: ignore[attr-defined]


class SailCheckpointWeightCheck:
    """Track successful writes across all files and load_weights calls for one layer."""

    def __init__(self, prefix: str):
        self.prefix = prefix

    @classmethod
    def for_checkpoint(cls, prefix: str) -> "SailCheckpointWeightCheck | None":
        config = get_current_vllm_config_or_none()
        if config is not None and config.load_config.load_format == "dummy":
            return None
        return cls(prefix)

    def install_linear(self, layer, output_partition_sizes: list[int], loader) -> None:
        layer._sail_linear_shards = getattr(layer, "shard_ids", tuple(range(len(output_partition_sizes))))
        layer._sail_shards = len(layer._sail_linear_shards)
        layer._sail_loaded = {"weight": set(), "weight_scale": set()}
        # Bind to the layer so vLLM can detach loader references on layerwise reload.
        layer._sail_linear_loader = loader
        layer.weight.weight_loader = layer.weight_scale.weight_loader = MethodType(_load_linear, layer)

    def install_experts(self, layer, num_experts: int, loader) -> None:
        layer._sail_shards = num_experts
        shards = ("w1", "w2", "w3") if layer.moe_config.is_act_and_mul else ("w1", "w2")
        layer._sail_loaded = {f"{shard}.{name}": set() for shard in shards for name in ("weight", "weight_scale")}
        layer._sail_expert_loader = loader
        for param in (layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale):
            param.weight_loader = MethodType(_load_expert, layer)

    def validate(self, layer) -> None:
        required = layer._sail_shards
        missing = []
        for name, loaded in layer._sail_loaded.items():
            if len(loaded) != required:
                missing.append(f"{name} ({len(loaded)}/{required})")
            loaded.clear()
        if missing:
            raise ValueError(f"Incomplete SAIL checkpoint for {self.prefix}: missing {', '.join(missing)}")
