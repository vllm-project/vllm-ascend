# SPDX-License-Identifier: Apache-2.0
"""Load mixed GLM Loop shards through vLLM's safetensors reader."""

from collections.abc import Iterable, Iterator
from dataclasses import replace

import torch
from vllm.model_executor.model_loader import DefaultModelLoader, register_model_loader

from vllm_ascend.model_loader import GLM_MXFP4_LOAD_FORMAT, is_glm_mxfp4_checkpoint

GROUP_SIZE = 32
BF16_PROJECTIONS = (".self_attn.kv_b_proj", ".self_attn.indexer.wk")
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
EXPERT_SCHEME = "W4A8_MXFP"
LINEAR_SCHEME = "W8A8FP8_DYNAMIC"


def modelslim_description(config: dict) -> dict:
    """Build a physical-layer recipe. ModelSlim handles the loop slot mapping."""
    channels = config.get("fp8_channelwise_layers")
    if config.get("quant_method") != "mxfp4" or not isinstance(channels, list) or not channels:
        raise ValueError("Expected an MXFP4 checkpoint with fp8_channelwise_layers")
    if config.get("group_size", GROUP_SIZE) != GROUP_SIZE:
        raise ValueError("MXFP4 routed experts require group_size=32")
    if any(not isinstance(name, str) or not name or ".experts." in name for name in channels):
        raise ValueError("Invalid channelwise FP8 projection name")
    ignored = config.get("ignore", [])
    if not isinstance(ignored, list) or any(
        not isinstance(name, str) or not name or ".experts." in name for name in ignored
    ):
        raise ValueError("Expected a list of ignored projection names")
    if set(channels).intersection(ignored):
        raise ValueError("A projection cannot be both ignored and channelwise FP8")
    result: dict[str, int | str] = {"group_size": GROUP_SIZE}
    for name in ignored:
        result[name + ".weight"] = "FLOAT"
    for name in channels:
        result[name + ".weight"] = "FLOAT" if name.endswith(BF16_PROJECTIONS) else LINEAR_SCHEME
        # ModelSlim selects the fused expert scheme from the three shards of
        # expert zero. Each routed layer in this checkpoint has a shared MLP.
        if name.endswith(".mlp.shared_experts.down_proj"):
            base = name.removesuffix("shared_experts.down_proj")
            for proj in PROJECTIONS:
                result[f"{base}experts.0.{proj}.weight"] = EXPERT_SCHEME
    if EXPERT_SCHEME not in result.values():
        raise ValueError("Missing shared expert projections in GLM Loop checkpoint")
    return result


@register_model_loader(GLM_MXFP4_LOAD_FORMAT)
class GlmMXFP4Loader(DefaultModelLoader):
    """Reuse the vLLM safetensors reader, including expert-parallel filtering."""

    def __init__(self, load_config):
        super().__init__(replace(load_config, load_format="safetensors"))

    def get_all_weights(self, model_config, model):
        if not is_glm_mxfp4_checkpoint(model_config):
            raise ValueError("The GLM MXFP4 loader requires a GLM Loop checkpoint with channelwise FP8.")
        yield from adapt_weights(super().get_all_weights(model_config, model))


def adapt_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
    """Keep packed expert bytes intact and materialize the two BF16-only projections."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, value in weights:
        prefix, _, field = name.rpartition(".")
        if ".mlp.experts." in prefix:
            if field == "weight_scale" and value.dtype == torch.float8_e8m0fnu:
                value = value.view(torch.uint8)
            if field in ("weight", "weight_scale") and value.dtype != torch.uint8:
                raise ValueError(f"{name} requires packed E2M1 or UE8M0 bytes, got {value.dtype}")
        if not prefix.endswith(BF16_PROJECTIONS) or field not in ("weight", "weight_scale"):
            yield name, value
            continue
        pair = pending.setdefault(prefix, {})
        if field in pair:
            raise ValueError(f"Duplicate tensor {name}")
        pair[field] = value
        if len(pair) == 2:
            w, scale = pair["weight"], pair["weight_scale"]
            if w.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
                raise ValueError(f"Expected E4M3 + FP32 for {prefix}")
            if w.ndim != 2 or scale.shape != (w.shape[0], 1):
                raise ValueError(f"Invalid channelwise shapes for {prefix}: {w.shape}, {scale.shape}")
            del pending[prefix]
            yield prefix + ".weight", w.float().mul_(scale).to(torch.bfloat16)
    if pending:
        raise ValueError(f"Missing FP8 weight or scale for {next(iter(pending))}")
