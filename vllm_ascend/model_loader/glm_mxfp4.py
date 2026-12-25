# SPDX-License-Identifier: Apache-2.0
"""Load mixed GLM Loop shards through vLLM's safetensors reader."""

from collections.abc import Iterable, Iterator
from dataclasses import replace

import torch
from vllm.model_executor.model_loader import DefaultModelLoader, register_model_loader

from vllm_ascend.quantization.glm_mxfp4 import BF16_PROJECTIONS, GLM_MXFP4


@register_model_loader(GLM_MXFP4)
class GlmMXFP4Loader(DefaultModelLoader):
    """Reuse the vLLM safetensors reader, including expert-parallel filtering."""

    def __init__(self, load_config):
        super().__init__(replace(load_config, load_format="safetensors"))

    def get_all_weights(self, model_config, model):
        if model_config.quantization != GLM_MXFP4:
            raise ValueError(f"Expected {GLM_MXFP4} quantization, got {model_config.quantization}")
        yield from adapt_weights(super().get_all_weights(model_config, model))


def adapt_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
    """Keep packed expert bytes intact and materialize the two BF16-only projections."""
    pending = {}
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
