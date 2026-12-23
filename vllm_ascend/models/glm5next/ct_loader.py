# SPDX-License-Identifier: Apache-2.0
"""GLM MLP-only CT validation and packed expert loading."""

from collections.abc import Iterable, Iterator
from functools import wraps
from typing import Any, TypeVar, cast

import regex as re
import torch

from vllm_ascend.quantization import compressed_tensors_packed as ct

Weight = tuple[str, torch.Tensor]
Entry = TypeVar("Entry", bound=Weight | tuple[str, torch.Tensor, dict[str, Any]])
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_MLP_PROJECTION = re.compile(r"(?:.*\.)?mlp\.(?:(?:experts\.\d+|shared_experts)\.)?(?:gate|up|down|gate_up)_proj")
_QUANTIZED_SUFFIX = re.compile(
    r"weight_(packed|shape|scale|scale_inv|zero_point|offset)|(input|output)_(scale|zero_point)|scale_bias"
)


def glm5next_packed_mapping(inherited=None) -> dict[str, list[str]]:
    """Return fresh mappings, preserving inherited vision projections."""
    mapping = {name: list(parts) for name, parts in (inherited or {}).items()}
    mapping["gate_up_proj"] = ["gate_proj", "up_proj"]
    return mapping


def guard_glm_load(load):
    @wraps(load)
    def guarded(self, weights):
        try:
            return load(self, weights)
        except Exception:
            getattr(self, "_ct_loaded", {}).clear()
            raise

    return guarded


def _remote_packed_layer(model) -> bool:
    # Dense-only PP ranks must still enforce the checkpoint's MLP-only contract.
    config = model.quant_config
    prefix = getattr(model, "_ct_layer_prefix", "model.layers")
    return any(
        config._packed_group(config.get_scheme_dict(model, f"{prefix}.{i}.mlp.experts.0.gate_proj"))
        for i, kind in enumerate(getattr(model.config, "mlp_layer_types", ()))
        if kind == "sparse" and not getattr(model, "start_layer", 0) <= i < getattr(model, "end_layer", 0)
    )


def prepare_glm_packed_weights(model, weights: Iterable[Entry]) -> Iterator[Entry]:
    """Validate local dense and packed layers, converting only packed experts."""
    if getattr(getattr(model, "quant_config", None), "has_packed_w4a8", False) is not True:
        yield from weights
        return
    layers: dict[str, bool] = {}
    for name, module in model.named_modules():
        if not (match := _LAYER.search(name)):
            continue
        if getattr(module, "_mlp_is_moe", None) is False:
            layers[match[1]] = False
        if getattr(getattr(module, "scheme", None), "is_ct_packed", False) is True:
            layers[match[1]] = True
            # Share one write log across all local layers and all shards of this attempt.
            module._ct_loaded = model._ct_loaded = getattr(model, "_ct_loaded", {})
            for param in module.parameters(recurse=False):
                model._ct_loaded.setdefault(id(param), set())
    if not layers or not (any(layers.values()) or _remote_packed_layer(model)):
        yield from weights
        return
    config = model.config
    up = (config.moe_intermediate_size, config.hidden_size)
    shapes = {"gate_proj": up, "up_proj": up, "down_proj": up[::-1]}
    seen_gates = set()
    for entry in weights:
        name, tensor = cast(Weight, entry[:2])
        # Leave other PP stages, ignored layers and the other model to the native loader.
        if (match := _LAYER.search(name)) and match[1] not in layers:
            yield entry
            continue
        if name.endswith(".index_kpool_compress_gate"):
            if not tensor.is_floating_point():
                raise ValueError(f"MLP-only CT requires a floating KPool gate: {name} ({tensor.dtype})")
            if name in seen_gates:
                raise ValueError(f"Duplicate KPool gate parameters: {name}")
            seen_gates.add(name)
        stem, _, suffix = name.rpartition(".")
        if name.endswith((".hc_attn_fn", ".hc_ffn_fn")) and not tensor.is_floating_point():
            raise ValueError(f"mHC requires a floating-point parameter: {name}")
        quantized = _QUANTIZED_SUFFIX.fullmatch(suffix) or (suffix == "weight" and not tensor.is_floating_point())
        if quantized and not _MLP_PROJECTION.fullmatch(stem):
            raise ValueError(f"GLM CT requires an MLP-only checkpoint, found non-MLP quantization: {name}")
        if not (match and layers[match[1]] and ".mlp.experts." in name):
            if suffix in ("weight_packed", "weight_shape"):
                raise ValueError(f"Packed W4A8 requires a routed expert: {name}")
            yield entry
            continue
        expert, _, projection = stem.rpartition(".")
        if projection not in shapes or not expert.rsplit(".", 1)[-1].isdigit():
            raise ValueError(f"Expected a per-expert projection: {name}")
        shape = shapes[projection]
        if suffix == "weight_scale":
            if not tensor.is_floating_point() or tensor.shape != (shape[0], 1):
                raise ValueError(f"Invalid {name}: expected floating scale [{shape[0]}, 1], got {tensor.shape}")
            yield entry
        elif suffix == "weight_shape":
            if tensor.dtype != torch.int64 or tensor.ndim != 1 or tuple(tensor.tolist()) != shape:
                raise ValueError(f"Invalid {name}: expected INT64 shape metadata {shape}")
        elif suffix == "weight_packed":
            yield cast(Entry, (f"{stem}.weight", ct.repack_ct_int4(tensor.cpu(), shape), *entry[2:]))
        else:
            raise ValueError(f"Unexpected packed expert parameter: {name}")
