# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 cache with optional ModelSlim Q/K rotation, V rotation and V scale."""

from functools import partial

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.config import supports_c4_mtp
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.utils import C4_MXFP_KV_CACHE_DTYPE, is_c4_mxfp_kv_quant

from .mxfp_c8 import AscendC8MXFPKVCacheAttentionMethod

C4_HEAD_SIZES = (128, 256)
_C4_ROTATION_PAIRS = {"qk": ("q_rot", "k_rot"), "v": ("v_rot", "o_rot")}
C4_CACHE_SUFFIX_MAP = {
    ".self_attn.v_proj.kv_cache_scale": ".self_attn.attn.v_cache_scale",
    ".self_attn.v_proj.kv_cache_offset": None,
    **{f".self_attn.{name}": f".self_attn.attn._mxfp_{name}" for pair in _C4_ROTATION_PAIRS.values() for name in pair},
}


def _validate_mxfp4_mtp(speculative) -> None:
    if speculative is None:
        return
    # SpeculativeConfig normalizes model-specific MTP aliases before loading.
    if speculative.method != "mtp" or not supports_c4_mtp(speculative):
        raise NotImplementedError("ModelSlim C4 requires a supported native MTP target and draft pair")
    if speculative.kv_cache_dtype not in (None, C4_MXFP_KV_CACHE_DTYPE):
        raise ValueError("ModelSlim C4 MTP requires speculative_config.kv_cache_dtype to be omitted or set to mxfp4")


def _c4_scale_loader(param: torch.Tensor, loaded_weight: torch.Tensor, *, head_size: int = 256) -> None:
    if loaded_weight.dtype != torch.uint8 or not loaded_weight.numel() or loaded_weight.numel() % head_size:
        raise ValueError("C4 V scale must contain uint8 E8M0 bytes for complete heads")
    if not param.numel() or param.numel() % head_size:
        raise ValueError("C4 V scale destination must contain complete heads")
    values = loaded_weight.detach().cpu()
    if ((values == 0) | (values == 255)).any():
        raise ValueError("C4 V scales must be finite with finite reciprocals")
    scales = loaded_weight.reshape(-1, head_size)
    local_heads = param.numel() // head_size
    if scales.size(0) != local_heads:
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        global_heads = scales.size(0)
        if max(global_heads, tp_size) % min(global_heads, tp_size):
            raise ValueError(f"C4 V scale has {global_heads} heads incompatible with TP={tp_size}")
        if local_heads != max(1, global_heads // tp_size):
            raise ValueError(f"C4 V scale rank expects {local_heads} heads for {global_heads} heads at TP={tp_size}")
        replicas = max(1, tp_size // global_heads)
        scales = scales.narrow(0, (tp_rank // replicas) * local_heads, local_heads)
    param.data.copy_(scales.view_as(param))


def _c4_fp32_scale_loader(param: torch.Tensor, loaded_weight: torch.Tensor, *, head_size: int = 256) -> None:
    """Round ModelSlim's per-channel FP32 scales once, before TP slicing and reciprocal computation."""
    if loaded_weight.dtype != torch.float32:
        raise ValueError("C4 v_proj.v_scale must be FP32")
    values = loaded_weight.detach().cpu()
    if not (torch.isfinite(values) & (values > 0)).all():
        raise ValueError("C4 FP32 V scales must be positive and finite")
    # A numeric cast to uint8 would truncate fractional scales. Preserve the E8M0 bit pattern.
    _c4_scale_loader(param, values.to(torch.float8_e8m0fnu).view(torch.uint8), head_size=head_size)


def _unexpected_v_scale(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    raise ValueError("C4 checkpoint contains a V scale not declared in the layer quantization description")


def _c4_rotation_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    if loaded_weight.dtype != torch.float32 or tuple(loaded_weight.shape) != tuple(param.shape):
        raise ValueError("C4 rotation must be an FP32 [head_dim, head_dim] matrix")
    param.data.copy_(loaded_weight)


def _set_c4_buffer(layer: torch.nn.Module, name: str, value: torch.Tensor) -> None:
    # Layerwise reload restores the original non-persistent buffers used by captured graphs.
    buffer = getattr(layer, name, None)
    if buffer is None:
        layer.register_buffer(name, value, persistent=False)
    else:
        buffer.copy_(value)


class AscendC4MXFPKVCacheAttentionMethod(AscendC8MXFPKVCacheAttentionMethod):
    def __init__(self, quant_description: dict, prefix: str):
        super().__init__(quant_description, prefix)
        parent = prefix.removesuffix(".attn")
        scale_key = parent + ".v_proj.kv_cache_scale"
        fp32_key = parent + ".v_proj.v_scale"
        fa_key = parent + ".fa_v.scale"
        declared = [key for key in (scale_key, fp32_key, fa_key) if key in quant_description]
        if len(declared) > 1:
            raise ValueError(f"Ambiguous C4 V scale for {prefix}: {declared}")
        self.has_v_scale = bool(declared)
        self.scale_loader = _c4_scale_loader
        recipe = quant_description.get(parent + ".quant_type")
        if recipe == "V_MXFP4_PER_CHANNEL" and fa_key not in quant_description:
            raise ValueError(f"Missing C4 V scale declaration for {fa_key}")
        if fa_key in quant_description:
            if recipe != "V_MXFP4_PER_CHANNEL" or quant_description[fa_key] != "FAQuant":
                raise ValueError(f"Expected V_MXFP4_PER_CHANNEL and FAQuant for {fa_key}")
        if fp32_key in quant_description:
            if quant_description[fp32_key] != "FP4_E2M1_PER_CHANNEL":
                raise ValueError(f"Expected FP4_E2M1_PER_CHANNEL for {fp32_key}")
            self.scale_loader = _c4_fp32_scale_loader
        elif recipe == "V_FP4_E2M1_PER_CHANNEL":
            raise ValueError(f"Missing C4 V scale declaration for {fp32_key}")
        if quant_description.get("kv_cache_type", "V4") != "V4" or quant_description.get(scale_key, "V4") != "V4":
            raise ValueError(f"MXFP4 requires ModelSlim V4 for the V scale of {prefix}")
        self.rotation_pairs = {}
        for group, (first, second) in _C4_ROTATION_PAIRS.items():
            present = f"{parent}.{first}" in quant_description
            if present != (f"{parent}.{second}" in quant_description):
                raise ValueError(f"{prefix} must declare {first} and {second} together")
            if present:
                self.rotation_pairs[group] = (first, second)

    def create_weights(self, layer):
        from vllm_ascend.attention.attention_c4_mxfp import (
            AscendC4MXFPAttentionBackend,
            AscendC4MXFPAttentionBackendImpl,
        )

        super().create_weights(layer)
        # QFA reads V scales from the layer, so disable the inherited C8 cache adapter.
        layer.kv_cache_adapter = None
        layer.static_kv_cache_components = ()
        layer.kv_cache_torch_dtype = torch.uint8
        layer.attn_backend = AscendC4MXFPAttentionBackend
        layer.impl.__class__ = AscendC4MXFPAttentionBackendImpl
        config = get_current_vllm_config()
        _validate_mxfp4_mtp(config.speculative_config)
        if not is_c4_mxfp_kv_quant(config) or config.kv_transfer_config is not None:
            raise ValueError("ModelSlim C4 requires --kv-cache-dtype mxfp4 and local KV cache")
        if (
            layer.head_size not in C4_HEAD_SIZES
            or layer.head_size_v != layer.head_size
            or config.model_config.dtype != torch.bfloat16
        ):
            raise ValueError("ModelSlim C4 requires BF16 attention with D=Dv in {128, 256}")
        if self.has_v_scale:
            layer.v_cache_scale.data.fill_(255)  # A declared scale must be loaded.
            layer.v_cache_scale.weight_loader = partial(self.scale_loader, head_size=layer.head_size_v)
        else:
            layer.v_cache_scale.weight_loader = _unexpected_v_scale
        for pair in self.rotation_pairs.values():
            for name in pair:
                matrix = torch.nn.Parameter(
                    torch.full((layer.head_size, layer.head_size), float("nan"), dtype=torch.float32),
                    requires_grad=False,
                )
                matrix.weight_loader = _c4_rotation_loader
                layer.register_parameter(f"_mxfp_{name}", matrix)

    @staticmethod
    def _prepare_static_scale(layer, raw):
        # QFA consumes one identical E8M0 byte per 32-token half. Upload
        # flat ND bytes once, outside graph capture, after TP slicing.
        paired = torch.stack((raw, raw), dim=-1).reshape(-1).to(layer.v_cache_scale.device)
        descale = paired.view(layer.num_kv_heads, layer.head_size_v, 2).view(torch.float8_e8m0fnu)
        _set_c4_buffer(layer, "_mxfp_static_v_descale", descale)
        logger.info_once("MXFP4 static V scale enabled. QFA reads layer scales without a paged V scale cache.")

    def process_weights_after_loading(self, layer):
        if not self.has_v_scale:
            layer.v_cache_scale.data.fill_(127)  # E8M0 encoding of 1.
        raw = layer.v_cache_scale.detach().cpu()
        if ((raw == 0) | (raw == 255)).any():
            raise ValueError("C4 checkpoint V scale was not loaded or has invalid E8M0 values")

        for group, (first, second) in self.rotation_pairs.items():
            matrix = getattr(layer, f"_mxfp_{first}").detach().cpu()
            other = getattr(layer, f"_mxfp_{second}").detach().cpu()
            if not torch.isfinite(matrix).all() or not torch.equal(matrix, other.T if group == "v" else other):
                raise ValueError(f"{self.prefix} requires matching finite {first} and {second} matrices")

        super().process_weights_after_loading(layer)
        self._prepare_static_scale(layer, raw)
        # Keep both orientations contiguous. Cube consumes the exported matrix
        # directly, while the unfused input matmul uses its transpose.
        for group, (first, second) in self.rotation_pairs.items():
            name = f"_mxfp_{group}_rotation"
            matrix_t = getattr(layer, f"_mxfp_{first}").detach().bfloat16()
            _set_c4_buffer(layer, name, matrix_t.T.contiguous())
            _set_c4_buffer(layer, name + "_t", matrix_t)
            delattr(layer, f"_mxfp_{first}")
            delattr(layer, f"_mxfp_{second}")

        layer.impl.use_tilelang_qkv = (
            HAS_TILELANG
            and "qk" in self.rotation_pairs
            and layer.v_cache_scale_float_reciprocal.dtype == torch.bfloat16
            and get_current_hardware_profile().supports(HardwareCapability.SUPPORT_TILELANG)
        )
