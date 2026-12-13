# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 cache with optional ModelSlim Q/K rotation, V rotation and V scale."""

import torch
from vllm.config import get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.utils import enable_custom_op

from .mxfp_c8 import AscendC8MXFPKVCacheAttentionMethod

C4_HEAD_SIZE = 256
C4_SCALE_GROUP_SIZE = 32
C4_SCALE_ALGORITHM = 2
C4_QUANT_MAX = 7.25
C4_QUANT_SCHEMA = 2
_C4_ROTATION_PAIRS = {"qk": ("q_rot", "k_rot"), "v": ("v_rot", "o_rot")}
C4_CACHE_SUFFIX_MAP = {
    ".self_attn.v_proj.kv_cache_scale": ".self_attn.attn.v_cache_scale",
    ".self_attn.v_proj.kv_cache_offset": None,
    **{f".self_attn.{name}": f".self_attn.attn._mxfp_{name}" for pair in _C4_ROTATION_PAIRS.values() for name in pair},
}


def _validate_mxfp4_mtp(speculative) -> None:
    if speculative is None:
        return
    # Upstream normalizes the legacy qwen3_5_mtp method to mtp.
    draft_config = getattr(speculative, "draft_model_config", None)
    draft_hf_config = getattr(draft_config, "hf_config", None)
    if speculative.method not in ("mtp", "qwen3_5_mtp") or (
        getattr(draft_hf_config, "model_type", None) != "qwen3_5_mtp"
    ):
        raise NotImplementedError("ModelSlim C4 supports Qwen3.5/3.6 native MTP only")
    if speculative.kv_cache_dtype not in (None, "mxfp4"):
        raise ValueError("ModelSlim C4 MTP requires speculative_config.kv_cache_dtype to be omitted or set to mxfp4")


def _c4_scale_loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
    if loaded_weight.dtype != torch.uint8 or not loaded_weight.numel() or loaded_weight.numel() % C4_HEAD_SIZE:
        raise ValueError("C4 V scale must contain uint8 E8M0 bytes for complete 256-channel heads")
    if not param.numel() or param.numel() % C4_HEAD_SIZE:
        raise ValueError("C4 V scale destination must contain complete 256-channel heads")
    values = loaded_weight.detach().cpu()
    if ((values == 0) | (values == 255)).any():
        raise ValueError("C4 V scales must be finite with finite reciprocals")
    scales = loaded_weight.reshape(-1, C4_HEAD_SIZE)
    local_heads = param.numel() // C4_HEAD_SIZE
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
        self.has_v_scale = scale_key in quant_description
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
        layer.kv_cache_torch_dtype = torch.uint8
        layer.attn_backend = AscendC4MXFPAttentionBackend
        layer.impl.__class__ = AscendC4MXFPAttentionBackendImpl
        config = get_current_vllm_config()
        _validate_mxfp4_mtp(config.speculative_config)
        if config.cache_config.cache_dtype != "mxfp4" or config.kv_transfer_config is not None:
            raise ValueError("ModelSlim C4 requires --kv-cache-dtype mxfp4 and local KV cache")
        if (
            layer.head_size != C4_HEAD_SIZE
            or layer.head_size_v != C4_HEAD_SIZE
            or config.model_config.dtype != torch.bfloat16
        ):
            raise ValueError("ModelSlim C4 requires BF16 attention with D=Dv=256")
        layer.impl.qk_quant_options = {
            "block_size": C4_SCALE_GROUP_SIZE,
            "scale_alg": C4_SCALE_ALGORITHM,
            "dst_type_max": C4_QUANT_MAX,
        }
        layer.impl.qfa_quant_schema = C4_QUANT_SCHEMA
        if self.has_v_scale:
            layer.v_cache_scale.data.fill_(255)  # A declared scale must be loaded.
        layer.v_cache_scale.weight_loader = _c4_scale_loader if self.has_v_scale else _unexpected_v_scale
        for pair in self.rotation_pairs.values():
            for name in pair:
                matrix = torch.nn.Parameter(
                    torch.full((C4_HEAD_SIZE, C4_HEAD_SIZE), float("nan"), dtype=torch.float32), requires_grad=False
                )
                matrix.weight_loader = _c4_rotation_loader
                layer.register_parameter(f"_mxfp_{name}", matrix)

    @staticmethod
    def _prepare_static_scale(layer, raw):
        if get_ascend_config().mxfp4_static_v_scale:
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

        layer.impl.use_fused_prepare = (
            "qk" in self.rotation_pairs
            and layer.v_cache_scale_float_reciprocal.dtype == torch.bfloat16
            and get_current_hardware_profile().supports(HardwareCapability.MXFP4_QKV_PREPARE)
            and enable_custom_op()
            and hasattr(torch.ops._C_ascend, "qkv_rotate_quant_cache")
        )
