"""Explicit Q/K RMSNorm + RoPE fusion shared by attention implementations."""

import torch
import vllm.envs as envs
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.layernorm import AscendRMSNorm
from vllm_ascend.ops.rotary_embedding import AscendRotaryEmbedding, AscendYaRNRotaryEmbedding
from vllm_ascend.utils import enable_sp


def _is_contiguous_on_device(tensor: torch.Tensor, device: torch.device) -> bool:
    return tensor.device == device and tensor.is_contiguous()


def _is_compatible_norm_tensor(tensor: torch.Tensor, qkv: torch.Tensor, head_dim: int) -> bool:
    return tensor.shape == (head_dim,) and tensor.dtype == qkv.dtype and _is_contiguous_on_device(tensor, qkv.device)


def _supports_norm(norm: torch.nn.Module, qkv: torch.Tensor, head_dim: int) -> bool:
    return (
        type(norm) in (RMSNorm, AscendRMSNorm)
        and norm.has_weight
        and norm.pass_weight
        and norm.variance_size_override is None
        and _is_compatible_norm_tensor(norm.weight, qkv, head_dim)
    )


def maybe_fused_qknorm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_norm: torch.nn.Module,
    k_norm: torch.nn.Module,
    rotary_emb: torch.nn.Module,
    q_size: int,
    kv_size: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Return fused Q, K, V for eligible Qwen3 attention, or None for fallback."""
    if not HAS_TRITON or envs.VLLM_BATCH_INVARIANT:
        return None
    if not get_ascend_config().ascend_compilation_config.fuse_qknorm_rope:
        return None
    if not get_current_hardware_profile().supports(HardwareCapability.QK_NORM_ROPE_FUSION):
        return None

    if qkv.dtype != torch.bfloat16 or qkv.ndim != 2 or not qkv.is_contiguous():
        return None
    if positions.dtype != torch.int64 or positions.ndim != 1 or not _is_contiguous_on_device(positions, qkv.device):
        return None
    if qkv.shape[0] == 0 or qkv.shape[0] != positions.shape[0]:
        return None
    if head_dim != 128 or q_size <= 0 or kv_size <= 0:
        return None
    if q_size % head_dim or kv_size % head_dim or qkv.shape[-1] != q_size + 2 * kv_size:
        return None

    if type(rotary_emb) not in (AscendRotaryEmbedding, AscendYaRNRotaryEmbedding):
        return None
    if not rotary_emb.is_neox_style or rotary_emb.head_size != head_dim:
        return None
    if rotary_emb.use_mtp and enable_sp():
        return None
    rope_dim = rotary_emb.rotary_dim
    cache = rotary_emb.cos_sin_cache
    if rope_dim <= 0 or rope_dim > head_dim or rope_dim % 2:
        return None
    if cache.ndim != 2 or cache.shape[-1] != rope_dim or cache.dtype != qkv.dtype:
        return None
    if not _is_contiguous_on_device(cache, qkv.device):
        return None

    if not _supports_norm(q_norm, qkv, head_dim) or not _supports_norm(k_norm, qkv, head_dim):
        return None
    eps = q_norm.variance_epsilon
    if eps not in (1e-6, 1e-5) or k_norm.variance_epsilon != eps:
        return None

    q_bias = q_norm.bias if getattr(q_norm, "bias_loaded", False) else None
    k_bias = k_norm.bias if getattr(k_norm, "bias_loaded", False) else None
    if (q_bias is None) != (k_bias is None):
        return None
    if q_bias is not None and k_bias is not None:
        if not _is_compatible_norm_tensor(q_bias, qkv, head_dim) or not _is_compatible_norm_tensor(
            k_bias, qkv, head_dim
        ):
            return None
    return DeviceOperator.split_qkv_rmsnorm_rope(
        input=qkv,
        q_weight=q_norm.weight,
        k_weight=k_norm.weight,
        q_hidden_size=q_size,
        kv_hidden_size=kv_size,
        head_dim=head_dim,
        eps=eps,
        q_bias=q_bias,
        k_bias=k_bias,
        cos_sin_cache=cache,
        positions=positions,
    )
