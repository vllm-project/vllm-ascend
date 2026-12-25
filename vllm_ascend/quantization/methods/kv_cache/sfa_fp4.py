# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Layout and latent rescaling for the Ascend 950 sparse MLA FP4 cache."""

import hashlib
import math

import torch

FP4_KV_GROUP_SIZE = 16
FP4_KV_LATENT_DIM = 512
FP4_KV_SCALE_BYTES = FP4_KV_LATENT_DIM // FP4_KV_GROUP_SIZE
FP4_KV_SMALL_GAMMA_RMS = 0.25


def fp4_sfa_packed_head_dim(latent_dim: int, rope_dim: int) -> int:
    if latent_dim != FP4_KV_LATENT_DIM or rope_dim not in (0, 64):
        raise ValueError("Ascend FP4 sparse KV requires a 512-wide latent and RoPE width of 0 or 64.")
    return latent_dim // 2 + FP4_KV_SCALE_BYTES + rope_dim


def fp4_sfa_latent_rescale(weight: torch.Tensor) -> float:
    """Choose a power of two at weight load for a small RMSNorm gamma."""
    rms = weight.float().square().mean().sqrt().item()
    if not math.isfinite(rms):
        raise ValueError("FP4 sparse KV requires finite latent RMSNorm weights.")
    if rms == 0.0 or rms >= FP4_KV_SMALL_GAMMA_RMS:
        return 1.0
    return math.ldexp(1.0, round(-math.log2(rms)))


def fp4_sfa_cache_identity(row_bytes: int, latent_scale: float) -> tuple[str, str]:
    """Identify the packed layout and the latent domain used to write it."""
    scale_hash = hashlib.sha256(float(latent_scale).hex().encode("ascii")).hexdigest()
    return f"fp4_{row_bytes}", scale_hash


def fp4_sfa_norm_bias(norm: torch.nn.Module) -> torch.Tensor | None:
    """Return the loaded norm bias when the checkpoint supplies one."""
    return getattr(norm, "bias", None) if getattr(norm, "bias_loaded", True) else None


def update_fp4_sfa_norm_buffers(norm: torch.nn.Module, scale: float, *, reserve_bias: bool = False) -> None:
    """Keep the FP4 RMSNorm operands at stable graph and sleep-mode addresses."""
    norm.fp4_latent_scale = float(scale)
    values = {"_fp4_kv_gamma": norm.weight.detach()}
    bias = getattr(norm, "bias", None)
    loaded_bias = fp4_sfa_norm_bias(norm)
    if loaded_bias is not None:
        values["_fp4_kv_bias"] = loaded_bias.detach()
    elif bias is not None and (reserve_bias or hasattr(norm, "_fp4_kv_bias")):
        values["_fp4_kv_bias"] = torch.zeros_like(bias)
    for name, value in values.items():
        scaled = value * scale
        existing = getattr(norm, name, None)
        if existing is None:
            norm.register_buffer(name, scaled, persistent=False)
        else:
            existing.copy_(scaled)
