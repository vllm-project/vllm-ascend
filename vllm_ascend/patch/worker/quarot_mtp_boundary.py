# SPDX-License-Identifier: Apache-2.0

"""Runtime for the QuaRot MTP boundary in Qwen3.5-family checkpoints."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load

from .gate_adapter import adapt_mtp_shared_expert_gate

# Existing checkpoint manifests serialize this exact identifier. Keep it stable across code renames.
QUAROT_MTP_SCHEME = "R6 MTP final norm original-basis evaluation + main-head gamma compensation"
_SIDECAR = "optional/mtp-boundary.safetensors"
_BLOCK_SIZE = 32


def load_quarot_mtp_boundary(model_path: str, hidden_size: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    root = Path(model_path)
    manifest_path = root / "mtp-boundary-manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("scheme") != QUAROT_MTP_SCHEME
        or manifest.get("runtime_overlay_required") is not True
        or manifest.get("sidecar") != _SIDECAR
    ):
        raise ValueError(f"Unsupported MTP boundary manifest: {manifest_path}")

    data = (root / _SIDECAR).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest.get("sha256"):
        raise ValueError(f"MTP boundary sidecar hash mismatch: {root / _SIDECAR}")
    with torch.device("cpu"):
        tensors = load(data)
        rotation = tensors["rotation_block"]
        gamma = tensors["main_norm_gamma"]
        if (
            hidden_size % _BLOCK_SIZE
            or rotation.shape != (_BLOCK_SIZE, _BLOCK_SIZE)
            or gamma.shape != (hidden_size,)
            or rotation.dtype != torch.float32
            or gamma.dtype != torch.float32
            or not torch.isfinite(rotation).all().item()
            or not (torch.isfinite(gamma) & (gamma > 0)).all().item()
        ):
            raise ValueError(f"Invalid QuaRot MTP boundary tensors: {root / _SIDECAR}")
        identity = torch.eye(_BLOCK_SIZE, dtype=torch.float32)
        if not torch.allclose(rotation @ rotation.T, identity, atol=2e-6, rtol=0):
            raise ValueError("QuaRot MTP boundary rotation is not orthogonal")
    return rotation, gamma


def load_quarot_mtp_weights(draft, weights, original_load):
    """Adapt the shared gate and register the rotation and gain for QuaRot MTP checkpoints."""
    boundary = load_quarot_mtp_boundary(draft.vllm_config.model_config.model, draft.config.hidden_size)
    if boundary is None:
        return original_load(draft, weights)
    loaded = original_load(draft, adapt_mtp_shared_expert_gate(weights, hidden_size=draft.config.hidden_size))
    rotation, gamma = boundary
    device = draft.model.norm.weight.device
    draft.model.register_buffer("quarot_mtp_rotation", rotation.to(device), persistent=False)
    draft.model.register_buffer("quarot_mtp_main_gamma", gamma.to(device), persistent=False)
    return loaded


def _rotate(hidden: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    return (hidden.reshape(-1, _BLOCK_SIZE) @ matrix).reshape(hidden.shape)


def restore_quarot_target_hidden(
    hidden: torch.Tensor, rotation: torch.Tensor, main_gamma: torch.Tensor
) -> torch.Tensor:
    """Restore the target gamma folded into its head before initial drafting."""
    original_basis = _rotate(hidden.float(), rotation.T)
    return _rotate(original_basis * main_gamma, rotation).to(hidden.dtype)


def quarot_mtp_final_states(
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    rotation: torch.Tensor,
    main_gamma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute separate shared-head input and next-step draft feedback."""
    summed = hidden.float()
    if residual is not None:
        summed = summed + residual.float()
    original_basis = _rotate(summed, rotation.T)
    rms_inv = torch.rsqrt(original_basis.square().mean(dim=-1, keepdim=True) + eps)
    normalized = original_basis * rms_inv * (1.0 + norm_weight.float())

    logits_hidden = _rotate(normalized / main_gamma, rotation)
    feedback_hidden = _rotate(normalized, rotation)
    return logits_hidden.to(hidden.dtype), feedback_hidden.to(hidden.dtype)
