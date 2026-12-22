# SPDX-License-Identifier: Apache-2.0

"""Runtime for the QuaRot MTP boundary in Qwen3.5-family checkpoints."""

import hashlib
import json
from functools import wraps
from pathlib import Path

import torch
from safetensors.torch import load

from vllm_ascend.quantization.quarot import rotate_blocks

# Existing checkpoint manifests serialize this exact identifier. Keep it stable across code renames.
QUAROT_MTP_SCHEME = "R6 MTP final norm original-basis evaluation + main-head gamma compensation"
_MANIFEST = "mtp-boundary-manifest.json"
_SIDECAR = "optional/mtp-boundary.safetensors"
_GAMMA_TENSOR = "main_norm_gamma"
_BLOCK_SIZE = 32


def load_quarot_mtp_boundary(
    model_path: str, hidden_size: int, quant_description: dict | None = None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Read the ModelSlim MTP sidecar only when the checkpoint includes its integrity manifest."""
    root = Path(model_path)
    manifest_path = root / _MANIFEST
    if not manifest_path.is_file():
        return None

    # ModelSlim declares the sidecar, but not the manifest path, in optional.mtp_boundary.
    # Preserve the original file and tensor names for manifest-only checkpoints.
    optional = (quant_description or {}).get("optional") or {}
    sidecar, gamma_name = _SIDECAR, _GAMMA_TENSOR
    if "mtp_boundary" in optional:
        metadata = optional["mtp_boundary"]
        if not isinstance(metadata, dict) or metadata.get("scheme") != "qwen3_5_mtp_quarot_v1":
            raise ValueError("Unsupported optional.mtp_boundary scheme")
        sidecar = metadata.get("file", "")
        gamma_name = metadata.get("gamma_tensor", "")
        if not isinstance(sidecar, str) or not sidecar or Path(sidecar).anchor or ".." in Path(sidecar).parts:
            raise ValueError("Invalid optional.mtp_boundary.file")
        if not isinstance(gamma_name, str) or not gamma_name:
            raise ValueError("Invalid optional.mtp_boundary.gamma_tensor")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("scheme") != QUAROT_MTP_SCHEME
        or manifest.get("runtime_overlay_required") is not True
        or manifest.get("sidecar") != sidecar
    ):
        raise ValueError(f"Unsupported MTP boundary manifest: {manifest_path}")

    sidecar_path = root / sidecar
    data = sidecar_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest.get("sha256"):
        raise ValueError(f"MTP boundary sidecar hash mismatch: {sidecar_path}")
    with torch.device("cpu"):
        tensors = load(data)
        # The sidecar stores the compact block, whereas rotation_file names the full matrix.
        if "rotation_block" not in tensors or gamma_name not in tensors:
            raise ValueError(f"Missing rotation_block or {gamma_name} in {sidecar_path}")
        rotation = tensors["rotation_block"]
        gamma = tensors[gamma_name]
        if (
            hidden_size % _BLOCK_SIZE
            or rotation.shape != (_BLOCK_SIZE, _BLOCK_SIZE)
            or gamma.shape != (hidden_size,)
            or rotation.dtype != torch.float32
            or gamma.dtype != torch.float32
            or not torch.isfinite(rotation).all().item()
            or not (torch.isfinite(gamma) & (gamma > 0)).all().item()
        ):
            raise ValueError(f"Invalid QuaRot MTP boundary tensors: {sidecar_path}")
        identity = torch.eye(_BLOCK_SIZE, dtype=torch.float32)
        if not torch.allclose(rotation @ rotation.T, identity, atol=2e-6, rtol=0):
            raise ValueError("QuaRot MTP boundary rotation is not orthogonal")
    return rotation, gamma


def wrap_quarot_mtp_load_weights(original_load):
    """Add optional QuaRot buffers while preserving the model's native weight loader."""

    @wraps(original_load)
    def load_weights(self, weights):
        quant_config = getattr(self.vllm_config, "quant_config", None)
        boundary = load_quarot_mtp_boundary(
            self.vllm_config.model_config.model,
            self.config.hidden_size,
            getattr(quant_config, "quant_description", None),
        )
        # The native shared-expert gate may need the INT8 weight, scale and offset together.
        loaded = original_load(self, weights)
        if boundary is not None:
            rotation, gamma = boundary
            device = self.model.norm.weight.device
            self.model.register_buffer("quarot_mtp_rotation", rotation.to(device), persistent=False)
            self.model.register_buffer("quarot_mtp_main_gamma", gamma.to(device), persistent=False)
        return loaded

    return load_weights


def prepare_quarot_target_hidden_states(draft, hidden_states: torch.Tensor) -> torch.Tensor:
    """Restore the target gamma folded into its head before initial drafting."""
    rotation = getattr(draft.model, "quarot_mtp_rotation", None)
    if rotation is None:
        return hidden_states
    original_basis = rotate_blocks(hidden_states.float(), rotation.T)
    return rotate_blocks(original_basis * draft.model.quarot_mtp_main_gamma, rotation).to(hidden_states.dtype)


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
    original_basis = rotate_blocks(summed, rotation.T)
    rms_inv = torch.rsqrt(original_basis.square().mean(dim=-1, keepdim=True) + eps)
    normalized = original_basis * rms_inv * (1.0 + norm_weight.float())

    logits_hidden = rotate_blocks(normalized / main_gamma, rotation)
    feedback_hidden = rotate_blocks(normalized, rotation)
    return logits_hidden.to(hidden.dtype), feedback_hidden.to(hidden.dtype)
