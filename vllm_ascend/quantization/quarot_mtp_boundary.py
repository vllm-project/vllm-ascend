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


def _gain_blocks(rotation: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    """Compute R.T @ diag(gain) @ R per block without materializing diagonal matrices."""
    scaled = rotation.T * gain.reshape(-1, 1, _BLOCK_SIZE)
    return rotate_blocks(scaled, rotation)


@torch.inference_mode()
def _refresh_mtp_transforms(model, rotation: torch.Tensor, gamma: torch.Tensor) -> None:
    # The sidecar is on CPU. Read the newly loaded norm once and build all transforms in FP32.
    weight = model.norm.weight
    scale = 1.0 + weight.to(device="cpu", dtype=torch.float32)
    target = _gain_blocks(rotation, gamma)
    output = torch.cat((_gain_blocks(rotation, scale / gamma), _gain_blocks(rotation, scale)), dim=-1)
    for name, matrix in (("quarot_mtp_target", target), ("quarot_mtp_output", output)):
        cached = getattr(model, name, None)
        if cached is None:
            model.register_buffer(name, matrix.to(weight.device), persistent=False)
        else:
            # Captured graphs refer to the original buffer addresses across weight reloads.
            cached.copy_(matrix)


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
            _refresh_mtp_transforms(self.model, *boundary)
        elif getattr(self.model, "quarot_mtp_target", None) is not None:
            # A reload without a boundary must not reuse the previous checkpoint's transforms.
            del self.model.quarot_mtp_target
            del self.model.quarot_mtp_output
        return loaded

    return load_weights


def _apply_blocks(rows: torch.Tensor, matrices: torch.Tensor) -> torch.Tensor:
    """Group the token rows by channel block for a single batched matrix multiply."""
    blocks = rows.reshape(-1, matrices.shape[0], _BLOCK_SIZE).transpose(0, 1)
    return torch.bmm(blocks, matrices).transpose(0, 1)


def prepare_quarot_target_hidden_states(draft, hidden_states: torch.Tensor) -> torch.Tensor:
    """Restore the target gamma folded into its head before initial drafting."""
    target = getattr(draft.model, "quarot_mtp_target", None)
    if target is None:
        return hidden_states
    return _apply_blocks(hidden_states.float(), target).to(hidden_states.dtype).reshape_as(hidden_states)


def quarot_mtp_packed_final_states(
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    eps: float,
    output: torch.Tensor,
) -> torch.Tensor:
    """Return full logits rows followed by feedback channels, ready for the optional SP gather."""
    summed = hidden.float()
    if residual is not None:
        summed = summed + residual.float()
    # Orthogonal rotation preserves each row's RMS. Both channel gains are folded into output.
    normalized = summed * torch.rsqrt(summed.square().mean(dim=-1, keepdim=True) + eps)
    packed = _apply_blocks(normalized, output).to(hidden.dtype)
    # [tokens, blocks, 2, 32] -> [tokens, 2, blocks, 32] before flattening.
    grouped = packed.unflatten(-1, (2, _BLOCK_SIZE)).transpose(1, 2)
    return grouped.reshape(*hidden.shape[:-1], 2 * hidden.shape[-1])
