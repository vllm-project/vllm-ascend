# SPDX-License-Identifier: Apache-2.0
"""GLM Loop ModelSlim export conventions shared by DFlash2 and DSpark."""

from pathlib import Path

import torch
from safetensors import safe_open


def is_glm54_quarot(config):
    text = getattr(config.model_config, "hf_text_config", None)
    desc = getattr(getattr(config, "quant_config", None), "quant_description", None) or {}
    return (
        getattr(text, "model_type", None) == "glm_loop_text"
        and desc.get("model_quant_type") == "W8A8_DYNAMIC"
        and desc.get("is_rot_used") is True
    )


def rotation_path(config):
    root = Path(config.model_config.model).resolve()
    desc = config.quant_config.quant_description
    try:
        relative = desc["optional"]["quarot"]["rotation_map"]["global_rotation"]
    except (KeyError, TypeError) as exc:
        raise ValueError("GLM-5.4 QuaRot requires the ModelSlim global_rotation map") from exc
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Missing GLM-5.4 optional/quarot.safetensors. rot.weight cannot replace global_rotation.")
    return path


def _matrix(path, key, width):
    with safe_open(path, framework="pt", device="cpu") as f:
        if key not in set(f.keys()) or f.get_slice(key).get_shape() != [width, width]:
            raise ValueError(f"Expected {key} of shape [{width}, {width}] in {path}")
        matrix = f.get_tensor(key)
        if not matrix.is_floating_point() or not torch.isfinite(matrix).all():
            raise ValueError(f"Invalid GLM-5.4 {key}")
        return matrix.float()


def load_glm54_rotations(config, *, shared_head):
    """Return the inverse transpose for context/embedding and the input transform for a borrowed LM head."""
    width = config.model_config.hf_text_config.hidden_size
    rotation = _matrix(rotation_path(config), "global_rotation", width)
    # Probe the orthogonal transform without allocating an extra full Gram matrix.
    gen = torch.Generator(device="cpu").manual_seed(0)
    probe = torch.randn(8, width, generator=gen, device="cpu")
    # ModelSlim's exported Hadamard entries may have been rounded to BF16.
    # R R.T = s² I, so the inverse transpose is R / s², not R.
    scale_sq = rotation[0].square().sum()
    if not 0.99 <= scale_sq <= 1.01 or not torch.allclose(
        probe @ rotation @ rotation.T, probe * scale_sq, atol=2e-4, rtol=2e-4
    ):
        raise ValueError("Invalid GLM-5.4 global_rotation orthogonality")
    if not shared_head:
        return rotation / scale_sq, None

    # ModelSlim glm_5_4/model_adapter.py exports M = R.T diag(gamma) R.
    # Its lm_head is W diag(gamma) R. R M = s² diag(gamma) R.
    # Only the shared output head needs the additional inverse scale.
    path = Path(config.model_config.model) / "rot.safetensors"
    if not path.is_file():
        raise ValueError("GLM-5.4 shared draft LM head requires rot.safetensors with rot.weight")
    norm = _matrix(path, "rot.weight", width)
    scales = rotation.new_empty(width)
    for start in range(0, width, 512):
        rows = rotation[start : start + 512]
        product = rows @ norm
        scale = (product * rows).sum(dim=1) / rows.square().sum(dim=1)
        if not torch.isfinite(scale).all() or (scale.abs() < 1e-6).any():
            raise ValueError("Cannot unfold a singular GLM-5.4 LM head scale")
        if (product - scale[:, None] * rows).norm() > 0.01 * product.norm():
            raise ValueError("GLM-5.4 rot.weight and global_rotation disagree")
        scales[start : start + len(rows)] = scale
    return rotation / scale_sq, rotation / scales[:, None]


@torch.no_grad()
def align_glm54_projection_(weight, inverse_t):
    """Align one auxiliary input at a time without a full FP32 copy of the FC."""
    width = inverse_t.shape[0]
    if weight.ndim != 2 or weight.shape[1] % width or not weight.is_floating_point():
        raise ValueError("Expected unquantized GLM-5.4 draft projection with complete residual streams")
    for block in weight.split(width, dim=1):
        aligned = block.to(device="cpu", dtype=torch.float32) @ inverse_t
        block.copy_(aligned.to(dtype=weight.dtype))
