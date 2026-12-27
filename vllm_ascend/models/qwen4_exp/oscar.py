# SPDX-License-Identifier: Apache-2.0
"""ModelSlim OSCAR rotations for Qwen QSA main attention."""

import torch
from torch import nn
from torch.nn import functional as F

from .qsa_quantization import modelslim_layer_prefixes

_NAMES = ("q_rot", "k_rot", "v_rot", "o_rot")


def register_oscar_rotations(
    layer: nn.Module, recipe: dict, prefix: str, head_dim: int, *, paged_310p: bool = False
) -> None:
    """Register replicated head-space matrices under the exported parameter names."""
    for candidate in modelslim_layer_prefixes(prefix):
        markers = {name: recipe[f"{candidate}.{name}"] for name in _NAMES if f"{candidate}.{name}" in recipe}
        if not markers:
            continue
        if len(markers) != len(_NAMES) or any(marker != "FLOAT" for marker in markers.values()):
            raise ValueError(f"QSA OSCAR requires four FLOAT rotation matrices for {candidate}, found {markers}")
        if paged_310p:
            raise ValueError(f"310P paged QSA does not support OSCAR rotations for {candidate}")
        for name in _NAMES:
            # A skipped weight must remain observable at finalization under any
            # loader, including those that populate parameters by direct copy.
            matrix = nn.Parameter(torch.full((head_dim, head_dim), torch.nan, dtype=torch.float32), requires_grad=False)
            layer.register_parameter(name, matrix)
        return


def validate_oscar_rotations(layer: nn.Module) -> None:
    """Detect missing or non-finite checkpoint matrices before the first forward."""
    if getattr(layer, "q_rot", None) is None:
        return
    finite = torch.stack([torch.isfinite(getattr(layer, name)).all() for name in _NAMES]).tolist()
    invalid = [name for name, valid in zip(_NAMES, finite) if not valid]
    if invalid:
        raise ValueError(f"Missing or non-finite QSA OSCAR matrices: {', '.join(invalid)}")


def _rotate(x: torch.Tensor, exported: torch.Tensor) -> torch.Tensor:
    # ModelSlim serializes linear weights: R.T for a forward rotation, R
    # for an inverse rotation. F.linear applies the corresponding transpose.
    return F.linear(x.float(), exported).to(x.dtype)


def rotate_oscar_qkv(
    layer: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if getattr(layer, "q_rot", None) is None:
        return query, key, value
    return _rotate(query, layer.q_rot), _rotate(key, layer.k_rot), _rotate(value, layer.v_rot)


def restore_oscar_output_(layer: nn.Module, output: torch.Tensor) -> None:
    """Restore the head channels in the caller's buffer before its sigmoid gate."""
    if getattr(layer, "o_rot", None) is not None:
        # Cast as part of the write to the caller's buffer.
        output.copy_(F.linear(output.float(), layer.o_rot))
