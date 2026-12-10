# SPDX-License-Identifier: Apache-2.0
"""ModelSlim OSCAR rotations for Qwen QSA main attention."""

import torch
from torch import nn
from torch.nn import functional as F

from .qsa_quantization import modelslim_layer_prefixes

_NAMES = ("q_rot", "k_rot", "v_rot", "o_rot")


def register_oscar_rotations(layer: nn.Module, recipe: dict, prefix: str, head_dim: int) -> None:
    """Register replicated head-space matrices under the exported parameter names."""
    for candidate in modelslim_layer_prefixes(prefix):
        markers = {name: recipe[f"{candidate}.{name}"] for name in _NAMES if f"{candidate}.{name}" in recipe}
        if not markers:
            continue
        if set(markers) != set(_NAMES) or any(marker != "FLOAT" for marker in markers.values()):
            raise ValueError(f"QSA OSCAR requires four FLOAT rotation matrices for {candidate}, found {markers}")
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
    finite_checks = [torch.isfinite(getattr(layer, name)).all() for name in _NAMES]
    same_qk = (layer.q_rot.view(torch.int32) == layer.k_rot.view(torch.int32)).all()
    *finite, shared_qk = torch.stack([*finite_checks, same_qk]).tolist()
    invalid = [name for name, valid in zip(_NAMES, finite) if not valid]
    if invalid:
        raise ValueError(f"Missing or non-finite QSA OSCAR matrices: {', '.join(invalid)}")
    layer._oscar_shared_qk = shared_qk


def _rotate(x: torch.Tensor, exported: torch.Tensor) -> torch.Tensor:
    # ModelSlim serializes linear weights: R.T for a forward rotation, R
    # for an inverse rotation. F.linear applies the corresponding transpose.
    return F.linear(x.float(), exported).to(x.dtype)


def rotate_oscar_qkv(
    layer: nn.Module, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if getattr(layer, "q_rot", None) is None:
        return query, key, value
    if (
        getattr(layer, "_oscar_shared_qk", False)
        and query.ndim == key.ndim == 3
        and query.dtype == key.dtype
        and query.is_contiguous()
        and key.is_contiguous()
    ):
        q_rows, k_rows = query.flatten(0, 1), key.flatten(0, 1)
        q, k = _rotate(torch.cat((q_rows, k_rows), dim=0), layer.q_rot).split((q_rows.shape[0], k_rows.shape[0]))
        return q.view_as(query), k.view_as(key), _rotate(value, layer.v_rot)
    return _rotate(query, layer.q_rot), _rotate(key, layer.k_rot), _rotate(value, layer.v_rot)


def restore_oscar_output_(layer: nn.Module, output: torch.Tensor) -> None:
    """Restore the head channels in the caller's buffer before its sigmoid gate."""
    if getattr(layer, "o_rot", None) is not None:
        output.copy_(_rotate(output, layer.o_rot))
