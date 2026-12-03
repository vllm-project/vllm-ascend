# SPDX-License-Identifier: Apache-2.0
"""Explicit target-to-draft auxiliary-state basis recovery for rotated targets."""

from pathlib import Path

import torch

MAX_BASIS_ORTHOGONALITY_ERROR = 0.03


def load_draft_basis_inverse(path, hidden_size, *, device, dtype):
    """Load Q where target embeddings = original embeddings @ Q.

    The caller supplies this matrix explicitly; prefer the exporter's original
    rotation. Never infer a transform or
    mutate target/draft weights during model loading. A CPU orthogonality check
    precedes the one-time device allocation; the nonpersistent buffer is held
    by the draft module for all context projections.
    """
    from safetensors.torch import load_file

    if not isinstance(path, str) or not Path(path).is_absolute() or not Path(path).is_file():
        raise ValueError("dspark_draft_basis requires an existing absolute safetensors path")
    fields = load_file(path, device="cpu")
    if set(fields) != {"basis"}:
        raise ValueError("DSpark basis file must contain only the original-to-target 'basis' matrix")
    basis = fields["basis"]
    if basis.shape != (hidden_size, hidden_size) or not basis.is_floating_point():
        raise ValueError("DSpark basis must be a floating hidden_size by hidden_size matrix")
    basis = basis.float()
    if not bool(torch.isfinite(basis).all()):
        raise ValueError("DSpark basis must be finite")
    error = (basis.T @ basis - torch.eye(hidden_size, device="cpu", dtype=torch.float32)).abs().max()
    if float(error) > MAX_BASIS_ORTHOGONALITY_ERROR:
        raise ValueError("DSpark basis must be orthogonal within the documented tolerance")
    return basis.T.contiguous().to(device=device, dtype=dtype)


def recover_draft_auxiliary_states(aux, inverse):
    """Recover each concatenated target-layer vector independently."""
    if inverse is None or not aux.numel():
        return aux
    width = inverse.shape[0]
    if aux.ndim != 2 or aux.shape[1] % width:
        raise ValueError("DSpark auxiliary width must contain complete hidden-size vectors")
    return (aux.reshape(-1, width) @ inverse).reshape(aux.shape)
