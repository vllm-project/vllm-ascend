# SPDX-License-Identifier: Apache-2.0

"""Adapt the quantized layer-zero Qwen3.5 MTP gate for its BF16 linear."""

import math
from collections.abc import Iterable, Iterator

import torch

_GATE = "mtp.layers.0.mlp.shared_expert_gate"
_WEIGHT = f"{_GATE}.weight"
_SCALE = f"{_GATE}.weight_scale"
_OFFSET = f"{_GATE}.weight_offset"
_GATE_KEYS = frozenset((_WEIGHT, _SCALE, _OFFSET))


def _dequantize_gate(
    weight: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor,
    *,
    hidden_size: int,
) -> torch.Tensor:
    if weight.dtype != torch.int8 or weight.shape != (1, hidden_size):
        raise ValueError(f"{_WEIGHT} must be int8 with shape (1, {hidden_size})")
    for name, tensor in ((_SCALE, scale), (_OFFSET, offset)):
        if tensor.dtype != torch.float32 or tensor.shape != (1, 1) or tensor.device != weight.device:
            raise ValueError(f"{name} must be float32 with shape (1, 1) on the weight device")
    scale_value = scale.item()
    if not math.isfinite(scale_value) or scale_value <= 0:
        raise ValueError(f"{_SCALE} must be finite and positive")
    if offset.item() != 0:
        raise ValueError(f"{_OFFSET} must be zero for symmetric weight dequantization")

    gate_weight = (weight.to(torch.float32) * scale).to(torch.bfloat16)
    if not torch.isfinite(gate_weight).all().item():
        raise ValueError(f"{_WEIGHT} is nonfinite after BF16 conversion")
    return gate_weight


def adapt_mtp_shared_expert_gate(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    hidden_size: int,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Pass other records through and yield one BF16 tensor for the int8 gate."""
    pending: dict[str, torch.Tensor] = {}
    seen: set[str] = set()
    for name, tensor in weights:
        if name not in _GATE_KEYS:
            yield name, tensor
            continue
        if name in seen:
            raise ValueError(f"Duplicate checkpoint tensor {name}")
        seen.add(name)
        pending[name] = tensor
        if pending.keys() == _GATE_KEYS:
            gate_weight = _dequantize_gate(
                pending[_WEIGHT],
                pending[_SCALE],
                pending[_OFFSET],
                hidden_size=hidden_size,
            )
            pending.clear()
            yield _WEIGHT, gate_weight

    if pending.keys() == {_WEIGHT} and pending[_WEIGHT].is_floating_point():
        yield _WEIGHT, pending[_WEIGHT]
    elif pending:
        missing = ", ".join(sorted(_GATE_KEYS.difference(pending)))
        raise ValueError(f"Incomplete checkpoint tensors for {_GATE}: missing {missing}")
