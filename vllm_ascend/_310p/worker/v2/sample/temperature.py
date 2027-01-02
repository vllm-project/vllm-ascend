# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Triton-free temperature (mainline ``gumbel.apply_temperature`` is Triton)."""

from __future__ import annotations

import torch


def apply_temperature(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
) -> None:
    """In-place temperature scaling (Triton-free; skips temp in {0, 1})."""
    temps = temperature[expanded_idx_mapping].to(dtype=torch.float32)
    # Greedy rows use the identity divisor. Select it per row before
    # broadcasting to avoid a second full-vocabulary result for torch.where.
    # A scalar index can alias the persistent temperature table. A vector
    # of request IDs always gathers a separate tensor that we can reuse.
    if isinstance(expanded_idx_mapping, torch.Tensor) and expanded_idx_mapping.ndim == 1:
        temps.masked_fill_(temps == 0.0, 1.0)
    else:
        temps = temps.masked_fill(temps == 0.0, 1.0)
    divisors = temps.unsqueeze(-1)
    if logits.dtype == torch.float32:
        logits.div_(divisors)
        return
    # Preserve disabled rows exactly for other input dtypes.
    scaled = logits.float().div_(divisors)
    logits.copy_(torch.where(divisors == 1.0, logits, scaled.to(logits.dtype)))
