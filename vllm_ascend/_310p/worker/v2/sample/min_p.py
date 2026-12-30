# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Triton-free min_p (MRV1 MinPLogitsProcessor probability-space semantics)."""

from __future__ import annotations

import torch


def apply_min_p(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    min_p: torch.Tensor,
) -> None:
    min_p_rows = min_p[expanded_idx_mapping].to(dtype=torch.float32)
    probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
    thresholds = probs.amax(dim=-1, keepdim=True).mul_(min_p_rows.unsqueeze(-1))
    # Disabled rows have a zero threshold, so no probability falls below it.
    logits.masked_fill_(probs < thresholds, float("-inf"))
