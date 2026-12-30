# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Projection-reference binding helpers for attention implementations."""

from collections.abc import Mapping

from torch import nn

MLA_PROJECTION_NAMES = (
    "fused_qkv_a_proj",
    "q_b_proj",
    "q_proj",
    "kv_a_proj_with_mqa",
    "o_proj",
    "g_proj",
)


def rebind_mla_projections(impl: object, wrappers: Mapping[int, nn.Module]) -> None:
    """Refresh direct MLA/SFA references once after vLLM installs LoRA wrappers."""
    # The backend stores either q_proj or q_b_proj as q_proj. Match by identity
    # so aliases and gates attached later in model construction work as well.
    for name in MLA_PROJECTION_NAMES:
        projection = getattr(impl, name, None)
        if projection is not None and (wrapper := wrappers.get(id(projection))) is not None:
            setattr(impl, name, wrapper)
