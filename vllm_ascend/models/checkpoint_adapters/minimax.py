# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""MiniMax checkpoint prefixes, in runtime-before-checkpoint lookup order."""


def minimax_quant_prefix_candidates(prefix: str, *, is_moe: bool) -> tuple[str, ...]:
    # Legacy MiniMax exposes an individual expert prefix for a fused MoE layer.
    parent, _, leaf = prefix.rpartition(".")
    if is_moe and leaf.isdigit() and parent.rpartition(".")[-1] == "experts":
        prefix = parent

    parts = prefix.split(".")
    if "mlp" not in parts:
        return (prefix,)
    checkpoint_prefix = ".".join("block_sparse_moe" if part == "mlp" else part for part in parts)
    return prefix, checkpoint_prefix
