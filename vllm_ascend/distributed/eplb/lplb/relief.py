#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Placement-time plan construction for the NPU multi-replica Relief solver
(arXiv 2611.11402).

The Relief solver replaces the LP interior-point formulation with pure
integer move-half steps: for a sender/receiver replica pair with rank loads
``L[a]``, ``L[b]``,

    gap    = L[ra] - L[rb]
    sender = the heavier side
    amount = min(|gap| >> 1, mass[sender]), moved only when amount > 1
    L[rs] -= amount;  L[rr] += amount
    mass[sender] -= amount;  mass[receiver] += amount

Each replica entry starts from the uniform share of its expert's tokens, so
the simplex invariant ``sum(mass) == tok`` holds by construction.  ``moves``
is the fixed pairwise list the kernel iterates serially (expert order),
which makes the arithmetic schedule-free; the per-replica weight written
back is ``mass / tok``.

This module builds the plan tensors consumed by
``torch.ops._C_ascend.lplb_relief_finish_multi`` (the fused solve + map op
of the relief arm); the arithmetic itself lives in the kernel
(``csrc/kernels/lplb_relief_kernel.cpp``).
"""

import torch


def build_relief_plan_multi(
    rank_lists, phy_lists, ep_size: int, max_dup: int = 4
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build the multi-replica Relief plan straight from a placement.

    Args:
        rank_lists / phy_lists: per logical expert, the ranks and physical
            expert ids hosting its replicas (at least one entry each).
        ep_size: EP world size (rank bounds check).
        max_dup: instance cap, at most 4 (the kernel's hard limit; the
            planner degrades larger groups to static binding before calling
            this, so a group larger than max_dup raises).

    Returns:
        (plan, table, n_weights) where
          plan  int32 flat = replica_start[E+1] | replica_rank[T]
                           | replica_slot[T] | move_a[M] | move_b[M]
                           (T = entries; K=1 entries carry slot = -1)
          table int32 [8, E] = rows phy_0..phy_3 | wslot_0..wslot_2 | K
                               (-1 padding)
          n_weights = number of allocated weight slots
                      (== sum of K over the K >= 2 groups)
    """
    experts = len(rank_lists)
    if len(phy_lists) != experts or experts == 0 or ep_size <= 0 or not 1 <= max_dup <= 4:
        raise ValueError("expected matching rank/phy lists over a non-empty EP group")
    start = [0]
    ranks = []
    slots = []
    pairs = []
    table = [[-1] * experts for _ in range(8)]
    n_weights = 0
    for e in range(experts):
        group = sorted(zip((int(v) for v in phy_lists[e]), (int(v) for v in rank_lists[e])))
        k = len(group)
        if not 1 <= k <= max_dup:
            raise ValueError("replica count per expert must be in [1, max_dup]")
        if len({phy for phy, _ in group}) != k or len({rank for _, rank in group}) != k:
            raise ValueError("replica ids and ranks must be unique within an expert")
        base = start[-1]
        for j, (phy, rank) in enumerate(group):
            if not 0 <= rank < ep_size:
                raise ValueError("replica rank outside the EP group")
            ranks.append(rank)
            table[j][e] = phy
            if k >= 2:
                slots.append(n_weights)
                table[4 + j][e] = n_weights if j < k - 1 else -1
                n_weights += 1
            else:
                slots.append(-1)
        table[7][e] = k
        start.append(base + k)
        for a in range(base, base + k - 1):
            for b in range(a + 1, base + k):
                pairs.append((a, b))
    words = start + ranks + slots + [a for a, _ in pairs] + [b for _, b in pairs]
    return torch.tensor(words, dtype=torch.int32), torch.tensor(table, dtype=torch.int32), n_weights
