# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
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
"""Draft-tree topology helpers, validation, and per-token ancestor tables.

Convention:
  Within each request, tokens are ordered depth-first and ``parent`` stores
  request-relative parent indices. Position ``0`` is the root (last accepted
  token) with ``parent[0] == -1``; every subsequent position ``i > 0`` satisfies
  ``0 <= parent[i] < i``. A standard speculative chain satisfies
  ``parent[i] == i - 1``.
"""

import os

import torch

T_MAX = 16  # Ascend TND fused-attention per-request query limit
D_MAX = int(os.environ.get("TREE_D_MAX", "6"))  # Root plus draft levels (6 for MTP-5, 8/16 for DFlash)


def chain(n: int) -> list[int]:
    """Return the request-relative parent list for a plain chain of ``n`` tokens."""
    if n < 0:
        raise ValueError(f"chain length must be non-negative, got {n}")
    if n == 0:
        return []
    return [-1] + list(range(n - 1))


def top2_then_chains(depth: int = 5) -> list[int]:
    """Return a depth-0 binary fork with two linear chains of length ``depth``."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    branch_a = [0] + list(range(1, depth))
    start_b = 1 + depth
    branch_b = [0] + list(range(start_b, start_b + depth - 1))
    return [-1] + branch_a + branch_b


def _requests(query_start_loc: torch.Tensor) -> list[tuple[int, int]]:
    qsl = query_start_loc.tolist()
    if len(qsl) < 1:
        raise ValueError("query_start_loc must contain at least one element")
    return [(int(qsl[r]), int(qsl[r + 1])) for r in range(len(qsl) - 1)]


def validate_tree(
    parent: torch.Tensor,
    query_start_loc: torch.Tensor,
    t_max: int = T_MAX,
    max_depth: int = D_MAX,
) -> None:
    """Validate that every request encodes a valid DFS tree within hardware limits."""
    p = parent.tolist()
    total = len(p)
    for bos, eos in _requests(query_start_loc):
        if bos < 0 or eos < bos or eos > total:
            raise ValueError(f"invalid request slice [{bos}, {eos}) for parent length {total}")
        n = eos - bos
        if n == 0:
            continue
        if n > t_max:
            raise ValueError(f"tree of {n} tokens exceeds the {t_max}-token limit")
        if p[bos] != -1:
            raise ValueError("a request's first token must be the root (parent -1)")
        depth = [0] * n
        for i in range(1, n):
            pi = p[bos + i]
            if not 0 <= pi < i:
                raise ValueError(f"position {i} has parent {pi}; parents must come before children")
            depth[i] = depth[pi] + 1
            if depth[i] > max_depth - 1:
                raise ValueError(f"position {i} is at depth {depth[i]}, past the {max_depth} levels allowed")


def ancestor_table(
    parent: torch.Tensor,
    query_start_loc: torch.Tensor,
    max_depth: int = D_MAX,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token root-first ancestor paths and depths.

    Returns:
        ``(ancestors, depth)`` where ``ancestors`` has shape ``[T, max_depth]`` (``int32``,
        padded with ``-1``, with ``ancestors[t, depth[t]] == local_pos``) and
        ``depth`` has shape ``[T]`` (``int32``).
    """
    total = parent.numel()
    if total == 0:
        return torch.empty((0, max_depth), dtype=torch.int32), torch.empty((0,), dtype=torch.int32)
    ancestors_list = [[-1] * max_depth for _ in range(total)]
    depth_list = [0] * total
    p = parent.tolist()
    for bos, eos in _requests(query_start_loc):
        paths: list[list[int]] = []
        for i in range(eos - bos):
            path = [0] if i == 0 else paths[p[bos + i]] + [i]
            paths.append(path)
            depth_list[bos + i] = len(path) - 1
            ancestors_list[bos + i][: len(path)] = path
    return torch.tensor(ancestors_list, dtype=torch.int32), torch.tensor(depth_list, dtype=torch.int32)
