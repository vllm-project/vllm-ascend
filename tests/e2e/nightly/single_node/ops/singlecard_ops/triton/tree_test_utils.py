# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Reference expansion and buffer helpers for the MegaTree operator tests."""

import numpy as np
import torch

# The kernel clamps NaN and out-of-range edge scores to this floor.
_LOW = -3.4028234663852886e38


def empty_layout(requests: int, budget: int, device: str = "npu"):
    """Allocate the proposal buffers the draft head fills in place.

    Column zero of ``parents`` is the root marker and stays -1; draft node
    ``i`` writes its parent into column ``i``.
    """
    tokens = torch.zeros((requests, budget), dtype=torch.int32, device=device)
    parents = torch.full((requests, budget + 1), -1, dtype=torch.int32, device=device)
    return tokens, parents


def reference_tree(ids, values, slots, budget: int, width: int):
    """Mirror the best-first kernel over the ranked transition rows.

    One pending edge per node: pick the highest score (the smallest node id
    wins ties), append that edge's token, open the new node's child row and
    advance the parent inside its ranked row. ``ids`` is [D, C]; ``values``
    and ``slots`` are [D, C, W] with rows sorted in descending order. Returns
    (tokens, parents) for draft nodes 1..budget.
    """
    depth, candidates = len(ids), len(ids[0])
    flat_values = [value for depth_rows in values for row in depth_rows for value in row]
    flat_slots = [slot for depth_rows in slots for row in depth_rows for slot in row]

    def add_edge(prefix, edge):
        # FP32 arithmetic matches the kernel's accumulator exactly.
        score = np.float32(prefix) + np.float32(edge)
        return _LOW if np.isnan(score) else float(np.float32(max(score, _LOW)))

    pending = {0: add_edge(0.0, flat_values[0])}
    cursors = {0: 0}
    prefixes = {0: 0.0}
    tokens, parents = [], []
    for node in range(1, budget + 1):
        best = max(pending.values())
        parent = min(key for key, score in pending.items() if score == best)
        cursor = cursors[parent]
        depth_i = cursor // (candidates * width)
        slot = flat_slots[cursor]
        tokens.append(ids[depth_i][slot])
        parents.append(parent)
        child_row = (depth_i + 1) * candidates + slot
        pending[node] = (
            add_edge(best, flat_values[child_row * width]) if depth_i + 1 < depth else float("-inf")
        )
        cursors[node] = child_row * width
        prefixes[node] = best
        if cursor % width < width - 1:
            pending[parent] = add_edge(prefixes[parent], flat_values[cursor + 1])
        else:
            pending[parent] = float("-inf")
        cursors[parent] = cursor + 1
    return tokens, parents


def assert_tree_row(tokens, parents, row: int, expected) -> None:
    """Compare one request's filled proposal against the reference."""
    expected_tokens, expected_parents = expected
    assert tokens[row].cpu().tolist() == expected_tokens
    assert parents[row, 1:].cpu().tolist() == expected_parents
