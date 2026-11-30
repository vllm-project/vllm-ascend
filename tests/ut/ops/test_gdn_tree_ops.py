# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU-only validation and error-path unit tests for GDN tree Triton wrappers."""

import pytest
import torch

from vllm_ascend.ops.triton.gdn.gdn_tree_commit import gdn_tree_commit
from vllm_ascend.ops.triton.gdn.gdn_tree_verify import gdn_tree_verify
from vllm_ascend.ops.triton.mamba.gdn_tree_conv1d import (
    gdn_tree_conv1d,
    tree_compact_conv_state,
)
from vllm_ascend.worker.v2.spec_decode.tree import T_MAX, chain


def _minimal_gdn_inputs(tokens: int = 4, hk: int = 2, hv: int = 4, dk: int = 8, dv: int = 8, spec: int = 6):
    return dict(
        A_log=torch.zeros(hv),
        a=torch.zeros(tokens, hv),
        b=torch.zeros(tokens, hv),
        dt_bias=torch.zeros(hv),
        q=torch.zeros(1, tokens, hk, dk),
        k=torch.zeros(1, tokens, hk, dk),
        v=torch.zeros(1, tokens, hv, dv),
        checkpoint_state=torch.zeros(3, hv, dv, dk),
        replay_cache=torch.zeros(3, hv, spec, dv + dk + 1),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        state_indices=torch.tensor([1], dtype=torch.int32),
        parent=torch.tensor(chain(tokens), dtype=torch.int32),
        spec_query_len=spec,
    )


def test_gdn_tree_verify_zero_batch_and_validation_errors():
    # Zero-batch returns empty output without launching Triton.
    empty = _minimal_gdn_inputs(tokens=0)
    empty["query_start_loc"] = torch.zeros(1, dtype=torch.int32)
    empty["state_indices"] = torch.empty(0, dtype=torch.int32)
    empty["parent"] = torch.empty(0, dtype=torch.int32)
    out = gdn_tree_verify(**empty)
    assert out.shape == (1, 0, 4, 8)

    # Bad Q/K rank
    bad = _minimal_gdn_inputs()
    bad["q"] = torch.zeros(4, 2, 8)
    with pytest.raises(ValueError, match="Q/K"):
        gdn_tree_verify(**bad)

    # Non-integral GQA
    bad = _minimal_gdn_inputs(hk=3, hv=4)
    with pytest.raises(ValueError, match="integral GQA"):
        gdn_tree_verify(**bad)

    # Exceeds T_MAX
    bad = _minimal_gdn_inputs(spec=T_MAX + 1)
    bad["replay_cache"] = torch.zeros(3, 4, T_MAX + 1, 17)
    with pytest.raises(ValueError, match="at most"):
        gdn_tree_verify(**bad)

    # Mismatched replay_indices shape with batch-indexed replay cache
    bad = _minimal_gdn_inputs()
    bad["replay_cache"] = torch.zeros(2, 4, 6, 17)
    bad["replay_indices"] = torch.tensor([1, 2], dtype=torch.int32)
    with pytest.raises(ValueError, match="replay_indices"):
        gdn_tree_verify(**bad)

    # Invalid DFS parent rejected before launch
    bad = _minimal_gdn_inputs()
    bad["parent"] = torch.tensor([0, 0, 1, 2], dtype=torch.int32)
    with pytest.raises(ValueError, match="root"):
        gdn_tree_verify(**bad)


def test_gdn_tree_commit_zero_batch_and_validation_errors():
    state = torch.zeros(2, 4, 8, 8)
    replay = torch.zeros(2, 4, 6, 17)
    table = torch.zeros(2, 2, 0, dtype=torch.int64)
    empty_i32 = torch.empty(0, dtype=torch.int32)
    empty_acc = torch.empty(0, 6, dtype=torch.int32)

    # Zero-batch / zero-layer exits cleanly without launching Triton.
    gdn_tree_commit(
        state,
        replay,
        table,
        empty_i32,
        empty_acc,
        empty_i32,
        empty_i32,
        empty_i32,
        empty_i32,
        spec_query_len=6,
        align_mode=False,
    )

    with pytest.raises(ValueError, match="table must have shape"):
        gdn_tree_commit(
            state,
            replay,
            torch.zeros(2, 1, dtype=torch.int64),
            empty_i32,
            empty_acc,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            spec_query_len=6,
            align_mode=False,
        )

    with pytest.raises(ValueError, match="spec_query_len"):
        gdn_tree_commit(
            state,
            replay,
            torch.zeros(2, 2, 1, dtype=torch.int64),
            empty_i32,
            empty_acc,
            empty_i32,
            empty_i32,
            empty_i32,
            empty_i32,
            spec_query_len=0,
            align_mode=False,
        )

    with pytest.raises(ValueError, match="accepted_pos"):
        gdn_tree_commit(
            state,
            replay,
            torch.zeros(2, 2, 1, dtype=torch.int64),
            torch.tensor([1], dtype=torch.int32),
            torch.zeros(2, 6, dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            spec_query_len=6,
            align_mode=False,
        )


def test_gdn_tree_conv1d_and_compact_validation_and_empty_batch():
    w = torch.zeros(4, 16)
    cs = torch.zeros(2, 8, 16)
    out = gdn_tree_conv1d(
        torch.empty(0, 16),
        cs,
        w,
        conv_state_indices=torch.empty(0, dtype=torch.int32),
        query_start_loc=torch.zeros(1, dtype=torch.int32),
        parent=torch.empty(0, dtype=torch.int32),
        max_query_len=6,
    )
    assert out.shape == (0, 16)

    with pytest.raises(ValueError, match="activation"):
        gdn_tree_conv1d(
            torch.zeros(2, 16),
            cs,
            w,
            conv_state_indices=torch.tensor([1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            parent=torch.tensor([-1, 0], dtype=torch.int32),
            max_query_len=6,
            activation="relu",
        )

    with pytest.raises(ValueError, match="Unsupported conv width"):
        gdn_tree_conv1d(
            torch.zeros(2, 16),
            torch.zeros(2, 2, 16),
            w,
            conv_state_indices=torch.tensor([1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            parent=torch.tensor([-1, 0], dtype=torch.int32),
            max_query_len=6,
        )

    with pytest.raises(ValueError, match="conv_history_len"):
        tree_compact_conv_state(
            cs,
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, 6, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            torch.empty(0, dtype=torch.int32),
            conv_history_len=6,
        )
