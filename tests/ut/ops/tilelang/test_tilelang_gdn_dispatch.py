# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch and geometry contracts for the A5 TileLang GDN operators."""

import pytest
import torch

from vllm_ascend.ops.tilelang.gdn_recoverssm import (
    commit,
    compact,
    validate_geometry,
    verify,
)


def test_geometry_validation():
    validate_geometry(1, 16, 128, 128, 32, "float32")
    with pytest.raises(ValueError, match="GQA"):
        validate_geometry(1, 17, 128, 128, 32, "float32")
    for window, dtype in ((0, "float32"), (33, "float32"), (4, "float16")):
        with pytest.raises(ValueError):
            validate_geometry(2, 8, 128, 128, window, dtype)


def _commit_descriptors(dtype, window):
    return commit.prepare_commit(
        plan=torch.empty(6, 2, dtype=torch.int32),
        state_table=torch.empty(12, dtype=torch.int64),
        conv_table=torch.empty(4, 3, dtype=torch.int64),
        checkpoint=torch.empty(4, 2, 128, 128, dtype=dtype),
        replay=torch.empty(4, 2, window, 257),
        conv=torch.empty(4, 512, 3 + window - 1, dtype=torch.bfloat16),
        window=window,
        history=3,
    )


@pytest.mark.parametrize(
    "dtype,window,conv,expected",
    [
        (torch.bfloat16, 4, True, ["plan", "compact", "state"]),
        (torch.bfloat16, 4, False, ["plan", "state"]),
        (torch.float32, 4, True, ["plan", "generic"]),
        (torch.bfloat16, 5, True, ["plan", "generic"]),
        (torch.bfloat16, 8, True, ["plan", "generic"]),
        (torch.bfloat16, 8, False, ["plan", "generic"]),
    ],
)
def test_commit_kernel_order(dtype, window, conv, expected):
    events = []
    descriptors = _commit_descriptors(dtype, window)

    def record(name):
        return lambda *args: events.append(name)

    commit.commit(
        descriptors,
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([0, 4, 8], dtype=torch.int32),
        commit_conv=conv,
        plan_jit=record("plan"),
        compact_jit=record("compact"),
        state_jit=record("state"),
        generic_jit=record("generic"),
    )
    assert events == expected


@pytest.mark.parametrize(
    "pages,offsets,error",
    [(0, [0, 2, 4], "checkpoint page"), (3, [0, 3, 4], "request span")],
)
def test_verify_rejects_invalid_page_or_span(pages, offsets, error):
    q = torch.empty(1, 4, 1, 128, dtype=torch.bfloat16)
    gates = torch.empty(4, 1, dtype=q.dtype)
    with pytest.raises(ValueError, match=error):
        verify.prepare(
            gates[0],
            gates,
            gates,
            gates[0],
            q,
            q,
            q,
            checkpoint_state=torch.empty(pages, 1, 128, 128, dtype=q.dtype),
            replay_cache=torch.empty(pages, 1, 2, 257),
            query_start_loc=torch.tensor(offsets),
            state_indices=torch.tensor([2, 1]),
            spec_query_len=2,
        )


def test_chunked_verify_cache_requirements():
    stride = (8 * 128 * 128, 128 * 128, 128, 1)
    supports = verify.supports_chunked_verify
    assert all(supports(w, "bfloat16", 2, stride, 0) for w in range(2, 9))
    assert all(supports(w, "bfloat16", 4, stride, 0) for w in (2, 3, 4))
    assert not any(supports(w, "bfloat16", ratio, stride, 0) for w in range(5, 9) for ratio in (1, 3, 4))
    assert not any(supports(w, "bfloat16", 2, stride, 0) for w in (1, 9))
    assert not supports(4, "float32", 4, stride, 0)
    assert not supports(4, "bfloat16", 5, stride, 0)
    assert not supports(4, "bfloat16", 4, stride, 1)
    assert not supports(4, "bfloat16", 4, (stride[0] + 1, *stride[1:]), 0)


def test_compact_tiles_fit_unified_buffer():
    tile, ub = compact.compact_geometry(8192, 3, "bfloat16", True)
    assert tile < 8192 and ub <= 128 * 1024 and tile % 256 == 0


def test_commit_checks_flat_tables_and_sampler_bounds_before_launch():
    desc = _commit_descriptors(torch.bfloat16, 4)
    assert desc.num_layers == 3
    with pytest.raises(ValueError, match="batch"):
        commit.commit(desc, torch.ones(3, dtype=torch.int32), torch.arange(3), torch.arange(4))
    with pytest.raises(ValueError, match="mapping"):
        commit.commit(desc, torch.tensor([1]), torch.tensor([1]), torch.tensor([0, 1]), mapping=torch.tensor([1]))
