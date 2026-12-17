# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU unit tests for the aclnn-friendly Mamba state gather/scatter.

The production path runs on NPU through aclnn (see the e2e suite
``tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mamba_state_index.py``).
These tests exercise the selection/layout semantics on CPU for *both* code
paths of the implementation: the contiguous row-width re-interpretation
(``_wide_rows`` fast path) and the direct-op fallback, which upstream e2e
layouts never reach because their storage is one row short of the wide view.
"""

import math

import pytest
import torch

from vllm_ascend.ops.triton.mamba.state_index import (
    STATE_IO_BLOCK_SIZE,
    gather_ssm_states,
    scatter_ssm_states_,
)


def reference_gather(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out_dtype = state.dtype if output_dtype is None else output_dtype
    rows = []
    for idx, has_init in zip(indices.tolist(), has_initial_state.tolist()):
        rows.append(state[idx].clone() if has_init else torch.zeros_like(state[0]))
    return torch.stack(rows).to(out_dtype)


def reference_scatter(
    state: torch.Tensor,
    indices: torch.Tensor,
    source: torch.Tensor,
) -> torch.Tensor:
    out = state.clone()
    for idx, row in zip(indices.tolist(), source):
        out[idx] = row.to(out.dtype)
    return out


def make_state(
    num_states: int,
    state_shape: tuple[int, ...],
    padding: int,
    *,
    full_storage: bool,
    fill: float | None = None,
) -> tuple[torch.Tensor, int, int]:
    """Build a page-padded state view.

    ``full_storage=True`` allocates ``num_states * (row_size + padding)``
    elements so the wide-row view fits (fast path); ``False`` allocates
    ``(num_states - 1) * stride + row_size`` like the e2e suite, which keeps
    the direct-op fallback active. ``fill`` writes a sentinel into every
    padding gap (except the last row when storage is not full).
    """
    row_size = math.prod(state_shape)
    stride0 = row_size + padding
    n = num_states * stride0 if full_storage else (num_states - 1) * stride0 + row_size
    storage = torch.zeros(n, dtype=torch.float32)
    if fill is not None and padding:
        if full_storage:
            wide = storage.as_strided((num_states, stride0), (stride0, 1), 0)
            wide[:, row_size:] = fill
        else:
            # The last row has no padding gap in this storage layout.
            for i in range(num_states - 1):
                storage[i * stride0 + row_size : (i + 1) * stride0] = fill
    inner_strides = []
    running = 1
    for dim in reversed(state_shape):
        inner_strides.append(running)
        running *= dim
    inner_strides.reverse()
    state = storage.as_strided((num_states, *state_shape), (stride0, *inner_strides), 0)
    return state, row_size, stride0


SHAPES = [
    (1, 1, STATE_IO_BLOCK_SIZE - 1),
    (1, 1, STATE_IO_BLOCK_SIZE),
    (1, 1, STATE_IO_BLOCK_SIZE + 1),
    (8, 128, 128),
]


@pytest.mark.parametrize("full_storage", [False, True], ids=["fallback", "wide"])
@pytest.mark.parametrize("padding", [0, 13])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("state_shape", SHAPES)
def test_gather_matches_reference(state_shape, index_dtype, padding, full_storage):
    num_states = 5
    state, _, _ = make_state(num_states, state_shape, padding, full_storage=full_storage)
    for state_idx in range(num_states):
        state[state_idx].fill_(state_idx + 0.25)

    indices = torch.tensor([3, 0, 2], dtype=index_dtype)
    has_initial_state = torch.tensor([True, False, True])

    gathered = gather_ssm_states(state, indices, has_initial_state, output_dtype=torch.bfloat16)
    expected = reference_gather(state, indices, has_initial_state, output_dtype=torch.bfloat16)
    assert torch.equal(gathered, expected)

    gathered_fp32 = gather_ssm_states(state, indices, has_initial_state)
    expected_fp32 = reference_gather(state, indices, has_initial_state)
    assert torch.equal(gathered_fp32, expected_fp32)


@pytest.mark.parametrize("full_storage", [False, True], ids=["fallback", "wide"])
@pytest.mark.parametrize("padding", [0, 13])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("state_shape", SHAPES)
def test_scatter_matches_reference_and_preserves_padding(state_shape, index_dtype, padding, full_storage):
    num_states = 5
    state, row_size, stride0 = make_state(num_states, state_shape, padding, full_storage=full_storage, fill=-1.0)
    for state_idx in range(num_states):
        state[state_idx].fill_(state_idx + 0.25)

    indices = torch.tensor([3, 0, 2], dtype=index_dtype)
    # Mixed dtype, like the recurrent path writing bf16 states into an fp32 cache.
    source = (
        torch.arange(indices.numel() * row_size, dtype=torch.float32)
        .reshape(indices.numel(), *state_shape)
        .to(torch.bfloat16)
    )

    expected = reference_scatter(state, indices, source)
    scatter_ssm_states_(state, indices, source)

    assert torch.equal(state, expected)

    # Unselected rows keep their logical contents.
    assert torch.equal(state[1], torch.full_like(state[1], 1.25))
    assert torch.equal(state[4], torch.full_like(state[4], 4.25))

    if padding:
        limit = num_states if full_storage else num_states - 1
        gaps = state.as_strided((limit, stride0), (stride0, 1), state.storage_offset())[:, row_size:]
        # The padding gap of every written row is preserved bit-for-bit.
        assert torch.equal(gaps, torch.full_like(gaps, -1.0))


def test_gather_zero_rows_without_initial_state():
    # Stale/garbage index contents on disabled rows must stay harmless.
    state, _, _ = make_state(6, (4, 8), 3, full_storage=True)
    state.fill_(1.0)
    indices = torch.tensor([5, 999, 2], dtype=torch.int32)
    has_initial_state = torch.tensor([True, False, True])
    gathered = gather_ssm_states(state, indices, has_initial_state)
    assert torch.equal(gathered[1], torch.zeros_like(gathered[1]))
    assert torch.equal(gathered[0], torch.full_like(gathered[0], 1.0))
    assert torch.equal(gathered[2], torch.full_like(gathered[2], 1.0))


def test_rejects_empty_state_cache():
    state = torch.empty((0, 8), dtype=torch.float32)
    indices = torch.empty((0,), dtype=torch.int32)
    has_initial_state = torch.empty((0,), dtype=torch.bool)
    with pytest.raises(ValueError, match="at least one row"):
        gather_ssm_states(state, indices, has_initial_state)


def test_rejects_overlapping_state_rows():
    row_size = 8
    storage = torch.zeros(2 * row_size, dtype=torch.float32)
    state = storage.as_strided((2, row_size), (row_size - 1, 1))
    indices = torch.tensor([0], dtype=torch.int32)
    has_initial_state = torch.tensor([True])
    with pytest.raises(ValueError, match=r"stride\(0\)"):
        gather_ssm_states(state, indices, has_initial_state)


def test_rejects_mismatched_source_shape():
    state, _, _ = make_state(4, (8,), 0, full_storage=True)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    source = torch.zeros((3, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match="source shape"):
        scatter_ssm_states_(state, indices, source)
