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
    assert all(supports(w, "bfloat16", 3, stride, 0) for w in (2, 3, 4))
    assert not any(supports(w, "bfloat16", 3, stride, 0) for w in (1, 5))
    assert not supports(4, "float32", 3, stride, 0)
    assert not supports(4, "bfloat16", 4, stride, 0)
    assert not supports(4, "bfloat16", 3, stride, 1)
    assert not supports(4, "bfloat16", 3, (stride[0] + 1, *stride[1:]), 0)


def test_chunked_verify_rejects_non_dense_qk_head_and_non_contiguous_dma_views():
    checkpoint = torch.empty(4, 8, 128, 128, dtype=torch.bfloat16)
    replay = torch.empty(4, 8, 4, 257, dtype=torch.float32)
    q = torch.empty(1, 4, 4, 128, dtype=torch.bfloat16)
    k = torch.empty(1, 4, 4, 128, dtype=torch.bfloat16)
    v = torch.empty(1, 4, 8, 128, dtype=torch.bfloat16)
    gate = torch.empty(4, 8, dtype=torch.bfloat16)
    al = torch.zeros(8, dtype=torch.float32)
    bias = torch.zeros(8, dtype=torch.bfloat16)
    offsets = torch.tensor([0, 4], dtype=torch.int32)
    indices = torch.tensor([1], dtype=torch.int32)

    assert verify.can_use_chunked_verify(
        q,
        k,
        checkpoint,
        4,
        A_log=al,
        a=gate,
        b=gate,
        dt_bias=bias,
        v=v,
        replay_cache=replay,
        query_start_loc=offsets,
        state_indices=indices,
    )
    # GQA ratio=4 (hv=8, hk=2) must fall back to Triton.
    q_ratio4 = torch.empty(1, 4, 2, 128, dtype=torch.bfloat16)
    assert not verify.can_use_chunked_verify(q_ratio4, q_ratio4, checkpoint, 4)
    # Non-dense head stride on Q (e.g. interleaved QK head_stride=256) must be rejected.
    interleaved_q = torch.empty(1, 4, 8, 128, dtype=torch.bfloat16)[:, :, ::2, :]
    assert not verify.can_use_chunked_verify(interleaved_q, k, checkpoint, 4)
    # Strided state_indices (index_stride > 1) stays supported.
    strided_indices = torch.tensor([1, 0, 2, 0], dtype=torch.int32)[::2]
    assert verify.can_use_chunked_verify(q, k, checkpoint, 4, query_start_loc=offsets, state_indices=strided_indices)
    # Non-contiguous V or padded replay row stride must be rejected so callers fall back to Triton.
    non_dense_v = torch.empty(1, 4, 16, 128, dtype=torch.bfloat16)[:, :, ::2, :]
    assert not verify.can_use_chunked_verify(q, k, checkpoint, 4, v=non_dense_v)
    padded_replay = torch.empty(4, 8, 4, 264, dtype=torch.float32)[..., :257]
    assert not verify.can_use_chunked_verify(q, k, checkpoint, 4, replay_cache=padded_replay)
    # Oversized strided page pools (> int32.max elements) must fall back to 64-bit Triton verify.
    meta_base = torch.empty(1, dtype=torch.bfloat16, device="meta")
    oversized_ckpt = meta_base.as_strided((131073, 8, 128, 128), (8 * 16384, 16384, 128, 1))
    meta_q = torch.empty(1, 4, 4, 128, dtype=torch.bfloat16, device="meta")
    assert not verify.can_use_chunked_verify(meta_q, meta_q, oversized_ckpt, 4)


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
