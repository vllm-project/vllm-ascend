# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for C2 pure-decode fused pooling and ring-state update."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41 import compressor as compressor_module
from vllm_ascend.models.deepseek_v41.cache_config import STATE_RING_ROWS
from vllm_ascend.ops.triton.compressor import compressor_triton as ct


class _FakeNpuTensor:
    """Thin CPU-backed wrapper reporting ``device.type == 'npu'`` for dispatch tests."""

    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor
        self.device = SimpleNamespace(type="npu")
        self.zero_called = 0

    @property
    def dtype(self):
        return self._tensor.dtype

    @property
    def ndim(self):
        return self._tensor.ndim

    @property
    def shape(self):
        return self._tensor.shape

    def is_contiguous(self):
        return self._tensor.is_contiguous()

    def stride(self, dim: int | None = None):
        return self._tensor.stride() if dim is None else self._tensor.stride(dim)

    def zero_(self):
        self.zero_called += 1
        self._tensor.zero_()
        return self

    def __getitem__(self, item):
        return self._tensor[item]


def _make_fake_inputs(tokens: int, batches: int, width: int = 16, num_blocks: int = 8):
    kv = _FakeNpuTensor(torch.zeros((tokens, width), dtype=torch.float32))
    scores = _FakeNpuTensor(torch.zeros((tokens, width), dtype=torch.float32))
    state_cache = _FakeNpuTensor(torch.zeros((num_blocks, STATE_RING_ROWS, 2 * width), dtype=torch.float32))
    metadata = _FakeNpuTensor(torch.zeros((5, batches), dtype=torch.int32))
    out = _FakeNpuTensor(torch.full((tokens, width), 7.0, dtype=torch.bfloat16))
    return kv, scores, state_cache, metadata, out


def _reference_c2_fused(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_cache: torch.Tensor,
    metadata: torch.Tensor,
    out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32-compute / BF16-output reference matching the fused kernel WAR order."""
    out.zero_()
    num_batches = metadata.shape[1]
    num_cache_blocks = state_cache.shape[0]
    head_dim = kv.shape[1]
    for batch in range(num_batches):
        start_pos = int(metadata[0, batch].item())
        used_len = int(metadata[1, batch].item())
        if used_len <= 0:
            continue
        seg_row_base = int(metadata[3, batch].item())
        cache_row = int(metadata[4, batch].item())
        if cache_row <= 0 or cache_row >= num_cache_blocks:
            continue

        groups_in_batch = (start_pos + used_len) // 2 - start_pos // 2
        for local_group in range(groups_in_batch):
            group_idx = start_pos // 2 + local_group
            token_pos = [group_idx * 2, group_idx * 2 + 1]
            seg_off = [p - start_pos for p in token_pos]
            residual = start_pos - group_idx * 2
            score_pair = torch.empty((2, head_dim), dtype=torch.float32)
            kv_pair = torch.empty((2, head_dim), dtype=torch.float32)
            if residual > 0:
                for i in range(2):
                    if seg_off[i] >= 0:
                        score_pair[i] = scores[seg_row_base + seg_off[i]]
                        kv_pair[i] = kv[seg_row_base + seg_off[i]]
                    else:
                        slot = token_pos[i] % STATE_RING_ROWS
                        kv_pair[i] = state_cache[cache_row, slot, :head_dim]
                        score_pair[i] = state_cache[cache_row, slot, head_dim:]
            else:
                for i in range(2):
                    score_pair[i] = scores[seg_row_base + seg_off[i]]
                    kv_pair[i] = kv[seg_row_base + seg_off[i]]
            score_max = score_pair.max(dim=0).values
            e = torch.exp(score_pair - score_max.unsqueeze(0))
            prob = e / e.sum(dim=0, keepdim=True)
            pooled = (prob * kv_pair).sum(dim=0)
            out_row = seg_row_base + (group_idx + 1) * 2 - 1 - start_pos
            out[out_row] = pooled.to(torch.bfloat16)

        tail_count = min(used_len, STATE_RING_ROWS)
        for write_idx in range(tail_count):
            token_in_seg = used_len - tail_count + write_idx
            proj_row = seg_row_base + token_in_seg
            slot = (start_pos + token_in_seg) % STATE_RING_ROWS
            state_cache[cache_row, slot, :head_dim] = kv[proj_row]
            state_cache[cache_row, slot, head_dim:] = scores[proj_row]
    return out, state_cache


def _reference_c2_unfused(
    kv: torch.Tensor,
    scores: torch.Tensor,
    state_cache: torch.Tensor,
    metadata: torch.Tensor,
    out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-pass unfused reference: all pooling reads finish before any ring writes."""
    out.zero_()
    num_batches = metadata.shape[1]
    num_cache_blocks = state_cache.shape[0]
    head_dim = kv.shape[1]

    for batch in range(num_batches):
        start_pos = int(metadata[0, batch].item())
        used_len = int(metadata[1, batch].item())
        cache_row = int(metadata[4, batch].item())
        if used_len <= 0 or cache_row <= 0 or cache_row >= num_cache_blocks:
            continue
        seg_row_base = int(metadata[3, batch].item())
        groups_in_batch = (start_pos + used_len) // 2 - start_pos // 2
        for local_group in range(groups_in_batch):
            group_idx = start_pos // 2 + local_group
            token_pos = [group_idx * 2, group_idx * 2 + 1]
            seg_off = [p - start_pos for p in token_pos]
            score_pair = torch.empty((2, head_dim), dtype=torch.float32)
            kv_pair = torch.empty((2, head_dim), dtype=torch.float32)
            for i in range(2):
                if seg_off[i] >= 0:
                    score_pair[i] = scores[seg_row_base + seg_off[i]]
                    kv_pair[i] = kv[seg_row_base + seg_off[i]]
                else:
                    slot = token_pos[i] % STATE_RING_ROWS
                    kv_pair[i] = state_cache[cache_row, slot, :head_dim]
                    score_pair[i] = state_cache[cache_row, slot, head_dim:]
            score_max = score_pair.max(dim=0).values
            e = torch.exp(score_pair - score_max.unsqueeze(0))
            prob = e / e.sum(dim=0, keepdim=True)
            pooled = (prob * kv_pair).sum(dim=0)
            out_row = seg_row_base + (group_idx + 1) * 2 - 1 - start_pos
            out[out_row] = pooled.to(torch.bfloat16)

    for batch in range(num_batches):
        start_pos = int(metadata[0, batch].item())
        used_len = int(metadata[1, batch].item())
        cache_row = int(metadata[4, batch].item())
        if used_len <= 0 or cache_row <= 0 or cache_row >= num_cache_blocks:
            continue
        seg_row_base = int(metadata[3, batch].item())
        tail_count = min(used_len, STATE_RING_ROWS)
        for write_idx in range(tail_count):
            token_in_seg = used_len - tail_count + write_idx
            proj_row = seg_row_base + token_in_seg
            slot = (start_pos + token_in_seg) % STATE_RING_ROWS
            state_cache[cache_row, slot, :head_dim] = kv[proj_row]
            state_cache[cache_row, slot, head_dim:] = scores[proj_row]
    return out, state_cache


@pytest.mark.parametrize("batches", [3, 4, 8, 64, 96, 128])
def test_compressor_from_projected_dispatches_fused_decode(monkeypatch, batches):
    tokens = batches * 4
    kv, scores, state_cache, metadata, out = _make_fake_inputs(tokens, batches)
    fused_launches = []

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                fused_launches.append((grid, args, kwargs))

            return _launch

    monkeypatch.setattr(ct, "_fused_c2_decode_pool_update_kernel", _FakeKernel())
    monkeypatch.setattr(
        ct,
        "_pool_kernel",
        MagicMock(side_effect=AssertionError("unexpected unfused pool launch")),
    )
    monkeypatch.setattr(
        ct,
        "_cache_update_kernel",
        MagicMock(side_effect=AssertionError("unexpected unfused cache launch")),
    )

    result = ct.compressor_from_projected(
        kv,
        scores,
        state_cache,
        metadata,
        out,
        max_query_len=4,
        num_cores=20,
        prev_rows=None,
        prev_row_indices=None,
        allow_fused_decode=True,
    )

    assert result is out
    assert out.zero_called == 1
    assert torch.count_nonzero(out._tensor) == 0
    assert len(fused_launches) == 1
    grid, args, kwargs = fused_launches[0]
    assert grid == (batches,)
    assert args[5:8] == (tokens, batches, state_cache.shape[0])
    assert kwargs == {"CACHE_SIZE": STATE_RING_ROWS, "HEAD_DIM": 16}


@pytest.mark.parametrize(
    ("batches", "max_query_len", "allow_fused_decode"),
    [
        (1, 6, True),
        (2, 6, True),
        (4, STATE_RING_ROWS + 1, True),
        (4, 6, False),
    ],
)
def test_compressor_from_projected_falls_back_when_out_of_bounds(
    monkeypatch, batches, max_query_len, allow_fused_decode
):
    tokens = max(batches * 6, max_query_len)
    kv, scores, state_cache, metadata, out = _make_fake_inputs(tokens, batches)
    pool_calls: list[tuple] = []
    cache_calls: list[tuple] = []

    class _Recorder:
        def __init__(self, bucket):
            self._bucket = bucket

        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                self._bucket.append((grid, args, kwargs))

            return _launch

    monkeypatch.setattr(
        ct,
        "launch_fused_c2_decode_pool_update",
        MagicMock(side_effect=AssertionError("fused launch must not trigger")),
    )
    monkeypatch.setattr(ct, "_pool_kernel", _Recorder(pool_calls))
    monkeypatch.setattr(ct, "_cache_update_kernel", _Recorder(cache_calls))

    result = ct.compressor_from_projected(
        kv,
        scores,
        state_cache,
        metadata,
        out,
        max_query_len=max_query_len,
        num_cores=20,
        prev_rows=None,
        prev_row_indices=None,
        allow_fused_decode=allow_fused_decode,
    )

    assert result is out
    assert out.zero_called == 1
    assert len(pool_calls) == 1
    assert len(cache_calls) == 1


def test_compressor_from_projected_pcp_prev_rows_stays_single_pool_launch(monkeypatch):
    batches = 4
    tokens = 16
    kv, scores, state_cache, metadata, out = _make_fake_inputs(tokens, batches)
    prev_rows = _FakeNpuTensor(torch.zeros((2, 32), dtype=torch.float32))
    prev_row_indices = _FakeNpuTensor(torch.full((batches,), -1, dtype=torch.int64))
    pool_calls = []

    class _Recorder:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                pool_calls.append((grid, args, kwargs))

            return _launch

    monkeypatch.setattr(
        ct,
        "launch_fused_c2_decode_pool_update",
        MagicMock(side_effect=AssertionError("PCP path must not enter fused decode")),
    )
    monkeypatch.setattr(ct, "_pool_kernel", _Recorder())
    monkeypatch.setattr(
        ct,
        "_cache_update_kernel",
        MagicMock(side_effect=AssertionError("PCP path must return right after _pool_kernel")),
    )

    result = ct.compressor_from_projected(
        kv,
        scores,
        state_cache,
        metadata,
        out,
        max_query_len=4,
        num_cores=20,
        prev_rows=prev_rows,
        prev_row_indices=prev_row_indices,
        allow_fused_decode=True,
    )

    assert result is out
    assert out.zero_called == 1
    assert len(pool_calls) == 1


@pytest.mark.parametrize(
    ("device_type", "uses_a5", "meta_kwargs", "expected_allow"),
    [
        # 1 or 2 real decode requests stay unfused (below B>=3 crossover on 910C).
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=0, num_decodes=1, num_actual_reqs=1, num_reqs=4),
            False,
        ),
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=0, num_decodes=2, num_actual_reqs=2, num_reqs=4),
            False,
        ),
        # 0 real requests in a non-empty bucket must stay unfused (also covers zeroed fallback).
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=0, num_decodes=0, num_actual_reqs=0, num_reqs=4),
            False,
        ),
        # Missing classification metadata (all-zero _request_counts with 4 real requests).
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=0, num_decodes=0, num_actual_reqs=4, num_reqs=4),
            False,
        ),
        # Missing attributes entirely.
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=None, num_decodes=None, num_actual_reqs=4, num_reqs=4),
            False,
        ),
        # Mixed batch with prefills.
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=1, num_decodes=3, num_actual_reqs=4, num_reqs=4),
            False,
        ),
        # A5 packed-cache fallback and Atlas A2 orthogonal split (A2 owned by #22782).
        (
            AscendDeviceType.A5,
            True,
            dict(num_prefills=0, num_decodes=4, num_actual_reqs=4, num_reqs=4),
            False,
        ),
        (
            AscendDeviceType.A2,
            False,
            dict(num_prefills=0, num_decodes=4, num_actual_reqs=4, num_reqs=4),
            False,
        ),
        # Eligible Atlas A3 pure multi-request decode (full, padded, and >64 buckets).
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=0, num_decodes=4, num_actual_reqs=4, num_reqs=4),
            True,
        ),
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=0, num_decodes=3, num_actual_reqs=3, num_reqs=4),
            True,
        ),
        (
            AscendDeviceType.A3,
            False,
            dict(num_prefills=0, num_decodes=96, num_actual_reqs=96, num_reqs=96),
            True,
        ),
    ],
)
def test_pool_projected_allow_fused_decode_gating(monkeypatch, device_type, uses_a5, meta_kwargs, expected_allow):
    captured = {}

    def _fake_compressor_from_projected(*args, **kwargs):
        captured["kwargs"] = kwargs
        return args[4]

    monkeypatch.setattr(compressor_module, "get_ascend_device_type", lambda: device_type)
    monkeypatch.setattr(compressor_module, "uses_a5_packed_cache", lambda: uses_a5)
    monkeypatch.setattr(ct, "compressor_from_projected", _fake_compressor_from_projected)

    comp = compressor_module.DeepseekV41Compressor.__new__(compressor_module.DeepseekV41Compressor)
    comp._ring_num_cores = 20
    comp._ring_pooled = torch.zeros((16, 16), dtype=torch.bfloat16)
    comp.state_cache = SimpleNamespace(kv_cache=torch.zeros((4, STATE_RING_ROWS, 1, 32), dtype=torch.float32))
    comp.norm = lambda x: x

    metadata = SimpleNamespace(
        c2_ring_metadata=torch.zeros((5, 4), dtype=torch.int32),
        max_query_len=4,
        **meta_kwargs,
    )
    kv = torch.zeros((16, 16), dtype=torch.float32)
    scores = torch.zeros((16, 16), dtype=torch.float32)

    comp.pool_projected(kv, scores, metadata, prev_rows=None, prev_row_indices=None)

    assert captured["kwargs"]["allow_fused_decode"] is expected_allow


def test_fused_kernel_contract_and_reference_bit_exactness():
    kernel_fn = getattr(
        ct._fused_c2_decode_pool_update_kernel,
        "fn",
        ct._fused_c2_decode_pool_update_kernel,
    )
    source = inspect.getsource(kernel_fn)
    assert ".to(tl.int64)" in source
    assert "(cache_row > 0) & (cache_row < num_cache_blocks)" in source
    assert STATE_RING_ROWS == 32

    torch.manual_seed(0)
    head_dim = 16
    num_blocks = 5
    # 5 requests covering:
    # 0: even start_pos=0, used_len=6, page=1
    # 1: odd start_pos=31 (ring wrap-around 31->0 + residual read before overwrite!), used_len=5, page=2
    # 2: padded slot used_len=0, page=0
    # 3: null-page cache_row=0 with used_len=4 (must skip read and write!)
    # 4: out-of-bounds cache_row=num_blocks with used_len=4 (must skip read and write!)
    tokens = 20
    kv = torch.randn((tokens, head_dim), dtype=torch.float32)
    scores = torch.randn((tokens, head_dim), dtype=torch.float32)
    init_cache = torch.randn((num_blocks, STATE_RING_ROWS, 2 * head_dim), dtype=torch.float32)
    metadata = torch.tensor(
        [
            [0, 31, 0, 1, 0],  # start_pos
            [6, 5, 0, 4, 4],  # used_len
            [0, 6, 11, 11, 15],  # out_row_offset (reserved)
            [0, 6, 11, 11, 15],  # seg_row_base
            [1, 2, 0, 0, num_blocks],  # cache_row (page id)
        ],
        dtype=torch.int32,
    )

    out_fused = torch.full((tokens, head_dim), 9.0, dtype=torch.bfloat16)
    cache_fused = init_cache.clone()
    _reference_c2_fused(kv, scores, cache_fused, metadata, out_fused)

    out_unfused = torch.full((tokens, head_dim), 9.0, dtype=torch.bfloat16)
    cache_unfused = init_cache.clone()
    _reference_c2_unfused(kv, scores, cache_unfused, metadata, out_unfused)

    assert torch.equal(out_fused, out_unfused)
    assert torch.equal(cache_fused, cache_unfused)
    # Null page 0 must remain untouched.
    assert torch.equal(cache_fused[0], init_cache[0])
    # Rows belonging to null/OOB/padded requests stay zeroed from out.zero_().
    assert torch.count_nonzero(out_fused[11:]) == 0
