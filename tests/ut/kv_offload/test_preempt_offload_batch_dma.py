# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for PreemptOffloadWorker batched DMA and span coalescing."""

from __future__ import annotations

import ctypes
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker as worker_mod
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.metadata import (
    MambaConvLoadMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.preempt_offload.worker import (
    MambaConvCacheBinding,
    PreemptOffloadWorker,
)


def _make_memmove_batch_op(recorded_calls: list[tuple[list[int], list[int], list[int], int]]):
    """Simulate swap_blocks_batch in host memory using real ctypes.memmove."""

    def _fake_swap_blocks_batch(
        src_ptrs: torch.Tensor,
        dst_ptrs: torch.Tensor,
        sizes: torch.Tensor,
        direction: int,
    ) -> None:
        srcs = src_ptrs.tolist()
        dsts = dst_ptrs.tolist()
        szs = sizes.tolist()
        recorded_calls.append((srcs, dsts, szs, int(direction)))
        for s_ptr, d_ptr, nbytes in zip(srcs, dsts, szs):
            ctypes.memmove(d_ptr, s_ptr, nbytes)

    return _fake_swap_blocks_batch


class _FakeNpuTensorView:
    """Thin proxy reporting device.type == 'npu' while delegating storage/ops to a real CPU tensor."""

    def __init__(self, inner: torch.Tensor) -> None:
        self._inner = inner
        self.device = SimpleNamespace(type="npu")

    def __getattr__(self, item: str):
        return getattr(self._inner, item)

    def __getitem__(self, item):
        return self._inner[item]


def test_coalesce_block_pairs_merges_only_consecutive_runs() -> None:
    assert worker_mod._coalesce_block_pairs([], []) == []
    assert worker_mod._coalesce_block_pairs([5], [2]) == [(5, 2, 1)]
    assert worker_mod._coalesce_block_pairs([2, 3, 4, 9, 10, 1], [0, 1, 2, 3, 4, 8]) == [
        (2, 0, 3),
        (9, 3, 2),
        (1, 8, 1),
    ]
    # Non-matching step on dst must split the run.
    assert worker_mod._coalesce_block_pairs([0, 1, 2], [0, 2, 3]) == [(0, 0, 1), (1, 2, 2)]


def test_batch_dma_coalesces_contiguous_and_handles_strided_hybrid_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 6 logical blocks:
    # 1. Full Attention contiguous tensor (scale=2, 12 physical rows x 16 bytes)
    # 2. Interleaved K/V strided view (scale=2, 12 rows x 8 bytes, stride=16 bytes)
    # 3. Hybrid Mamba Conv strided view (scale=1, 6 rows x (4, 4) int32 = 64 bytes, stride=96 bytes)
    num_blocks = 6
    attn_gpu_raw = torch.arange(num_blocks * 2 * 16, dtype=torch.uint8).view(num_blocks * 2, 16)
    attn_cpu = torch.zeros_like(attn_gpu_raw)

    interleaved_backing = torch.arange(num_blocks * 2 * 16, dtype=torch.uint8)
    k_gpu_raw = interleaved_backing.as_strided((num_blocks * 2, 8), (16, 1))
    k_cpu = torch.zeros((num_blocks * 2, 8), dtype=torch.uint8)

    mamba_backing = torch.arange(num_blocks * 24, dtype=torch.int32)
    conv_gpu_raw = mamba_backing.as_strided((num_blocks, 4, 4), (24, 4, 1))
    conv_cpu = torch.zeros((num_blocks, 4, 4), dtype=torch.int32)

    worker = PreemptOffloadWorker(SimpleNamespace(speculative_config=None), None, None)
    worker.gpu_kv_caches = {
        "attn": _FakeNpuTensorView(attn_gpu_raw),  # type: ignore[dict-item]
        "interleaved_k": _FakeNpuTensorView(k_gpu_raw),  # type: ignore[dict-item]
        "conv": _FakeNpuTensorView(conv_gpu_raw),  # type: ignore[dict-item]
    }
    worker.cpu_kv_caches = {
        "attn": attn_cpu,
        "interleaved_k": k_cpu,
        "conv": conv_cpu,
    }
    worker.block_size_scale = {"attn": 2, "interleaved_k": 2, "conv": 1}
    worker.mamba_conv_cache_bindings = {"conv": MambaConvCacheBinding(state_shape=(4, 4), state_dtype=torch.int32)}
    worker.num_spec_tokens = 1
    worker.store_stream = MagicMock()
    worker.load_stream = MagicMock()

    recorded: list[tuple[list[int], list[int], list[int], int]] = []
    monkeypatch.setattr(worker_mod, "_get_swap_blocks_batch_op", lambda: _make_memmove_batch_op(recorded))

    # Blocks [1, 2, 3, 5] -> CPU [0, 1, 2, 4]: 2 coalesced runs [(1,0,3), (5,4,1)]
    with (
        patch.object(worker_mod.torch.npu, "synchronize"),
        patch.object(worker_mod.torch.npu, "stream", side_effect=lambda s: nullcontext()),
        patch.object(worker_mod.torch.npu, "Event"),
    ):
        worker._submit_transfer([1, 2, 3, 5], [0, 1, 2, 4], event_idx=1, is_store=True, sync=True)

        assert len(recorded) == 1
        srcs, dsts, szs, direction = recorded[0]
        assert direction == worker_mod._DIRECTION_D2H
        # attn: 2 coalesced runs (96, 32); interleaved_k: 4 blocks * scale 2 = 8 ops (8); conv: 4 ops (64).
        assert len(srcs) == 2 + 8 + 4
        assert sorted(szs) == sorted([3 * 2 * 16, 1 * 2 * 16] + [8] * 8 + [64] * 4)
        assert worker._completed_store_events == {1: 1}

        # Zero GPU tensors and restore from CPU [0, 1, 2, 4] -> GPU [2, 3, 4, 0] + conv correction on GPU block 0.
        attn_before = attn_gpu_raw.clone()
        k_before = k_gpu_raw.clone()
        conv_before = conv_gpu_raw.clone()
        attn_gpu_raw.zero_()
        interleaved_backing.zero_()
        mamba_backing.zero_()

        worker._submit_transfer(
            [0, 1, 2, 4],
            [2, 3, 4, 0],
            event_idx=2,
            is_store=False,
            sync=True,
            mamba_conv_loads=[MambaConvLoadMeta(gpu_block_id=0, cpu_block_id=4, source_offset=1)],
        )

    assert len(recorded) == 2
    assert recorded[1][3] == worker_mod._DIRECTION_H2D
    # Verify exact byte parity for every restored logical block.
    for orig_gpu_b, new_gpu_b in [(1, 2), (2, 3), (3, 4), (5, 0)]:
        torch.testing.assert_close(
            attn_gpu_raw[new_gpu_b * 2 : (new_gpu_b + 1) * 2],
            attn_before[orig_gpu_b * 2 : (orig_gpu_b + 1) * 2],
        )
        torch.testing.assert_close(
            k_gpu_raw[new_gpu_b * 2 : (new_gpu_b + 1) * 2],
            k_before[orig_gpu_b * 2 : (orig_gpu_b + 1) * 2],
        )
    for orig_gpu_b, new_gpu_b in [(1, 2), (2, 3), (3, 4)]:
        torch.testing.assert_close(conv_gpu_raw[new_gpu_b], conv_before[orig_gpu_b])
    # Block 0 received conv correction: first (4 - 1 = 3) rows copied from source_offset=1..4 of block 5.
    torch.testing.assert_close(conv_gpu_raw[0, :3], conv_before[5, 1:4])
    assert worker._load_hwm == 2


def test_batch_dma_falls_back_for_non_contiguous_row_payload_and_keeps_async_buffers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Non-contiguous inner row (transpose of last two dims) must use fallback copy_.
    raw = torch.arange(4 * 3 * 2, dtype=torch.float32).view(4, 3, 2)
    gpu_noncontig = _FakeNpuTensorView(raw.transpose(1, 2))
    cpu_noncontig = torch.zeros((4, 2, 3), dtype=torch.float32)

    gpu_contig_raw = torch.arange(4 * 8, dtype=torch.uint8).view(4, 8)
    cpu_contig = torch.zeros_like(gpu_contig_raw)

    worker = PreemptOffloadWorker(SimpleNamespace(speculative_config=None), None, None)
    worker.gpu_kv_caches = {
        "noncontig": gpu_noncontig,  # type: ignore[dict-item]
        "contig": _FakeNpuTensorView(gpu_contig_raw),  # type: ignore[dict-item]
    }
    worker.cpu_kv_caches = {"noncontig": cpu_noncontig, "contig": cpu_contig}
    worker.block_size_scale = {"noncontig": 1, "contig": 1}
    worker.store_stream = MagicMock()
    worker.load_stream = MagicMock()

    recorded: list[tuple[list[int], list[int], list[int], int]] = []
    monkeypatch.setattr(worker_mod, "_get_swap_blocks_batch_op", lambda: _make_memmove_batch_op(recorded))

    fake_event = MagicMock()
    fake_event.query.return_value = False

    with (
        patch.object(worker_mod.torch.npu, "synchronize"),
        patch.object(worker_mod.torch.npu, "stream", side_effect=lambda s: nullcontext()),
        patch.object(worker_mod.torch.npu, "Event", return_value=fake_event),
    ):
        # Store sync: contig uses batch op, noncontig uses fallback copy_.
        worker._submit_transfer([1, 2], [0, 1], event_idx=1, is_store=True, sync=True)
        torch.testing.assert_close(cpu_noncontig[0], raw[1].transpose(0, 1))
        torch.testing.assert_close(cpu_noncontig[1], raw[2].transpose(0, 1))
        torch.testing.assert_close(cpu_contig[0:2], gpu_contig_raw[1:3])
        assert len(recorded) == 1
        assert recorded[0][2] == [16]  # coalesced 2 blocks x 8 bytes

        # Async load (sync=False): descriptor buffers stay alive until _poll_load_events completes.
        worker._submit_transfer([0, 1], [2, 3], event_idx=5, is_store=False, sync=False)
        assert 5 in worker._load_event_buffers
        assert worker._poll_load_events() == -1
        assert 5 in worker._load_event_buffers

        fake_event.query.return_value = True
        assert worker._poll_load_events() == 5
        assert 5 not in worker._load_event_buffers


def test_interleaved_kv_pair_coalesces_into_single_contiguous_run_per_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interleaved GPU K/V views get mirrored CPU pairing and coalesce across scale & runs."""
    num_blocks = 6
    scale = 5
    row_elems = 16
    gpu_kv_backing = torch.arange(num_blocks * scale * 2 * row_elems, dtype=torch.uint8).view(
        num_blocks * scale, 2, row_elems
    )
    k_gpu = gpu_kv_backing[:, 0, :]
    v_gpu = gpu_kv_backing[:, 1, :]
    # Mirror register_kv_caches paired CPU allocation
    cpu_kv_backing = torch.zeros_like(gpu_kv_backing)
    k_cpu = cpu_kv_backing[:, 0, :]
    v_cpu = cpu_kv_backing[:, 1, :]

    pairs = worker_mod._find_interleaved_gpu_pairs(
        {"attn.0": k_gpu, "attn.1": v_gpu},
        {"attn.0": scale, "attn.1": scale},
        excluded_names=set(),
    )
    assert pairs == [("attn.0", "attn.1")]

    worker = PreemptOffloadWorker(SimpleNamespace(speculative_config=None), None, None)
    worker.gpu_kv_caches = {
        "attn.0": _FakeNpuTensorView(k_gpu),  # type: ignore[dict-item]
        "attn.1": _FakeNpuTensorView(v_gpu),  # type: ignore[dict-item]
    }
    worker.cpu_kv_caches = {"attn.0": k_cpu, "attn.1": v_cpu}
    worker.block_size_scale = {"attn.0": scale, "attn.1": scale}
    worker.store_stream = MagicMock()
    worker.load_stream = MagicMock()

    recorded: list[tuple[list[int], list[int], list[int], int]] = []
    monkeypatch.setattr(worker_mod, "_get_swap_blocks_batch_op", lambda: _make_memmove_batch_op(recorded))

    # 4 blocks in 2 runs: [(1, 0, 3), (5, 4, 1)] -> collapses from 2*4*5=40 ops down to 2 ops!
    with (
        patch.object(worker_mod.torch.npu, "synchronize"),
        patch.object(worker_mod.torch.npu, "stream", side_effect=lambda s: nullcontext()),
        patch.object(worker_mod.torch.npu, "Event"),
    ):
        worker._submit_transfer([1, 2, 3, 5], [0, 1, 2, 4], event_idx=1, is_store=True, sync=True)
        assert len(recorded) == 1
        srcs, dsts, szs, direction = recorded[0]
        assert direction == worker_mod._DIRECTION_D2H
        assert len(srcs) == 2
        assert szs == [3 * scale * 2 * row_elems, 1 * scale * 2 * row_elems]

        before = gpu_kv_backing.clone()
        gpu_kv_backing.zero_()

        worker._submit_transfer([0, 1, 2, 4], [2, 3, 4, 0], event_idx=2, is_store=False, sync=True)
        assert len(recorded) == 2
        assert len(recorded[1][0]) == 2
        for orig_b, new_b in [(1, 2), (2, 3), (3, 4), (5, 0)]:
            torch.testing.assert_close(
                gpu_kv_backing[new_b * scale : (new_b + 1) * scale],
                before[orig_b * scale : (orig_b + 1) * scale],
            )


def test_register_kv_caches_pairs_interleaved_cpu_backing_and_preserves_contracts() -> None:
    """register_kv_caches mirrors interleaved K/V GPU backing on CPU while preserving keys & unique ptrs."""
    num_blocks = 4
    scale = 2
    row_elems = 8
    backing = torch.arange(num_blocks * scale * 2 * row_elems, dtype=torch.uint8).view(num_blocks * scale, 2, row_elems)
    k_gpu = backing[:, 0, :]
    v_gpu = backing[:, 1, :]
    # Unrelated view with different ptr & shape in the same storage must not break K/V pairing.
    aliased_other = backing.view(num_blocks * scale, 2 * row_elems)[:, 4:8]

    config = SimpleNamespace(
        num_blocks=num_blocks,
        kv_cache_tensors=[SimpleNamespace(size=backing.numel(), layers=["attn", "other"])],
        kv_cache_groups=[],
    )
    worker = PreemptOffloadWorker(SimpleNamespace(speculative_config=None), config, None)
    zeros = torch.zeros

    def _unpinned_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return zeros(*args, **kwargs)

    with (
        patch.object(worker_mod.torch, "zeros", side_effect=_unpinned_zeros),
        patch.object(worker_mod.torch.npu, "Stream"),
        patch.object(worker_mod, "get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"attn": (k_gpu, v_gpu), "other": aliased_other})

    assert worker.cpu_kv_caches is not None
    assert set(worker.cpu_kv_caches) == {"attn.0", "attn.1", "other"}
    k_cpu = worker.cpu_kv_caches["attn.0"]
    v_cpu = worker.cpu_kv_caches["attn.1"]
    assert k_cpu.shape == k_gpu.shape
    assert v_cpu.shape == v_gpu.shape
    assert k_cpu.data_ptr() != v_cpu.data_ptr()
    assert v_cpu.data_ptr() == k_cpu.data_ptr() + row_elems
    assert k_cpu.stride(0) == 2 * row_elems
    assert v_cpu.stride(0) == 2 * row_elems


def test_async_load_initializes_buffer_map_on_new_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workers created via __new__ without __init__ still track and release async descriptor buffers."""
    worker = PreemptOffloadWorker.__new__(PreemptOffloadWorker)
    gpu_raw = torch.arange(4 * 8, dtype=torch.uint8).view(4, 8)
    cpu_raw = torch.zeros_like(gpu_raw)
    worker.gpu_kv_caches = {"attn": _FakeNpuTensorView(gpu_raw)}  # type: ignore[dict-item]
    worker.cpu_kv_caches = {"attn": cpu_raw}
    worker.block_size_scale = {"attn": 1}
    worker.load_stream = MagicMock()
    worker._load_events = []
    worker._load_hwm = -1
    worker._submitted_load_event_indices = set()

    recorded: list[tuple[list[int], list[int], list[int], int]] = []
    monkeypatch.setattr(worker_mod, "_get_swap_blocks_batch_op", lambda: _make_memmove_batch_op(recorded))

    fake_event = MagicMock()
    fake_event.query.return_value = True
    with (
        patch.object(worker_mod.torch.npu, "synchronize"),
        patch.object(worker_mod.torch.npu, "stream", side_effect=lambda s: nullcontext()),
        patch.object(worker_mod.torch.npu, "Event", return_value=fake_event),
    ):
        worker._submit_transfer([0, 1], [2, 3], event_idx=3, is_store=False, sync=False)
        assert 3 in worker._load_event_buffers
        assert worker._poll_load_events() == 3
        assert 3 not in worker._load_event_buffers


def test_batch_copy_plan_is_cached_across_transfers_and_invalidated_on_reregister(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolved/merged batch specs are cached across transfers and reset on register_kv_caches."""
    gpu_raw = torch.arange(4 * 8, dtype=torch.uint8).view(4, 8)
    cpu_raw = torch.zeros_like(gpu_raw)
    worker = PreemptOffloadWorker(SimpleNamespace(speculative_config=None), None, None)
    worker.gpu_kv_caches = {"attn": _FakeNpuTensorView(gpu_raw)}  # type: ignore[dict-item]
    worker.cpu_kv_caches = {"attn": cpu_raw}
    worker.block_size_scale = {"attn": 1}
    worker.store_stream = MagicMock()
    worker.load_stream = MagicMock()

    resolve_calls = 0
    real_resolve = worker_mod._resolve_batch_copy_spec

    def _counting_resolve(*args, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return real_resolve(*args, **kwargs)

    recorded: list[tuple[list[int], list[int], list[int], int]] = []
    monkeypatch.setattr(worker_mod, "_resolve_batch_copy_spec", _counting_resolve)
    monkeypatch.setattr(worker_mod, "_get_swap_blocks_batch_op", lambda: _make_memmove_batch_op(recorded))

    with (
        patch.object(worker_mod.torch.npu, "synchronize"),
        patch.object(worker_mod.torch.npu, "stream", side_effect=lambda s: nullcontext()),
        patch.object(worker_mod.torch.npu, "Event"),
    ):
        worker._submit_transfer([0, 1], [0, 1], event_idx=1, is_store=True, sync=True)
        worker._submit_transfer([2, 3], [2, 3], event_idx=2, is_store=True, sync=True)

    assert resolve_calls == 1
    assert worker._cached_batch_plan is not None

    # Re-registering caches must invalidate the cached plan.
    config = SimpleNamespace(
        num_blocks=4,
        kv_cache_tensors=[SimpleNamespace(size=gpu_raw.numel(), layers=["attn"])],
        kv_cache_groups=[],
    )
    worker.kv_cache_config = config
    zeros = torch.zeros

    def _unpinned_zeros(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return zeros(*args, **kwargs)

    with (
        patch.object(worker_mod.torch, "zeros", side_effect=_unpinned_zeros),
        patch.object(worker_mod.torch.npu, "Stream"),
        patch.object(worker_mod, "get_kv_cache_tensor_layers", side_effect=lambda t: t.layers),
    ):
        worker.register_kv_caches({"attn": gpu_raw})

    assert worker._cached_batch_plan is None
