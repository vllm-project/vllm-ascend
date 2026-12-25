# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for Ascend 950 HiSparse fused ResolvePlan guards and state sync."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.hisparse import resolve_plan as resolve_plan_mod
from vllm_ascend.hisparse.resolve_plan import ResolvePlan, _get_shared_exchange, supports_resolve_plan


def _make_config(*, pcp=1, dcp=1, dbo=False, block_size=128, dtype=torch.bfloat16, max_model_len=131072):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            enable_dbo=dbo,
        ),
        cache_config=SimpleNamespace(block_size=block_size),
        model_config=SimpleNamespace(dtype=dtype, max_model_len=max_model_len),
    )


def _make_runtime(*, max_union_rows=8192, stride=8192):
    return SimpleNamespace(max_union_rows=max_union_rows, region_stride=stride, hot_buffer_stride=stride)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_supports_resolve_plan_accepts_model_dtypes_and_checks_bounds(monkeypatch, dtype):
    import vllm_ascend.device.device_config as dev_cfg
    import vllm_ascend.hisparse.ascend_hisparse_cache_handle as handle_mod

    monkeypatch.setattr(dev_cfg, "is_950", lambda: True)
    monkeypatch.setattr(handle_mod, "get_hot_stride", lambda rt: rt.region_stride)

    assert supports_resolve_plan(_make_runtime(), _make_config(dtype=dtype), 2048)
    assert supports_resolve_plan(_make_runtime(stride=10240, max_union_rows=8192), _make_config(dtype=dtype), 2048)
    assert not supports_resolve_plan(_make_runtime(), _make_config(dbo=True), 2048)
    assert not supports_resolve_plan(_make_runtime(), _make_config(block_size=64), 2048)
    assert not supports_resolve_plan(_make_runtime(), _make_config(pcp=2), 2048)
    assert not supports_resolve_plan(_make_runtime(), _make_config(max_model_len=(1 << 20) + 1), 2048)
    assert not supports_resolve_plan(_make_runtime(stride=9216, max_union_rows=8192), _make_config(), 2048)
    assert not supports_resolve_plan(_make_runtime(stride=18432, max_union_rows=8192), _make_config(), 2048)
    assert not supports_resolve_plan(_make_runtime(), _make_config(), 1024)


def test_shared_exchange_buffer_reused_across_groups():
    device = torch.device("cpu")
    resolve_plan_mod._SHARED_EXCHANGE_BUFFERS.pop(device, None)
    buf1 = _get_shared_exchange(device, requests=8, vector_cores=64)
    buf2 = _get_shared_exchange(device, requests=8, vector_cores=64)
    assert buf1.data_ptr() == buf2.data_ptr()
    buf3 = _get_shared_exchange(device, requests=256, vector_cores=64)
    assert buf3.numel() > buf1.numel()
    assert _get_shared_exchange(device, requests=16, vector_cores=64).data_ptr() == buf3.data_ptr()
    resolve_plan_mod._SHARED_EXCHANGE_BUFFERS.pop(device, None)


def test_can_resolve_gracefully_rejects_unsupported_runtime_inputs():
    planner = object.__new__(ResolvePlan)
    planner.cached_tokens = torch.full((4, 4096), -1, dtype=torch.int32)
    planner.vector_cores = 64
    planner.peer_summaries = torch.empty(1, dtype=torch.int32)
    planner.resolve_op = lambda *_: None

    qsl = torch.tensor([0, 2, 4], dtype=torch.int32)
    seq_lens = torch.tensor([512, 512], dtype=torch.int32)
    slots = torch.tensor([128, 129, 256, 257], dtype=torch.int32)
    base_args = {
        "global_indices": torch.zeros((4, 2048), dtype=torch.int32),
        "valid_counts": None,
        "source_block_size": 128,
        "resident_block_size": 128,
        "host_cache": torch.empty((256, 16), dtype=torch.uint8),
        "hot_cache": torch.empty((64, 128, 16), dtype=torch.uint8),
        "attention_block_stride": 128,
        "max_union_rows": 4096,
        "source_block_table": torch.ones((2, 8), dtype=torch.int32),
        "resident_block_table": torch.zeros((4, 8), dtype=torch.int32),
        "request_state_indices": torch.tensor([0, 1], dtype=torch.int32),
        "request_ids": torch.tensor([0, 0, 1, 1], dtype=torch.int32),
        "num_valid_rows": torch.tensor([4], dtype=torch.int32),
        "hot_block_table": torch.ones((2, 32), dtype=torch.int32),
        "device_global_indices": torch.full((4, 4096), -1, dtype=torch.int32),
        "lru_slots": torch.zeros((4, 4096), dtype=torch.int16),
        "hot_indices": torch.full((4, 2048), -1, dtype=torch.int32),
        "attention_indices": torch.full((4, 2048), -1, dtype=torch.int32),
        "swap_host_physical_rows": None,
        "swap_device_physical_rows": None,
        "swap_counts": None,
        "stats": torch.zeros(2, dtype=torch.int64),
        "overlap_plan": None,
    }
    assert planner.can_resolve(base_args, qsl, seq_lens, slots)
    assert planner.can_resolve(base_args, qsl, seq_lens, slots.to(torch.int64))

    assert not planner.can_resolve(base_args, qsl.to(torch.int64), seq_lens, slots)
    assert not planner.can_resolve(base_args, qsl, seq_lens.unsqueeze(0), slots)
    assert not planner.can_resolve(base_args, qsl, seq_lens.to(torch.int64), slots)
    assert not planner.can_resolve(base_args, qsl, seq_lens, slots.unsqueeze(0))
    assert not planner.can_resolve(base_args, qsl, seq_lens, slots.to(torch.float32))
    assert not planner.can_resolve(
        {**base_args, "valid_counts": torch.ones(4, dtype=torch.int32)}, qsl, seq_lens, slots
    )
    assert not planner.can_resolve({**base_args, "source_block_size": 64}, qsl, seq_lens, slots)
    assert not planner.can_resolve({**base_args, "resident_block_size": 64}, qsl, seq_lens, slots)
    assert not planner.can_resolve(
        {**base_args, "hot_cache": torch.empty((64, 64, 16), dtype=torch.uint8)}, qsl, seq_lens, slots
    )
    assert not planner.can_resolve(
        {**base_args, "swap_counts": torch.zeros(4, dtype=torch.int32)}, qsl, seq_lens, slots
    )
    assert not planner.can_resolve(base_args, qsl, seq_lens, None)


def test_sync_after_fallback_reconstructs_cached_tokens_and_duplicate_pages():
    planner = object.__new__(ResolvePlan)
    planner.resolve_op = None
    planner.cached_tokens = torch.full((4, 16), -1, dtype=torch.int32)
    planner.has_fused_state = False
    planner.cached_tokens[0, 0] = 999
    planner.cached_tokens[0, 1] = 133  # Logical page 1 * 128 + 5 -> physical block 7, offset 5 (tag 901).
    planner.cached_tokens[2, 3] = 777

    states = torch.tensor([-1, 0, 1, -1], dtype=torch.int32)
    source = torch.tensor(
        [
            [99, 99, 99, 99],
            [7, 7, 25, 40],  # Duplicate physical block 7 at logical pages 0 and 1!
            [50, 12, 33, 0],
            [10, 25, 0, 40],
        ],
        dtype=torch.int32,
    )
    dgi = torch.full((4, 16), -1, dtype=torch.int32)
    dgi[0, 0] = 25 * 128 + 17  # logical page 2 * 128 + 17 = 273
    dgi[0, 1] = 7 * 128 + 5  # tag 901: existing valid cached token 133 (page 1 -> blk 7) must be preserved!
    dgi[0, 2] = 7 * 128 + 5  # tag 901 with cur_tok == -1: resolves to first matching page 0 -> token 5!
    dgi[0, 5] = 40 * 128 + 127  # logical page 3 * 128 + 127 = 511
    dgi[0, 7] = 99 * 128 + 3  # unmapped/recycled block -> -1
    dgi[1, 2] = 33 * 128 + 5  # logical page 2 * 128 + 5 = 261

    sync_args = {
        "device_global_indices": dgi,
        "request_state_indices": states,
        "source_block_table": source,
        "source_block_size": 128,
    }
    # Before any fused Decode step runs (`has_fused_state=False`), fallback sync is a zero-cost no-op.
    planner.sync_after_fallback(sync_args)
    assert int(planner.cached_tokens[0, 0]) == 999

    planner.has_fused_state = True
    planner.sync_after_fallback(sync_args)
    assert int(planner.cached_tokens[0, 0]) == 273
    assert int(planner.cached_tokens[0, 1]) == 133
    assert int(planner.cached_tokens[0, 2]) == 5
    assert int(planner.cached_tokens[0, 5]) == 511
    assert int(planner.cached_tokens[0, 7]) == -1
    assert int(planner.cached_tokens[1, 2]) == 261
    assert int(planner.cached_tokens[2, 3]) == 777


def test_bind_shared_dgi_shares_cached_tokens_across_kv_sharing_groups():
    dgi = torch.full((4, 4096), -1, dtype=torch.int32)
    owner = object.__new__(ResolvePlan)
    owner.cached_tokens = torch.full((4, 4096), -1, dtype=torch.int32)
    owner.has_fused_state = False

    sharer = object.__new__(ResolvePlan)
    sharer.cached_tokens = torch.full((4, 4096), -1, dtype=torch.int32)
    sharer.has_fused_state = False

    owner.bind_shared_dgi(dgi)
    sharer.bind_shared_dgi(dgi)
    assert sharer.cached_tokens.data_ptr() == owner.cached_tokens.data_ptr()
    owner.has_fused_state = True
    owner.cached_tokens[0, 10] = 42
    assert sharer.has_fused_state is True
    assert int(sharer.cached_tokens[0, 10]) == 42
