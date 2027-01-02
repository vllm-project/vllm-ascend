# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.attention import flash_attention_v3 as fa3_mod


def _make_builder(spec):
    builder = object.__new__(fa3_mod.AscendFlashAttentionMetadataBuilder)
    builder.device = torch.device("cpu")
    builder.block_size = 16
    builder.max_num_reqs = 8
    builder.capture_sizes = {8}
    builder.capture_query_len = 8
    builder.reorder_batch_threshold = None
    builder.scheduler_specs = {spec}
    builder.scheduler_buffers = {}
    builder._scheduler_stamps = {}
    return builder


def _make_common(qsl, seq_lens, block_tables, *, seq_lens_cpu=None, num_input_tokens=8, causal=True):
    return SimpleNamespace(
        num_reqs=seq_lens.shape[0],
        query_start_loc_cpu=qsl.cpu(),
        query_start_loc=qsl,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.cpu() if seq_lens_cpu is None else seq_lens_cpu,
        block_table_tensor=block_tables,
        num_actual_tokens=int(qsl[-1].item()),
        num_input_tokens=num_input_tokens,
        max_query_len=8,
        causal=causal,
        pcp_partitioned=False,
        slot_mapping=torch.zeros(int(qsl[-1].item()), dtype=torch.int32),
    )


def test_fa3_tiling_cache_reuse_invalidation_and_capture_bypass():
    fa3_mod.AscendFlashAttentionMetadataBuilder.clear_tiling_cache()
    spec = (16, 2, 128, torch.bfloat16, 0.1, 0.0, (-1, -1))
    b1 = _make_builder(spec)
    b2 = _make_builder(spec)

    qsl = torch.tensor([0, 8], dtype=torch.int32)
    seq_lens = torch.tensor([32], dtype=torch.int32)
    seq_lens_cpu = seq_lens.clone()
    block_tables = torch.zeros((1, 4), dtype=torch.int32)
    common = _make_common(qsl, seq_lens, block_tables, seq_lens_cpu=seq_lens_cpu)

    calls = 0

    def fake_get_scheduler_metadata(**kwargs):
        nonlocal calls
        calls += 1
        return torch.tensor([calls, 1, 2, 3], dtype=torch.int32)

    mock_npu = SimpleNamespace(is_current_stream_capturing=lambda: False)
    with (
        patch.object(fa3_mod, "get_scheduler_metadata", side_effect=fake_get_scheduler_metadata),
        patch.object(torch, "npu", mock_npu, create=True),
    ):
        # First build computes tiling once.
        b1.build(0, common)
        assert calls == 1
        # Repeating on the same builder and across another builder reuses tiling.
        b1.build(0, common)
        b2.build(0, common)
        assert calls == 1

        # Changing CPU sequence lengths invalidates the cache even when the
        # device tensor's data_ptr() and _version are unchanged.
        seq_lens_cpu.add_(1)
        b1.build(0, common)
        assert calls == 2

        # Missing CPU lengths bypass the cache safely.
        common_no_cpu = SimpleNamespace(**{**common.__dict__, "seq_lens_cpu": None})
        b1.build(0, common_no_cpu)
        assert calls == 3
        b1.build(0, common_no_cpu)
        assert calls == 4

        # Stream capture explicitly bypasses the cache.
        mock_npu.is_current_stream_capturing = lambda: True
        b1.build(0, common)
        assert calls == 5


def test_fa3_tiling_cache_lru_eviction_and_clear():
    cls = fa3_mod.AscendFlashAttentionMetadataBuilder
    cls.clear_tiling_cache()
    spec = (16, 2, 128, torch.bfloat16, 0.1, 0.0, (-1, -1))
    builder = _make_builder(spec)

    qsl = torch.tensor([0, 8], dtype=torch.int32)
    block_tables = torch.zeros((1, 4), dtype=torch.int32)
    c1 = _make_common(qsl, torch.tensor([16], dtype=torch.int32), block_tables)
    c2 = _make_common(qsl, torch.tensor([32], dtype=torch.int32), block_tables)
    c3 = _make_common(qsl, torch.tensor([48], dtype=torch.int32), block_tables)

    calls = 0

    def fake_get_scheduler_metadata(**kwargs):
        nonlocal calls
        calls += 1
        return torch.tensor([calls, 1, 2, 3], dtype=torch.int32)

    mock_npu = SimpleNamespace(is_current_stream_capturing=lambda: False)
    orig_max = cls._tiling_cache_max_size
    cls._tiling_cache_max_size = 2
    try:
        with (
            patch.object(fa3_mod, "get_scheduler_metadata", side_effect=fake_get_scheduler_metadata),
            patch.object(torch, "npu", mock_npu, create=True),
        ):
            builder.build(0, c1)
            builder.build(0, c2)
            assert calls == 2
            assert len(cls._tiling_cache) == 2

            # Touch c1 so c2 becomes the least recently used entry.
            builder.build(0, c1)
            assert calls == 2

            # Inserting c3 must evict c2, not c1.
            builder.build(0, c3)
            assert calls == 3
            assert len(cls._tiling_cache) == 2

            # c1 still hits; c2 misses and recomputes.
            builder.build(0, c1)
            assert calls == 3
            builder.build(0, c2)
            assert calls == 4

            cls.clear_tiling_cache()
            assert len(cls._tiling_cache) == 0
    finally:
        cls._tiling_cache_max_size = orig_max
        cls.clear_tiling_cache()
