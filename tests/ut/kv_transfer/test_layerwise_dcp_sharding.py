# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for DCP shard handling in the layerwise KV pool.

Covers layerwise save ownership and the shared GVA region layout:

- ``LayerwiseKVPoolWorker._is_layerwise_save_leader``: exactly one rank per
  (pcp, dcp, head_or_tp) group must save/allocate; the plain
  ``tp_rank % put_step`` dedup drops every non-zero DCP shard.
- A shared GVA region must cover all shards with a hugepage-aligned stride,
  including when MLA uses a single TP rank and DCP spans PCP ranks.
"""

from types import SimpleNamespace

import numpy as np

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker

GVA_ALIGN = 2 * 1024 * 1024


def _bare_worker(**attrs) -> LayerwiseKVPoolWorker:
    """Construct a LayerwiseKVPoolWorker without running __init__."""
    worker = object.__new__(LayerwiseKVPoolWorker)
    for key, value in attrs.items():
        setattr(worker, key, value)
    return worker


class TestSaveLeader:
    def _mla_worker(self, tp_rank: int, dcp_size: int = 2) -> LayerwiseKVPoolWorker:
        # MLA: num_kv_head=1 < tp -> put_step == tp_size, head_or_tp_rank 0.
        return _bare_worker(
            tp_rank=tp_rank,
            tp_size=4,
            put_step=4,
            dcp_size=dcp_size,
            dcp_rank=tp_rank % dcp_size,
        )

    def test_dcp1_keeps_put_step_semantics(self):
        worker = _bare_worker(tp_rank=2, put_step=4, dcp_size=1, dcp_rank=0)
        assert worker._is_layerwise_save_leader() is False
        worker = _bare_worker(tp_rank=0, put_step=4, dcp_size=1, dcp_rank=0)
        assert worker._is_layerwise_save_leader() is True

    def test_mla_tp4_dcp2_leaders_are_shard_minima(self):
        # ranks: 0(d0) 1(d1) 2(d0) 3(d1); head=0 for all (put_step=4).
        # Shard 0 peers {0,2} -> leader 0; shard 1 peers {1,3} -> leader 1.
        leaders = [r for r in range(4) if self._mla_worker(r)._is_layerwise_save_leader()]
        assert leaders == [0, 1]

    def test_gqa_put_step1_all_ranks_lead(self):
        # GQA: put_step==1 -> every (dcp, head) combo is a singleton group.
        worker = _bare_worker(tp_rank=3, tp_size=4, put_step=1, dcp_size=2, dcp_rank=1)
        assert worker._is_layerwise_save_leader() is True

    def test_gqa_tp4_dcp2_put_step2(self):
        # heads: r0,r1 -> h0; r2,r3 -> h1. dcp: r0,d0 r1,d1 r2,d0 r3,d1.
        # (d0,h0)={0}, (d1,h0)={1}, (d0,h1)={2}, (d1,h1)={3}: all lead.
        for r in range(4):
            worker = _bare_worker(tp_rank=r, tp_size=4, put_step=2, dcp_size=2, dcp_rank=r % 2)
            assert worker._is_layerwise_save_leader() is True, f"rank {r}"


class TestGlobalGroupAllocSize:
    def _sized_worker(self, block_len: list[int], put_step: int, dcp_size: int) -> LayerwiseKVPoolWorker:
        return _bare_worker(
            group_block_len={0: block_len},
            group_num_layers={0: len(block_len)},
            num_layers=len(block_len),
            total_layers=len(block_len),
            page_size_bytes=4096,
            put_step=put_step,
            pcp_size=1,
            dcp_size=dcp_size,
        )

    def test_dcp1_unchanged(self):
        # Uniform 4 layers x 32KB -> plain per_layer * n_global.
        worker = self._sized_worker([32768] * 4, put_step=4, dcp_size=1)
        assert worker._global_group_alloc_size(0) == 32768 * 4

    def test_put_step1_no_shard_inflation(self):
        # GQA/MHA: every rank owns a distinct region key -> no x cp_scale.
        worker = self._sized_worker([32768] * 4, put_step=1, dcp_size=8)
        assert worker._global_group_alloc_size(0) == 32768 * 4

    def test_dcp2_shard_major_region(self):
        worker = self._sized_worker([32768] * 4, put_step=4, dcp_size=2)
        # sum=128KB -> stride aligned to 2MB; region = stride * cp_scale.
        expected = GVA_ALIGN * 2
        assert worker._global_group_alloc_size(0) == expected

    def test_nonuniform_layers_align_stride(self):
        # Hybrid DSA layout with an odd-sized trailing entry: the group byte
        # total is not 16B-aligned, so a raw sum-based shard stride would
        # produce misaligned GVA addresses on non-zero shards.
        block_len = [131072, 16384, 262144, 131072, 16384, 131072, 65534]
        total = sum(block_len)
        assert total % 16 != 0, "test premise: unaligned group total"
        worker = self._sized_worker(block_len, put_step=8, dcp_size=8)
        region = worker._global_group_alloc_size(0)
        stride = region // 8
        assert stride % GVA_ALIGN == 0, "shard stride must be GVA-aligned"
        assert stride >= total, "aligned stride must still cover the shard"


def test_mla_tp1_pcp8_dcp8_packs_all_shards_in_one_memcache_region():
    dcp_size = 8
    block_lengths = [131072, 65534]
    assert sum(block_lengths) <= GVA_ALIGN
    parallel_config = SimpleNamespace(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=dcp_size,
        decode_context_parallel_size=dcp_size,
    )
    keys = MemcacheBackend.bind_layerwise_keys(
        vllm_config=SimpleNamespace(parallel_config=parallel_config),
        kv_cache_config=None,
        model_name="mla",
        use_hybrid=False,
        grouped_block_size=[128],
    )
    block_hash = "deadbeef"
    token_database = SimpleNamespace(
        group_block_len={0: block_lengths},
        group_kv_caches_base_addr={0: [1_000_000, 2_000_000]},
        group_block_stride={},
        group_layer_cache_entry_offsets={},
    )
    full_keys = []
    offsets = []
    gva_base = 512 * GVA_ALIGN
    for rank in range(dcp_size):
        worker = _bare_worker(
            use_mla=True,
            tp_size=1,
            tp_rank=0,
            pcp_size=dcp_size,
            pcp_rank=rank,
            dcp_size=dcp_size,
            dcp_rank=rank,
            put_step=1,
            pp_rank=0,
            pp_size=1,
            num_kv_cache_groups=1,
            num_layers=len(block_lengths),
            total_layers=len(block_lengths),
            group_num_layers={0: len(block_lengths)},
            group_block_len={0: block_lengths},
            use_block_key_layerwise=False,
            kv_role="kv_both",
            save_decode_cache=False,
            sharded_mamba_group_ids=set(),
            layerwise_keys=keys,
            metadata=[SimpleNamespace(head_or_tp_rank=0)],
            token_database=token_database,
        )
        full_keys.append(worker._make_layerwise_full_key(0, block_hash))
        assert worker._is_layerwise_save_owner()
        builder = worker._build_group_layer_builders()[0]
        assert builder.page_size_bytes == GVA_ALIGN * dcp_size
        offsets.append(builder.layer_byte_offset)
        expected_gva = gva_base + rank * GVA_ALIGN
        for layer, block_length in enumerate(block_lengths):
            _, sizes, gvas = builder._build_transfer_arrays(np.array([0]), np.array([gva_base]), layer)
            assert gvas.tolist() == [expected_gva]
            assert sizes.tolist() == [block_length]
            expected_gva += block_length
        assert expected_gva <= gva_base + builder.page_size_bytes

    assert set(full_keys) == set(keys.make_hit_check_keys(0, block_hash, num_ranks=1))
    assert len(set(full_keys)) == 1
    assert offsets == [rank * GVA_ALIGN for rank in range(dcp_size)]


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
