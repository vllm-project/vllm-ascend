# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for DCP shard handling in the layerwise KV pool.

Covers the adaptations introduced for decode-context parallel:

- ``LayerwiseKVPoolWorker._is_layerwise_save_leader``: exactly one rank per
  (pcp, dcp, head_or_tp) group must save/allocate; the plain
  ``tp_rank % put_step`` dedup drops every non-zero DCP shard.
- ``LayerwiseKVPoolWorker._global_group_alloc_size``: with DCP>1 and put_step>1
  the shared region holds exactly one complete group payload per rank.
"""

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker


def _bare_worker(**attrs) -> LayerwiseKVPoolWorker:
    """Construct a LayerwiseKVPoolWorker without running __init__."""
    attrs.setdefault("pcp_size", 1)
    attrs.setdefault("use_block_key_layerwise", False)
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

    def test_stacked_dcp_election_is_specific_to_block_keys(self):
        worker = _bare_worker(tp_rank=1, tp_size=2, put_step=2, pcp_size=4, dcp_size=4, dcp_rank=2)
        # The original GVA election falls back to this rank when there is no matching TP peer.
        assert worker._is_layerwise_save_leader() is True

        worker.use_block_key_layerwise = True
        # Mooncake elects TP rank 0 for DCP shard 2.
        assert worker._is_layerwise_save_leader() is False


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
        worker = self._sized_worker([32768] * 4, put_step=4, dcp_size=1)
        assert worker._global_group_alloc_size(0) == 32768 * 4

    def test_put_step1_no_shard_inflation(self):
        # GQA/MHA: every rank owns a distinct region key -> no x cp_scale.
        worker = self._sized_worker([32768] * 4, put_step=1, dcp_size=8)
        assert worker._global_group_alloc_size(0) == 32768 * 4

    def test_dcp2_shard_major_region(self):
        worker = self._sized_worker([32768] * 4, put_step=4, dcp_size=2)
        assert worker._global_group_alloc_size(0) == 2 * 128 * 1024

    def test_nonuniform_layers_pack_complete_shards(self):
        # GLM-5.2 with 128-token BF16 blocks. Averaging across 78 layers
        # would lose 12 bytes per shard, overlapping the next rank's data.
        block_len = [131072, 16384] * 78 + [32768] * 21
        worker = self._sized_worker(block_len, put_step=8, dcp_size=8)
        worker.group_num_layers = {0: 78}
        worker.num_layers = worker.total_layers = 78
        assert worker._global_group_alloc_size(0) == 8 * 12_189_696


if __name__ == "__main__":
    raise SystemExit(__import__("pytest").main([__file__, "-v"]))
