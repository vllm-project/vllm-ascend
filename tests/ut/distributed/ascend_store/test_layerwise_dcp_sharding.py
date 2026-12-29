# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for DCP shard handling in the layerwise KV pool.

Covers the adaptations introduced for decode-context parallel:

- ``LayerwiseKVPoolWorker._is_layerwise_save_leader``: exactly one rank per
  (pcp, dcp, head_or_tp) group must save/allocate; the plain
  ``tp_rank % put_step`` dedup drops every non-zero DCP shard.
- ``GvaDataPlane.group_object_layout``: standalone PCP=1 DCP with
  ``put_step > 1`` packs all shards contiguously into one shared region,
  while stacked PCP+DCP allocates one shard per key at offset 0.
"""

import pytest

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes import GvaDataPlane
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

    @pytest.mark.parametrize("block_key", [False, True])
    @pytest.mark.parametrize(
        ("tp_size", "put_step", "pcp_size", "dcp_size"),
        [
            # TP=1 baseline: PCP=DCP
            (1, 1, 4, 4),
            # MLA (put_step == tp_size): DCP=PCP > TP, DCP=PCP*TP, DCP=PCP < TP
            (2, 2, 4, 4),
            (2, 2, 4, 8),
            (2, 2, 8, 8),
            (4, 4, 2, 2),
            (4, 4, 2, 8),
            # Sharded-head GQA (put_step == 1): every (head, shard) has 1 owner
            (2, 1, 4, 4),
            # Replicated-head GQA (1 < put_step < tp_size): 1 writer per (head, shard)
            (4, 2, 4, 4),
        ],
    )
    def test_stacked_dcp_elects_one_writer_per_shard(
        self, block_key: bool, tp_size: int, put_step: int, pcp_size: int, dcp_size: int
    ):
        writers: list[tuple[int, int]] = []
        tp_counts = [0] * tp_size
        for pcp_rank in range(pcp_size):
            for tp_rank in range(tp_size):
                dcp_shard = pcp_rank if dcp_size == pcp_size else pcp_rank * tp_size + tp_rank
                worker = _bare_worker(
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    put_step=put_step,
                    pcp_size=pcp_size,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_shard,
                    use_block_key_layerwise=block_key,
                )
                if worker._is_layerwise_save_leader():
                    writers.append((tp_rank // put_step, dcp_shard))
                    tp_counts[tp_rank] += 1
        expected = [
            (head_or_tp_rank, dcp_shard)
            for head_or_tp_rank in range(tp_size // put_step)
            for dcp_shard in range(dcp_size)
        ]
        assert sorted(writers) == sorted(expected)
        if dcp_size == pcp_size and pcp_size % put_step == 0:
            assert len(set(tp_counts)) == 1, f"unbalanced TP writers: {tp_counts}"


class TestGvaGroupObjectLayout:
    def _gva_plane(
        self, block_len: list[int], put_step: int, dcp_size: int, dcp_rank: int = 0, pcp_size: int = 1
    ) -> GvaDataPlane:
        worker = _bare_worker(
            group_block_len={0: block_len},
            page_size_bytes=4096,
            put_step=put_step,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )
        return GvaDataPlane(worker)

    def test_dcp1_unchanged(self):
        # Uniform 4 layers x 32KB -> plain per_layer * n_global.
        plane = self._gva_plane([32768] * 4, put_step=4, dcp_size=1)
        assert plane.group_object_layout(0) == (32768 * 4, 0)

    def test_put_step1_no_shard_inflation(self):
        # GQA/MHA: every rank owns a distinct region key -> no x cp_scale.
        plane = self._gva_plane([32768] * 4, put_step=1, dcp_size=8)
        assert plane.group_object_layout(0) == (32768 * 4, 0)

    def test_dcp2_shard_major_region(self):
        plane = self._gva_plane([32768] * 4, put_step=4, dcp_size=2, dcp_rank=1)
        assert plane.group_object_layout(0) == (256 * 1024, 128 * 1024)

    def test_nonuniform_layers_use_exact_shard_stride(self):
        block_len = [131072, 16384, 262144, 131072, 16384, 131072, 65534]
        total = sum(block_len)
        plane = self._gva_plane(block_len, put_step=8, dcp_size=8, dcp_rank=3)
        assert plane.group_object_layout(0) == (8 * total, 3 * total)

    @pytest.mark.parametrize(("put_step", "pcp_size", "dcp_size"), [(2, 4, 4), (2, 4, 8), (4, 2, 8)])
    def test_stacked_pcp_dcp_uses_single_shard_size(self, put_step: int, pcp_size: int, dcp_size: int):
        # Stacked PCP + DCP gives each shard its own key at offset 0.
        block_len = [32768] * 4
        plane = self._gva_plane(block_len, put_step=put_step, dcp_size=dcp_size, dcp_rank=1, pcp_size=pcp_size)
        assert plane.group_object_layout(0) == (sum(block_len), 0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
