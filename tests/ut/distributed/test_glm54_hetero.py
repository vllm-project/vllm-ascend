# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from vllm.distributed import parallel_state as upstream

from vllm_ascend.ascend_config import FinegrainedTPConfig
from vllm_ascend.distributed import parallel_state as ascend


@contextmanager
def worker(tp, rank, fail_at=None):
    config = SimpleNamespace(
        data_parallel_size=1,
        tensor_parallel_size=tp,
        prefill_context_parallel_size=1,
        pipeline_parallel_size=4,
        world_size=4 * tp,
        use_all2all=False,
    )
    options = SimpleNamespace(
        kvpp_config=SimpleNamespace(size=1), pd_tp_ratio=1, pd_head_ratio=1, finegrained_tp_config=FinegrainedTPConfig()
    )
    groups = {}
    world = SimpleNamespace(local_rank=rank, device_group=object())

    def create(layout, local_rank, backend, *, group_name, use_all2all=False):
        if group_name == fail_at:
            raise RuntimeError(f"failed to create {group_name}")
        # A rank must belong to exactly one subgroup at each construction.
        (ranks,) = (row for row in layout if rank in row)
        groups[group_name] = SimpleNamespace(
            world_size=len(ranks),
            ranks=ranks,
            rank_in_group=ranks.index(rank),
            group_ranks=layout,
            use_all2all=use_all2all,
            destroy=Mock(),
        )
        return groups[group_name]

    with (
        patch.multiple(upstream, _PCP=Mock(), _EP=Mock(), _PP=Mock(), _TP=Mock()),
        patch.multiple(ascend, _MC2=None, _P_TP=None, _KVPP=None),
        patch.object(ascend, "get_world_group", return_value=world),
        patch.object(ascend, "get_ascend_config", return_value=options),
        patch.object(ascend, "init_model_parallel_group", side_effect=create),
        patch.object(ascend.torch.distributed, "is_initialized", return_value=True),
        patch.object(ascend.torch.distributed, "get_world_size", return_value=config.world_size),
        patch.object(ascend.torch.distributed, "get_backend", return_value="hccl"),
    ):
        yield config, groups


class TestMergedPipelineStages(unittest.TestCase):
    def test_all_ranks_agree_on_group_order_and_expert_ownership(self):
        for tp in (1, 4):
            first_layout = None
            for rank in range(4 * tp):
                with self.subTest(tp=tp, rank=rank), worker(tp, rank) as (config, groups):
                    old_pcp, old_ep = upstream.get_pcp_group(), upstream.get_ep_group()
                    pp, tensor = upstream.get_pp_group(), upstream.get_tp_group()
                    ascend.init_ascend_model_parallel(config, merge_middle_stages=True)
                    layout = [(name, group.group_ranks) for name, group in groups.items()]
                    if first_layout is None:
                        first_layout = layout
                    self.assertEqual(layout, first_layout)

                    stage, lane = divmod(rank, tp)
                    middle = stage in (1, 2)
                    pcp, ep, mc2 = upstream.get_pcp_group(), upstream.get_ep_group(), ascend.get_mc2_group()
                    self.assertEqual(pcp.ranks, [tp + lane, 2 * tp + lane] if middle else [rank])
                    self.assertEqual(config.prefill_context_parallel_size, 2 if middle else 1)
                    self.assertEqual(ep.world_size, tp * pcp.world_size)
                    self.assertEqual(ep.rank_in_group, pcp.rank_in_group * tp + lane)
                    self.assertEqual(ep.use_all2all, middle)
                    self.assertEqual(mc2.ranks, ep.ranks)
                    self.assertIsNot(mc2, ep)
                    self.assertIs(upstream.get_pp_group(), pp)
                    self.assertIs(upstream.get_tp_group(), tensor)
                    self.assertEqual(config.world_size, 4 * tp)
                    old_pcp.destroy.assert_called_once()
                    old_ep.destroy.assert_called_once()

                    # Re-entry must not rebuild collectives from the worker's
                    # now-local PCP width. Upstream still owns PCP and EP.
                    ascend.init_ascend_model_parallel(config, merge_middle_stages=True)
                    self.assertIs(ascend.get_mc2_group(), mc2)
                    ascend.destroy_ascend_model_parallel()
                    mc2.destroy.assert_called_once()
                    for group in (pcp, ep, pp, tensor):
                        group.destroy.assert_not_called()

    def test_failed_initialization_retains_physical_topology(self):
        for fail_at in ("ep", "mc2"):
            with self.subTest(fail_at=fail_at), worker(4, 5, fail_at) as (config, groups):
                old_pcp, old_ep = upstream.get_pcp_group(), upstream.get_ep_group()
                with self.assertRaisesRegex(RuntimeError, f"failed to create {fail_at}"):
                    ascend.init_ascend_model_parallel(config, merge_middle_stages=True)
                self.assertIs(upstream.get_pcp_group(), old_pcp)
                self.assertIs(upstream.get_ep_group(), old_ep)
                old_pcp.destroy.assert_not_called()
                old_ep.destroy.assert_not_called()
                self.assertEqual(config.prefill_context_parallel_size, 1)
                self.assertFalse(ascend.model_parallel_initialized())
                for group in groups.values():
                    group.destroy.assert_called_once()
