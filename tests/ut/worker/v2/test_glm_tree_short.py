# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W16 routing checks without initializing an NPU."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.attention.tree_attention.dsa_layout import short_tree_possible
from vllm_ascend.worker.v2.model_states import tree_dsa


class TestShortTree(TestCase):
    def setUp(self):
        self.desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 32, 2, 16)
        self.other = BatchExecutionDescriptor(CUDAGraphMode.FULL, 64, 4, 16)
        self.batch = SimpleNamespace(
            is_dummy=False,
            num_reqs=2,
            num_draft_tokens=30,
            num_tokens_after_padding=32,
            num_scheduled_tokens=[16, 16],
            seq_lens_cpu_upper_bound=torch.tensor([129, 2047]),
            tree_target_graph_desc=self.desc,
        )
        self.plan = SimpleNamespace(ends=torch.empty(32, dtype=torch.int32))
        self.state = object.__new__(tree_dsa.AscendTreeDSAModelState)
        self.state._short_indices = None
        self.state._short_keys = {}
        self.state._short_replay = None
        self.state._short_enabled = True
        self.state._capturing_short = False
        self.state.max_num_reqs = 8
        self.manager = SimpleNamespace(
            _capture_descs={CUDAGraphMode.FULL: [self.other, self.desc]},
            _max_full_descs_to_capture=None,
        )

    def test_uses_every_upper_bound(self):
        for lengths, expected in [
            ([2046, 2047], True),
            ([2047, 2047, 0], True),
            ([2048, 17], False),
            ([129, 2049], False),
            ([1400, 16_368], False),
            ([129, 1], False),
            ([2046], False),
        ]:
            with self.subTest(lengths=lengths):
                self.batch.seq_lens_cpu_upper_bound = torch.tensor(lengths)
                self.assertEqual(short_tree_possible(self.batch), expected)
        self.batch.seq_lens_cpu_upper_bound = torch.tensor([128, 129])
        self.batch.is_dummy = True
        self.assertFalse(short_tree_possible(self.batch))
        self.batch.is_dummy = False
        self.batch.num_draft_tokens = 0
        self.assertFalse(short_tree_possible(self.batch))

    def test_disjoint_graph_keys_and_sampling(self):
        capture = self.state.capture_tree_index_graphs
        original = self.manager._capture_descs
        observed = []

        def visit():
            self.assertTrue(self.state._capturing_short)
            observed.extend(self.manager._capture_descs[CUDAGraphMode.FULL])

        self.manager._max_full_descs_to_capture = 1
        capture(self.manager, visit)
        self.assertFalse(observed)
        self.manager._max_full_descs_to_capture = None
        capture(self.manager, visit)
        self.assertEqual(len(set([*observed, self.desc, self.other])), 4)
        self.assertEqual([d.num_tokens for d in observed], [64, 32])
        self.assertIs(self.manager._capture_descs, original)
        self.assertFalse(self.state._capturing_short)
        self.assertEqual(self.state._short_keys[self.desc], observed[1])

    def test_cleanup_failed_capture(self):
        original = self.manager._capture_descs

        def abort():
            raise ValueError("test capture failure")

        with self.assertRaises(ValueError):
            self.state.capture_tree_index_graphs(self.manager, abort)
        self.assertIs(self.manager._capture_descs, original)
        self.assertFalse(self.state._capturing_short)
        self.assertFalse(self.state._short_keys)

    @patch.object(tree_dsa, "short_tree_topk_", side_effect=lambda out, plan: out)
    def test_short_then_boundary_and_back(self, _):
        build = self.state._short_indices_for_step
        select = self.state.select_tree_index_graph
        self.assertIsNone(build(self.batch, self.plan, True, False))
        self.state.capture_tree_index_graphs(self.manager, lambda: None)
        slots = build(self.batch, self.plan, True, False)
        self.assertEqual(slots.shape, (32, 1, 2048))
        self.assertIsInstance(select(self.desc), tree_dsa.ShortIndexGraph)
        self.assertIs(select(self.desc), self.desc)
        self.batch.seq_lens_cpu_upper_bound[1] = 2048
        self.assertIsNone(build(self.batch, self.plan, True, False))
        self.assertIs(select(self.desc), self.desc)
        self.batch.seq_lens_cpu_upper_bound[1] = 2047
        self.batch.num_tokens_after_padding = 1421
        self.batch.num_scheduled_tokens = [16, 1405]
        eager = build(self.batch, self.plan, False, False)
        self.assertNotEqual(slots.data_ptr(), eager.data_ptr())
        self.assertIs(select(self.desc), self.desc)
        self.batch.num_scheduled_tokens = [16, 16]
        self.batch.num_tokens_after_padding = 32
        self.assertEqual(slots.data_ptr(), build(self.batch, self.plan, True, False).data_ptr())
        with self.assertRaises(RuntimeError):
            select(self.other)
        self.assertIs(select(self.desc), self.desc)


def test_non_tree_w16_uses_only_the_original_target_graph():
    from vllm_ascend.worker.v2 import aclgraph_utils as graphs

    class OrdinaryState:
        attn_metadata = {}

        def select_tree_index_graph(self, desc):
            raise AssertionError("unexpected tree graph selection")

        def capture_tree_index_graphs(self, manager, capture_pass):
            raise AssertionError("unexpected extra graph capture")

    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 32, 2, 16)
    for options in ({}, {"dflash2_draft_lm_head": "head.safetensors"}):
        manager = graphs.ModelAclGraphManager.__new__(graphs.ModelAclGraphManager)
        manager.model_runner = SimpleNamespace(model_state=OrdinaryState())
        manager.vllm_config = SimpleNamespace(additional_config=options)
        manager._capture_descs = {CUDAGraphMode.FULL: [desc]}
        manager.update_stream = object()
        manager.graphs = {desc: SimpleNamespace(tasks=[])}
        manager.recovery_replayed_graphs = None
        with (
            patch.object(graphs.ModelCudaGraphManager, "_init_candidates") as init,
            patch.object(graphs.ModelCudaGraphManager, "capture") as capture,
            patch.object(graphs.ModelCudaGraphManager, "run_fullgraph") as replay,
            patch.object(graphs, "communicator_switch", return_value=nullcontext()),
        ):
            manager._init_candidates()
            manager.capture(torch.nn.Identity(), manager.model_runner.model_state, None, None, None, [], None)
            assert manager._capture_descs == {CUDAGraphMode.FULL: [desc]}
            assert manager.run_fullgraph(desc) is replay.return_value
            init.assert_called_once()
            capture.assert_called_once()
            replay.assert_called_once_with(desc)
