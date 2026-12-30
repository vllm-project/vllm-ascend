# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse tree graph and indexer routing checks without initializing an NPU."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.glm_tree_utils import make_index_plan
from vllm_ascend.attention.indexer import QLIMetadataConfig
from vllm_ascend.attention.tree_attention.dsa_layout import short_tree_possible
from vllm_ascend.worker.v2.model_states import tree_dsa


class TestShortTree(TestCase):
    def setUp(self):
        self._setup_width(16)

    def _setup_width(self, width):
        self.desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, 2 * width, 2, width)
        self.other = BatchExecutionDescriptor(CUDAGraphMode.FULL, 4 * width, 4, width)
        self.batch = SimpleNamespace(
            is_dummy=False,
            num_reqs=2,
            num_draft_tokens=2 * (width - 1),
            num_tokens_after_padding=2 * width,
            num_scheduled_tokens=[width, width],
            seq_lens_cpu_upper_bound=torch.tensor([129, 2047]),
            tree_target_graph_desc=self.desc,
        )
        self.plan = SimpleNamespace(ends=torch.empty(2 * width, dtype=torch.int32))
        self.state = object.__new__(tree_dsa.AscendTreeDSAModelState)
        self.state._short_indices = None
        self.state._short_keys = {}
        self.state._short_replay = None
        self.state._short_enabled = True
        self.state._capturing_short = False
        self.state.max_num_reqs = 8
        self.state._tree_width = width
        self.state._max_index_rows = 8 * width
        self.state.device = torch.device("cpu")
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
            ([129, 1 << 20], False),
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
        for width in (4, 8, 16, 32, 64):
            with self.subTest(width=width):
                self._setup_width(width)
                build = self.state._short_indices_for_step
                select = self.state.select_tree_index_graph
                self.assertIsNone(build(self.batch, self.plan, True, False))
                self.state.capture_tree_index_graphs(self.manager, lambda: None)
                slots = build(self.batch, self.plan, True, False)
                self.assertEqual(slots.shape, (2 * width, 1, 2048))
                self.assertIsInstance(select(self.desc), tree_dsa.ShortIndexGraph)
                self.assertIs(select(self.desc), self.desc)
                self.batch.seq_lens_cpu_upper_bound[1] = 2048
                self.assertIsNone(build(self.batch, self.plan, True, False))
                self.assertIs(select(self.desc), self.desc)
                self.batch.seq_lens_cpu_upper_bound[1] = 2047
                self.batch.num_tokens_after_padding = width + 1405
                self.batch.num_scheduled_tokens = [width, 1405]
                eager = build(self.batch, self.plan, False, False)
                self.assertNotEqual(slots.data_ptr(), eager.data_ptr())
                self.assertIs(select(self.desc), self.desc)
                self.batch.num_scheduled_tokens = [width, width]
                self.batch.num_tokens_after_padding = 2 * width
                self.assertEqual(slots.data_ptr(), build(self.batch, self.plan, True, False).data_ptr())
                with self.assertRaises(RuntimeError):
                    select(self.other)
                self.assertIs(select(self.desc), self.desc)

    def test_full_w64_layout_keeps_every_verification_row(self):
        self._setup_width(64)
        self.batch.num_reqs = 8
        self.batch.num_tokens_after_padding = 512
        self.batch.num_scheduled_tokens = [64] * 8
        self.batch.is_prefilling_np = [False] * 8
        self.state._uniform_rows = {}

        rows = self.state._rows(self.batch, stable=True, for_capture=False)
        self.assertEqual(rows.shape, (512, 4))
        self.assertEqual(rows[-1].tolist(), [7, 63, 512, 64])
        capture = self.state._rows(self.batch, stable=True, for_capture=True)
        self.assertEqual(capture[-1].tolist(), [0, -1, 512, 1])

        self.batch.num_tokens_after_padding = 8192
        self.batch.is_dummy = True
        self.assertIsNone(self.state._rows(self.batch, stable=False, for_capture=False))

    def test_eager_page_table_reshapes_keep_full_graph_addresses(self):
        self._setup_width(64)
        self.state._plans = {}
        self.state._qli_buffers = {}
        self.state._mla_tables = {}
        self.state._uniform_rows = {}
        self.state._short_enabled = False
        self.state.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="fp8"))
        pages = torch.arange(1, 8193, dtype=torch.int32).view(1, -1)
        qli_config = QLIMetadataConfig(1, 128, 1)
        indexer = Mock(
            spec=tree_dsa.AscendSFAIndexerMetadata,
            block_size=128,
            qli_inputs=SimpleNamespace(config=qli_config),
            seq_lens=torch.tensor([1 << 20], dtype=torch.int32),
            block_table=pages,
            pcp_partitioned=False,
        )
        mla = Mock(spec=tree_dsa.AscendSFAMetadata, block_size=128, block_table=pages, pcp_partitioned=False)
        visibility = torch.eye(63, dtype=torch.bool).unsqueeze(0)

        def fill(rows, visibility, seq_lens, table, first_page, plan):
            new_plan = make_index_plan(rows, visibility, seq_lens, table, first_page)
            if plan is None:
                return new_plan
            plan.refresh(new_plan)
            return plan

        def prepare(width, mode, *, capture=False):
            batch = SimpleNamespace(
                is_dummy=capture,
                num_reqs=1,
                num_draft_tokens=width - 1,
                num_tokens_after_padding=width,
                num_scheduled_tokens=(width,),
                is_prefilling_np=(False,),
                spec_tree_visibility=None if capture else visibility,
            )
            result = self.state.prepare_attn(
                batch, mode, None, None, [], SimpleNamespace(num_blocks=8193), for_capture=capture
            )
            return result["indexer"].topk_selector, result["mla"].tree_sfa_rows

        with (
            patch.object(tree_dsa.AscendModelState, "prepare_attn", return_value={"indexer": indexer, "mla": mla}),
            patch.object(tree_dsa, "fill_index_plan", side_effect=fill),
            patch.object(
                tree_dsa.DeviceOperator, "get_indexer_metadata_op", return_value=lambda **kw: kw["seqused_k"].clone()
            ),
        ):
            # FULL graph capture passes NONE to prepare_attn, then real replay passes FULL.
            captured, captured_mla = prepare(64, CUDAGraphMode.NONE, capture=True)
            captured.block_table.fill_(17)
            captured_mla.block_table.fill_(23)
            for width in (4, 7, 64):
                eager, eager_mla = prepare(width, CUDAGraphMode.NONE)
                self.assertEqual(eager.block_table.shape, (width, 8192))
                self.assertEqual(eager_mla.block_table.shape, (width, 8192))
                self.assertTrue((captured.block_table == 17).all())
                self.assertTrue((captured_mla.block_table == 23).all())
                self.assertEqual(len(self.state._plans), 2)
                self.assertEqual(len(self.state._mla_tables), 2)
            replayed, replayed_mla = prepare(64, CUDAGraphMode.FULL)
            self.assertEqual(replayed.block_table.data_ptr(), captured.block_table.data_ptr())
            self.assertEqual(replayed.qli_inputs.metadata.data_ptr(), captured.qli_inputs.metadata.data_ptr())
            self.assertEqual(
                replayed.qli_inputs.query_start_loc.data_ptr(), captured.qli_inputs.query_start_loc.data_ptr()
            )
            self.assertEqual(replayed.qli_inputs.seq_lens.data_ptr(), captured.qli_inputs.seq_lens.data_ptr())
            self.assertEqual(replayed_mla.block_table.data_ptr(), captured_mla.block_table.data_ptr())
            self.assertEqual(replayed_mla.lengths.data_ptr(), captured_mla.lengths.data_ptr())
            self.assertEqual(replayed.qli_inputs.seq_lens[0].item(), (1 << 20) - 63)
            self.assertEqual(replayed_mla.lengths[0].item(), (1 << 20) - 63)


def test_graph_buckets_use_tree_budget_only_for_mixed_full_graphs():
    from vllm_ascend.worker.v2 import aclgraph_utils as graphs

    manager = graphs.ModelAclGraphManager.__new__(graphs.ModelAclGraphManager)
    manager.vllm_config = SimpleNamespace(
        additional_config={"tree_spec_config": {"budget": 7, "draft_lm_head": "head.safetensors"}}
    )
    manager.max_num_reqs = 2
    full = CUDAGraphMode.FULL
    buckets = [BatchExecutionDescriptor(full, n, 2) for n in (24, 16, 12, 8)]
    manager._capture_descs = {full: buckets}
    manager._candidates = {(8, 0): buckets, (24, 0): buckets[:1]}
    with patch.object(graphs.ModelCudaGraphManager, "_init_candidates"):
        manager.cudagraph_mode = full
        manager._init_candidates()
        expected = [BatchExecutionDescriptor(full, n, n // 8, 8) for n in (16, 8)]
        assert manager._capture_descs[full] == expected
        assert manager._candidates == {(8, 0): expected, (24, 0): []}

        manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        manager._decode_descs = {(8, 0, 1): expected}
        manager._init_candidates()
        assert manager._decode_descs[8, 0, 1] is expected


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
