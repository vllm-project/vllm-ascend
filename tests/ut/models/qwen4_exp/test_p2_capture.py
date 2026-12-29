# SPDX-License-Identifier: Apache-2.0
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.models.qwen4_exp import attention_dispatch, p2_capture


class TestPrivateGraph(unittest.TestCase):
    def setUp(self):
        self.layer = SimpleNamespace()
        self.capturing = False
        self.writes = 0
        self.fail = False
        npu = SimpleNamespace(NPUGraph=lambda: SimpleNamespace(replay=self.replay), graph=self.capture)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(torch, "npu", npu, create=True))
        stack.enter_context(patch.object(p2_capture, "get_p2_graph_pool", return_value=None))
        stack.enter_context(patch.object(p2_capture, "allow_triton_block_batching_during_capture", nullcontext))

    @contextmanager
    def capture(self, graph, pool):
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False

    def write(self):
        if not self.capturing:
            self.writes += 1

    def replay(self):
        self.write()
        if self.fail:
            raise RuntimeError("after state write")

    def run_step(self, length):
        key = p2_capture.MetadataKey((length,))
        p2_capture.run_private_graph(self.layer, "cache", (key,), self.write)

    def test_replay_failure_never_retries_state_write(self):
        for warmup in (1, 2):
            with self.subTest(warmup=warmup):
                self.layer = SimpleNamespace()
                self.fail = False
                for _ in range(warmup):
                    self.run_step(39)
                before = self.writes
                self.fail = True
                with self.assertRaisesRegex(RuntimeError, "after state write"):
                    self.run_step(39)
                self.assertEqual(self.writes, before + 1)
                self.assertFalse(self.layer.cache["graphs"])
                self.run_step(39)
                self.assertEqual(self.writes, before + 2)

    def test_live_graphs_survive_65_metadata_keys(self):
        for length in (39, 39, 40, 40, *range(41, 104)):
            self.run_step(length)
        for length in (39, 40) * 12:
            self.run_step(length)
        self.assertEqual(self.layer.cache["replay"], 24)

    def test_kv_transfer_disables_capture(self):
        config = SimpleNamespace(kv_transfer_config=None)
        with patch.object(p2_capture, "has_kv_transfer_group", return_value=True):
            self.assertFalse(p2_capture.private_capture_allowed(config))
        with patch.object(p2_capture, "has_kv_transfer_group", return_value=False):
            self.assertTrue(p2_capture.private_capture_allowed(config))
            config.kv_transfer_config = SimpleNamespace()
            self.assertFalse(p2_capture.private_capture_allowed(config))

    def test_union_cache_only_retains_two_single_request_layouts(self):
        cache = {}

        def prepare(lengths):
            starts = [0, lengths[0], sum(lengths)] if len(lengths) == 2 else [0, lengths[0]]
            plan = attention_dispatch.build_qsa_request_plan(
                torch.tensor(starts), starts[-1], torch.ones(len(lengths), dtype=torch.bool)
            )
            return attention_dispatch.prepare_qsa_union_batches(
                plan, torch.tensor(lengths), torch.zeros(len(lengths), 8), candidate_slots=4, persistent_cache=cache
            ).prepared_union_batches[0]

        self.assertFalse(prepare([512, 512]).private_graph_eligible)
        self.assertFalse(cache)
        first = prepare([39])
        self.assertTrue(prepare([40]).private_graph_eligible)
        self.assertFalse(prepare([41]).private_graph_eligible)
        self.assertEqual(len(cache), 2)
        self.assertEqual(first.cu_q.data_ptr(), prepare([39]).cu_q.data_ptr())
