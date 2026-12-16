# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.miss_stats import GroupInfo, MissStatsExtension, NativeSnapshots
from vllm_ascend.hisparse.miss_stats_analysis import analyze, summarize_rank


def step(number=0, prefill=True):
    return {
        "step": number,
        "request_ids": ["prompt", "decode"] if prefill else ["decode"],
        "scheduled_tokens": [8, 2] if prefill else [2],
        "is_prefill": [True, False] if prefill else [False],
        "draft_expected": True,
        "complete": True,
    }


def example():
    main = vars(GroupInfo("main", "main", 2, 2, 1, 2, 4))
    draft = vars(GroupInfo("draft", "draft", 128, 2, 1, 5, 4))
    manifest = {
        "schema_version": 1,
        "capture_mode": "raw_native_copies_eager",
        "collection_id": "test",
        "rank": 0,
        "tp_rank": 0,
        "tp_size": 1,
        "dp_rank": 0,
        "load_format": "dummy",
        "model": "hy4",
        "raw_file": "test.rank0.jsonl",
        "groups": [main, draft],
        "steps": [step()],
        "problems": [],
        "dropped_calls": 0,
        "raw_records": 2,
    }
    # Prefill and padding must never inflate the numerator or denominator.
    records = [
        {
            "group": "main",
            "call": 0,
            "step": 0,
            "row_count": 3,
            "num_valid_rows": 2,
            "swap_counts": [100, 1, 100],
            "request_slots": [0, 1, 999],
            "native_errors": [99, 0, 99],
            "topk_tail": [[1], [1], [1]],
        },
        {
            "group": "draft",
            "call": 0,
            "step": 0,
            "row_count": 2,
            "num_valid_rows": 2,
            "swap_counts": [4, 0],
            "request_slots": [1, 1],
            "native_errors": [0, 99],
            "topk_tail": [[1, 2, -1, -1], [1, 2, 3, -1]],
        },
    ]
    return manifest, records


class FakeOps(HiSparseNPUOps):
    def __init__(self, width):
        self.workspace = SimpleNamespace(max_rows=4, max_topk=width, errors=torch.zeros(4, 8, dtype=torch.int32))
        self.outputs = []

    def _resolve(self, workspace, arguments):
        arguments["swap_counts"].copy_(arguments["planned"])
        result = object()
        self.outputs.append(result)
        return result


class FakeRunner:
    def __init__(self):
        root = SimpleNamespace(
            model_type="hy_v4_vl",
            dfly_context_local_window=None,
            dfly_target_index_topk=2,
            get_text_config=lambda: SimpleNamespace(index_topk=2),
        )
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=root, enforce_eager=True, model="hy4"),
            load_config=SimpleNamespace(load_format="dummy"),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1,
                data_parallel_size=1,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                use_ubatching=False,
            ),
            attention_config=SimpleNamespace(hisparse_config=object()),
            speculative_config=SimpleNamespace(num_speculative_tokens=1),
        )
        self.main = FakeOps(2)
        self.draft = FakeOps(128)
        self.compilation_config = SimpleNamespace(static_forward_context={})
        for name, ops, is_draft in (("main", self.main, False), ("draft", self.draft, True)):
            runtime = SimpleNamespace(is_group_leader=True, index_group=object(), cache_ops=ops)
            layer = SimpleNamespace(hisparse_cache=SimpleNamespace(runtime=runtime), is_draft_layer=is_draft)
            self.compilation_config.static_forward_context[name] = layer
        # This follower shares a group and must not cause duplicate counting.
        self.compilation_config.static_forward_context["follower"] = SimpleNamespace(
            hisparse_cache=SimpleNamespace(runtime=SimpleNamespace(is_group_leader=False))
        )
        self.device = torch.device("cpu")
        self.speculator = object()
        self.execute_model_state = None
        self.pending_args = None

    def gather_batch_req_state(self, scheduler_output, dummy_run=False):
        return SimpleNamespace(req_ids=["decode"], num_scheduled_tokens=[2], is_prefilling_np=[False]), None

    @staticmethod
    def inputs(draft):
        indices = torch.tensor([[0, 1]], dtype=torch.int32)
        if draft:
            indices = torch.full((2, 128), -1, dtype=torch.int32)
            indices[0, :3] = torch.tensor([0, 1, 2])
            indices[1, :4] = torch.tensor([0, 1, 2, 3])
        rows = len(indices)
        return {
            "global_indices": indices,
            "swap_counts": torch.zeros(rows, dtype=torch.int32),
            "planned": torch.tensor([4, 0] if draft else [1], dtype=torch.int32),
            "request_ids": torch.zeros(rows, dtype=torch.int32),
            "num_valid_rows": torch.tensor([rows], dtype=torch.int32),
        }

    def execute_model(self, scheduler_output, dummy_run=False, is_profile=False):
        self.gather_batch_req_state(scheduler_output, dummy_run)
        args = self.inputs(False)
        self.main._resolve(self.main.workspace, args)
        self.pending_args = args
        self.execute_model_state = SimpleNamespace(num_spec_tokens_to_schedule=1)
        return "target-output"

    def sample_tokens(self, grammar_output=None):
        args = self.inputs(True)
        self.draft._resolve(self.draft.workspace, args)
        self.execute_model_state = None
        return "sample-output"


class Worker(MissStatsExtension):
    def __init__(self):
        self.rank = 0
        self.model_runner = FakeRunner()
        self.init_worker_extension()


class TestMissSnapshots(TestCase):
    def test_hot_capture_only_copies_and_does_not_alias_native_scratch(self):
        info = GroupInfo("main", "main", 2, 2, 1, 2, 4)
        store = NativeSnapshots(info, 1, torch.device("cpu"))
        args = FakeRunner.inputs(False)
        args["swap_counts"].fill_(1)
        workspace = SimpleNamespace(errors=torch.zeros(4, 8, dtype=torch.int32))
        with (
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("early host copy")),
            patch.object(torch.Tensor, "sum", side_effect=AssertionError("runtime reduction")),
            patch.object(torch.Tensor, "item", side_effect=AssertionError("runtime sync")),
            patch("torch.count_nonzero", side_effect=AssertionError("runtime counting")),
        ):
            store.capture(7, workspace, args)
            store.capture(8, workspace, args)
        args["swap_counts"].zero_()
        args["global_indices"].fill_(-1)
        rows = store.export()
        self.assertEqual(rows[0]["swap_counts"], [1])
        self.assertEqual(rows[0]["topk_tail"], [[1]])
        self.assertEqual(rows[0]["step"], 7)
        self.assertEqual(store.dropped_calls, 1)

    def test_extension_tracks_sampling_draft_and_restores_instance_methods(self):
        worker = Worker()
        runner = worker.model_runner
        original = runner.main._resolve
        with TemporaryDirectory() as directory:
            receipt = worker.hisparse_miss_begin("case", directory, "4")
            self.assertEqual(len(receipt["groups"]), 2)
            runner.execute_model(None, dummy_run=True)
            runner.execute_model(None, is_profile=True)
            self.assertEqual(runner.execute_model(None), "target-output")
            self.assertEqual(runner.sample_tokens(), "sample-output")
            result = worker.hisparse_miss_end("case")
            self.assertEqual(runner.main._resolve, original)
            summary = analyze([Path(result["manifest"])], decode_requests=1)
            self.assertEqual(summary["swap_count"], 5)
            self.assertEqual(summary["topk_references"], 9)
            self.assertAlmostEqual(summary["host_swap_in_ratio"], 5 / 9)
            self.assertEqual(summary["ranks"][0]["selected_steps"], 1)
            # Repeated collections get new buffers, not cumulative counters.
            worker.hisparse_miss_begin("empty", directory, 1)
            empty = worker.hisparse_miss_end("empty")
            self.assertIsNone(analyze([Path(empty["manifest"])])["host_swap_in_ratio"])

    def test_private_dfly_kv_is_excluded_from_resolver_references(self):
        worker = Worker()
        runner = worker.model_runner
        runner.compilation_config.static_forward_context["draft"].impl = SimpleNamespace(dfly_query_width=2)
        original_inputs = runner.inputs

        def history_only(draft):
            args = original_inputs(draft)
            if draft:
                args["global_indices"][:, 2:] = -1
                args["planned"].copy_(torch.tensor([2, 0], dtype=torch.int32))
            return args

        with TemporaryDirectory() as directory, patch.object(runner, "inputs", side_effect=history_only):
            worker.hisparse_miss_begin("private", directory, 4)
            runner.execute_model(None)
            runner.sample_tokens()
            result = worker.hisparse_miss_end("private")
            summary = analyze([Path(result["manifest"])], decode_requests=1)
            self.assertEqual(summary["swap_count"], 3)
            self.assertEqual(summary["topk_references"], 6)
            self.assertAlmostEqual(summary["host_swap_in_ratio"], 3 / 6)
        manifest, rows = example()
        manifest["groups"][1].update(history_only=True, tail_stop=3)
        rows[1]["topk_tail"] = [[1, -1], [1, 2]]
        with self.assertRaisesRegex(ValueError, "private DFly"):
            summarize_rank(manifest, rows, 1)

    def test_offline_mixed_batch_masking_and_native_union_count_attribution(self):
        manifest, records = example()
        result = summarize_rank(manifest, records, 1)
        self.assertEqual(result["swap_count"], 5)
        self.assertEqual(result["topk_references"], 9)
        self.assertEqual(result["by_role"]["draft"]["query_rows"], 2)
        self.assertEqual(result["selected_steps"], 1)
        self.assertIsNone(summarize_rank(manifest, records, 11)["host_swap_in_ratio"])
        # A second step skips drafting: aggregate counts before division even
        # when the number of native query references differs between steps.
        next_step = step(1, prefill=False)
        next_step["draft_expected"] = False
        manifest["steps"].append(next_step)
        records.append(
            {
                "group": "main",
                "call": 1,
                "step": 1,
                "row_count": 1,
                "num_valid_rows": 1,
                "swap_counts": [1],
                "request_slots": [0],
                "native_errors": [0],
                "topk_tail": [[1]],
            }
        )
        manifest["raw_records"] += 1
        self.assertAlmostEqual(summarize_rank(manifest, records, 1)["host_swap_in_ratio"], 6 / 11)

    def test_partial_topk_is_unavailable_and_bad_exports_fail_closed(self):
        original, raw = example()
        partial = deepcopy(raw)
        partial[0]["topk_tail"][1] = [-1]
        result = summarize_rank(original, partial, 1)
        self.assertEqual(result["swap_count"], 5)
        self.assertIsNone(result["host_swap_in_ratio"])
        for defect in ("dropped", "missing_group", "native_error", "bad_call", "bad_suffix", "incomplete_step"):
            with self.subTest(defect=defect):
                manifest, records = deepcopy(original), deepcopy(raw)
                if defect == "dropped":
                    manifest["dropped_calls"] = 1
                if defect == "missing_group":
                    records.pop()
                    manifest["raw_records"] = 1
                if defect == "native_error":
                    records[0]["native_errors"][1] = 8
                if defect == "bad_call":
                    records[0]["call"] = 2
                if defect == "bad_suffix":
                    records[1]["topk_tail"][0] = [1, 2, 3, -1]
                if defect == "incomplete_step":
                    manifest["steps"][0]["complete"] = False
                with self.assertRaises(ValueError):
                    summarize_rank(manifest, records, 1)

    def test_tp_selection_requires_all_exports_and_sums_counts_before_dividing(self):
        manifest, records = example()
        with TemporaryDirectory() as directory:
            paths = []
            for rank in range(2):
                header = deepcopy(manifest)
                header.update(tp_rank=rank, rank=rank, tp_size=2, raw_file=f"test.rank{rank}.jsonl")
                calls = deepcopy(records)
                if rank == 1:
                    calls[0]["swap_counts"][1] = 0
                    calls[1]["swap_counts"] = [0, 0]
                path = Path(directory) / f"test.rank{rank}.json"
                path.write_text(json.dumps(header))
                path.with_suffix(".jsonl").write_text("\n".join(json.dumps(row) for row in calls))
                paths.append(path)
            self.assertAlmostEqual(analyze(paths)["host_swap_in_ratio"], 5 / 9)
            self.assertAlmostEqual(analyze(paths, tp_rank=None)["host_swap_in_ratio"], 5 / 18)
            self.assertEqual(analyze(paths, tp_rank=None)["scope"], "all_tp_physical")
            with self.assertRaisesRegex(ValueError, "every TP rank"):
                analyze(paths[:1])

    def test_begin_rejects_unsupported_modes_and_end_marks_inflight_step(self):
        worker = Worker()
        with TemporaryDirectory() as directory:
            worker.model_runner.vllm_config.model_config.enforce_eager = False
            with self.assertRaisesRegex(ValueError, "eager"):
                worker.hisparse_miss_begin("case", directory)
            worker.model_runner.vllm_config.model_config.enforce_eager = True
            worker.hisparse_miss_begin("case", directory, 2)
            worker.model_runner.execute_model(None)
            result = worker.hisparse_miss_end("case")
            self.assertTrue(result["problems"])
            with self.assertRaises(ValueError):
                analyze([Path(result["manifest"])])
