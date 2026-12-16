# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU-only tests: python -m unittest discover -s tests/ut/diagnostics."""

from __future__ import annotations

import ast
import importlib.util
import json
import pickle
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "vllm_ascend/observability/kv_pipeline_diagnostics.py"
SPEC = importlib.util.spec_from_file_location("kv_pipeline_cpu_test", MODULE_PATH)
diag = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = diag
SPEC.loader.exec_module(diag)


class DiagnosticsTest(unittest.TestCase):
    def test_scheduler_dispatch_identity_survives_metadata_copy_and_joins_worker(self):
        self.check_scheduler_worker_join(with_store=True)

    def test_without_connector_dispatch_survives_pickle_and_joins_worker(self):
        self.check_scheduler_worker_join(with_store=False)

    def check_scheduler_worker_join(self, with_store):
        self.arm()

        spec = importlib.util.spec_from_file_location(
            "admission_joint_cpu", ROOT / "vllm_ascend/core/scheduler_admission_diagnostics.py"
        )
        admission = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(admission)
        scheduler_trace = diag.PipelineTrace(
            diag.KVPipelineDiagnosticsConfig(str(self.directory)), role="scheduler", dp=2, dp_size=4
        )
        self.addCleanup(scheduler_trace.close)
        metadata = SimpleNamespace(metadata=(SimpleNamespace(pipeline_diag_step=None),))
        result = SimpleNamespace(
            num_scheduled_tokens={"private": 12},
            total_num_scheduled_tokens=12,
            scheduled_new_reqs=[],
            kv_connector_metadata=metadata if with_store else None,
        )
        scheduler = SimpleNamespace(
            running=[object()],
            waiting=[object()],
            max_num_running_reqs=16,
            max_num_scheduled_tokens=12,
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=2)),
            kv_cache_manager=SimpleNamespace(block_pool=SimpleNamespace(get_num_free_blocks=lambda: 16)),
            connector=None,
        )

        def schedule():
            scheduler._ascend_admission_diagnostics.record_branch("token_budget_exhausted", None, "break", 0, 0)
            return result

        scheduler.schedule = schedule
        admission.instrument_scheduler(scheduler, 1, trace=scheduler_trace)
        self.assertIs(scheduler.schedule(), result)
        # An independent metadata copy, rather than a local counter or timestamp,
        # carries the scheduler identity to a separate Worker invocation.
        received = pickle.loads(pickle.dumps(result))
        connector = SimpleNamespace(connector_worker=SimpleNamespace(_kv_pipeline_trace=self.trace))

        class Runner:
            vllm_config = self.runner_config()

            @diag.trace_runner_phase(lambda: connector if with_store else None, "execute_model")
            def execute_model(self, scheduler_output):
                return "same"

        runner = Runner()
        if not with_store:
            diag.initialize_runner_trace(runner, lambda: None, dp=2, dp_size=4, tp=0, tp_size=1, pcp=0, pp=0)
            self.addCleanup(runner._kv_pipeline_trace.close)
        self.assertEqual(runner.execute_model(received), "same")
        if not with_store:
            runner._kv_pipeline_trace.close()
        self.trace.close()
        scheduler_trace.close()
        output = self.directory / "joint-summary"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/diagnostics/summarize_kv_pipeline.py"),
                str(self.directory),
                "--output",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["admission_step_rows"], 1)
        self.assertEqual(summary["worker_executions_joined_to_admission"], 1)
        if not with_store:
            worker = next(r for r in summary["worker_coverage"] if r["trace_source"] == "runner")
            self.assertFalse(worker["kv_transfer_configured"])
            self.assertEqual(worker["store_io_coverage"], "not_attached")
            self.assertEqual(worker["execution_rows"], 1)
            self.assertEqual((summary["backend_get_calls"], summary["backend_put_calls"]), (0, 0))
        windows = json.loads((output / "admission_windows.json").read_text())
        # Queued payload samples must survive resetting the in-memory window.
        self.assertEqual(len(windows[0]["branch_samples"]), 1)
        self.assertEqual(windows[0]["branch_samples"][0]["reason"], "token_budget_exhausted")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.trace = diag.PipelineTrace(
            diag.KVPipelineDiagnosticsConfig(str(self.directory)), role="worker", dp=2, tp=0, dp_size=4
        )
        self.addCleanup(self.trace.close)

    def rows(self):
        self.trace.close()
        return [json.loads(line) for line in self.trace.path.read_text().splitlines()]

    def arm(self):
        (self.directory / diag.ARM_FILE).touch()

    def runner_config(self):
        return SimpleNamespace(
            additional_config={"kv_pipeline_diagnostics": {"output_dir": str(self.directory)}},
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            kv_transfer_config=None,
        )

    def test_independent_runner_sink_supports_late_enable_and_pause(self):
        result = object()
        resolver = Mock(side_effect=AssertionError("no KV connector"))

        class Runner:
            vllm_config = self.runner_config()

            @diag.trace_runner_phase(resolver, "execute_model")
            def execute_model(self, scheduler_output, dummy_run=False):
                with diag.phase("metadata_prepare"), diag.phase("replay_dp_sync"):
                    pass
                with diag.phase("dp_dispatch"):
                    pass
                return result

            @diag.trace_runner_phase(resolver, "sample_tokens")
            def sample_tokens(self):
                return result

        runner = Runner()
        identity = dict(dp=2, dp_size=4, tp=3, tp_size=4, pcp=0, pp=0)
        diag.initialize_runner_trace(runner, resolver, **identity)
        trace = runner._kv_pipeline_trace
        self.addCleanup(trace.close)
        self.assertFalse(trace.armed())
        diag.initialize_runner_trace(runner, resolver, **identity)
        resolver.assert_called_once_with()
        output = SimpleNamespace(num_scheduled_tokens={"private-id": 6})
        self.assertIs(runner.execute_model(output), result)
        self.arm()
        self.assertIs(runner.execute_model(output, dummy_run=True), result)
        self.assertIs(runner.sample_tokens(), result)
        (self.directory / diag.ARM_FILE).unlink()
        self.assertIs(runner.execute_model(output), result)
        self.assertIs(runner.sample_tokens(), result)
        self.assertIsNone(runner._kv_pipeline_trace_context)
        self.assertIsNone(diag._CONTEXT.get())
        resolver.assert_called_once_with()
        trace.close()
        rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
        session = rows[0]
        self.assertEqual((session["trace_source"], session["dp"], session["tp"]), ("runner", 2, 3))
        self.assertEqual(session["tp_size"], 4)
        begins = [r for r in rows if r["event"] == "begin"]
        self.assertEqual(
            [r["phase"] for r in begins],
            ["execute_model", "metadata_prepare", "replay_dp_sync", "dp_dispatch", "sample_tokens"],
        )
        self.assertTrue(begins[0]["dummy"])
        self.assertNotIn("private-id", trace.path.read_text())

    def test_store_runner_reuses_transfer_sink_without_new_writer(self):
        runner = SimpleNamespace(vllm_config=self.runner_config())
        connector = SimpleNamespace(connector_worker=SimpleNamespace(_kv_pipeline_trace=self.trace))
        with patch.object(diag.PipelineTrace, "create", side_effect=AssertionError("duplicate writer")):
            diag.initialize_runner_trace(runner, lambda: connector, dp=2, tp=0)
        self.assertIs(runner._kv_pipeline_trace, self.trace)

    def test_disabled_runner_does_not_resolve_connector_or_start_writer(self):
        resolver = Mock(side_effect=AssertionError("disabled"))
        for raw in (None, {}):
            runner = SimpleNamespace(vllm_config=SimpleNamespace(additional_config=raw))
            with patch.object(diag.PipelineTrace, "create", side_effect=AssertionError("disabled")):
                diag.initialize_runner_trace(runner, resolver)
            self.assertFalse(hasattr(runner, "_kv_pipeline_trace"))
        resolver.assert_not_called()

    def test_configured_non_store_connector_gets_independent_execution_sink(self):
        runner = SimpleNamespace(vllm_config=self.runner_config())
        runner.vllm_config.kv_transfer_config = object()
        diag.initialize_runner_trace(runner, lambda: SimpleNamespace(), dp=2, tp=0)
        self.addCleanup(runner._kv_pipeline_trace.close)
        self.assertTrue(runner._kv_pipeline_trace.identity["kv_transfer_configured"])
        self.assertEqual(runner._kv_pipeline_trace.identity["trace_source"], "runner")

    def test_independent_runner_preserves_exception_and_clears_context(self):
        error = RuntimeError("original failure")

        class Runner:
            vllm_config = self.runner_config()

            @diag.trace_runner_phase(lambda: None, "execute_model")
            def execute_model(self, scheduler_output):
                raise error

        runner = Runner()
        diag.initialize_runner_trace(runner, lambda: None, dp=2, tp=0)
        self.addCleanup(runner._kv_pipeline_trace.close)
        self.arm()
        with self.assertRaises(RuntimeError) as found:
            runner.execute_model(SimpleNamespace(num_scheduled_tokens={}))
        self.assertIs(found.exception, error)
        self.assertIsNone(runner._kv_pipeline_trace_context)
        self.assertIsNone(diag._CONTEXT.get())

    def test_config_validation_and_disabled_factory(self):
        with self.assertRaises(ValueError):
            diag.KVPipelineDiagnosticsConfig(max_events=0)
        with self.assertRaises(ValueError):
            diag.KVPipelineDiagnosticsConfig(output_dir=42)
        self.assertIsNone(diag.PipelineTrace.create(SimpleNamespace(additional_config={})))
        for value in (0, -1, True):
            with self.assertRaises(ValueError):
                diag.KVPipelineDiagnosticsConfig(scheduler_interval_ms=value)
        with self.assertRaises(ValueError):
            diag.KVPipelineDiagnosticsConfig(scheduler_admission="yes")

    def test_unarmed_scope_does_not_capture_work(self):
        with self.trace.scope("not_armed"):
            pass
        self.assertFalse(any(r.get("phase") == "not_armed" for r in self.rows()))

    def test_context_restores_after_failure(self):
        self.arm()
        error = RuntimeError("business failure")
        with self.assertRaises(RuntimeError) as found, self.trace.scope("outer"), diag.phase("inner"):
            raise error
        self.assertIs(found.exception, error)
        self.assertIsNone(diag._CONTEXT.get())
        rows = self.rows()
        outer = next(r for r in rows if r.get("phase") == "outer" and r["event"] == "begin")
        inner = next(r for r in rows if r.get("phase") == "inner" and r["event"] == "begin")
        self.assertEqual(inner["parent_span"], outer["span"])
        self.assertEqual(
            next(r for r in rows if r.get("phase") == "inner" and r["event"] == "end")["error"], "RuntimeError"
        )

    def test_device_tensor_values_are_never_read(self):
        tensor = SimpleNamespace(shape=(4, 32), device=SimpleNamespace(type="npu"))
        tensor.numel = Mock(side_effect=AssertionError("must not query device values"))
        tensor.tolist = Mock(side_effect=AssertionError("must not copy device values"))
        self.assertNotIn("values", diag.cpu_snapshot(tensor))
        tensor.numel.assert_not_called()
        tensor.tolist.assert_not_called()

    def test_cpu_reduce_delegates_exactly_once_and_preserves_return(self):
        self.arm()
        tensor = SimpleNamespace(shape=(1,), device=SimpleNamespace(type="cpu"), numel=lambda: 1)
        tensor.tolist = Mock(return_value=[12])
        output = object()
        original = Mock(return_value=output)
        wrapped = diag.trace_cpu_all_reduce(original)
        self.assertIs(diag.trace_cpu_all_reduce(wrapped), wrapped)
        group = SimpleNamespace(unique_name="dp0", ranks=[0, 1], rank_in_group=0)
        with self.trace.scope("execute_model"), diag.phase("dp_dispatch"):
            self.assertIs(wrapped(group, tensor), output)
        original.assert_called_once_with(group, tensor)
        self.assertEqual(tensor.tolist.call_count, 2)
        rows = self.rows()
        self.assertEqual(sum(r.get("phase") == "cpu_all_reduce" and r["event"] == "begin" for r in rows), 1)

    def test_backend_counts_bytes_without_keys_or_addresses_in_trace(self):
        self.arm()
        output = [True]
        original = Mock(return_value=output)
        wrapped = diag.trace_backend_io("put")(original)
        backend = object()
        with self.trace.scope("save_request"):
            self.assertIs(wrapped(backend, ["SECRET_KV_KEY"], [[1234567]], [[4, 8]]), output)
        original.assert_called_once_with(backend, ["SECRET_KV_KEY"], [[1234567]], [[4, 8]])
        rows = self.rows()
        event = next(r for r in rows if r.get("phase") == "backend_put" and r["event"] == "begin")
        self.assertEqual((event["keys"], event["bytes"]), (1, 12))
        self.assertNotIn("SECRET_KV_KEY", self.trace.path.read_text())
        self.assertNotIn("1234567", self.trace.path.read_text())

    def test_event_budget_is_bounded_and_reported(self):
        self.arm()
        sink = diag.PipelineTrace(
            diag.KVPipelineDiagnosticsConfig(str(self.directory), max_events=4), role="worker", dp=3
        )
        self.addCleanup(sink.close)
        with sink.scope("limited"):
            for _ in range(10):
                sink.emit("extra")
        sink.close()
        rows = [json.loads(line) for line in sink.path.read_text().splitlines()]
        self.assertLessEqual(sum(r["event"] not in ("summary", "health") for r in rows), 4)
        self.assertGreater(rows[-1]["dropped"], 0)

    def test_enqueue_fence_and_runner_sample_link(self):
        self.arm()
        worker = SimpleNamespace(_kv_pipeline_trace=self.trace)
        connector = SimpleNamespace(_connectors=[SimpleNamespace(connector_worker=worker)])
        result = object()

        class Runner:
            vllm_config = SimpleNamespace(additional_config={"kv_pipeline_diagnostics": {"output_dir": "x"}})

            @diag.trace_runner_phase(lambda: connector, "execute_model")
            def execute_model(self, scheduler_output, dummy_run=False):
                return result

            @diag.trace_runner_phase(lambda: connector, "sample_tokens")
            def sample_tokens(self):
                self.batch = SimpleNamespace(done=threading.Event(), pipeline_diag_id=self.trace.next_id())
                self.trace.emit("save_batch_enqueue", batch=self.batch.pipeline_diag_id, jobs=[])
                return result

        runner = Runner()
        runner.trace = self.trace
        scheduled = SimpleNamespace(num_scheduled_tokens={"private-request-id": 12})
        self.assertIs(runner.execute_model(scheduled), result)
        self.assertIs(runner.sample_tokens(), result)
        rows = self.rows()
        execution = next(r["execution"] for r in rows if r.get("phase") == "execute_model")
        self.assertEqual(next(r["execution"] for r in rows if r["event"] == "save_batch_enqueue"), execution)
        self.assertIsNone(runner._kv_pipeline_trace_context)
        self.assertNotIn("private-request-id", self.trace.path.read_text())

    def test_store_fence_keeps_original_wait(self):
        self.arm()
        batch = SimpleNamespace(done=threading.Event(), pipeline_diag_id=7)
        batch.done.set()
        worker = SimpleNamespace(_kv_pipeline_trace=self.trace, _previous_save_batch=batch)
        original = Mock(return_value="same")
        wrapped = diag.trace_save_wait(original)
        self.assertEqual(wrapped(worker), "same")
        original.assert_called_once_with(worker)
        event = next(r for r in self.rows() if r.get("phase") == "save_fence_wait" and r["event"] == "begin")
        self.assertTrue(event["already_done"])
        self.assertEqual(event["batch"], 7)

    def test_runner_exception_clears_pending_sample_context(self):
        self.arm()
        connector = SimpleNamespace(connector_worker=SimpleNamespace(_kv_pipeline_trace=self.trace))
        error = RuntimeError("model failure")

        class Runner:
            vllm_config = SimpleNamespace(additional_config={"kv_pipeline_diagnostics": {"output_dir": "x"}})

            @diag.trace_runner_phase(lambda: connector, "execute_model")
            def execute_model(self, scheduler_output):
                raise error

        runner = Runner()
        with self.assertRaises(RuntimeError) as found:
            runner.execute_model(SimpleNamespace(num_scheduled_tokens={"r": 12}))
        self.assertIs(found.exception, error)
        self.assertIsNone(runner._kv_pipeline_trace_context)
        self.assertIsNone(diag._CONTEXT.get())

    def test_offline_summary_joins_save_generation_and_cpu_status(self):
        self.arm()
        req = SimpleNamespace(req_id="private", store_job_id=-4)
        batch = SimpleNamespace(done=threading.Event(), pipeline_diag_id=17)
        first = diag._TraceContext(self.trace, execution=100)
        with self.trace.scope("sample_tokens", context=first):
            self.trace.emit("save_batch_enqueue", batch=17, jobs=[diag.job_fields(req)])

        sender = type("KVCacheStoreSendingThread", (), {})()
        sender._kv_pipeline_trace = self.trace

        @diag.trace_transfer_request
        def handle(self, request):
            if request is batch:
                batch.done.set()
                return
            with diag.phase("save_event_wait"):
                pass
            with diag.phase("save_group_put", group=3):
                diag.trace_backend_io("put")(lambda *args: [True])(object(), ["secret-key"], [[123]], [[4, 8]])

        handle(sender, req)
        second = diag._TraceContext(self.trace, execution=200)
        with self.trace.scope("execute_model", context=second, scheduled_reqs=1, scheduled_tokens=12):
            # The main wait starts before the sender signals its existing event.
            with self.trace.scope("save_fence_wait", batch=17, already_done=False):
                handle(sender, batch)
            tensor = SimpleNamespace(
                shape=(1,), device=SimpleNamespace(type="cpu"), numel=lambda: 1, tolist=lambda: [12]
            )
            group = SimpleNamespace(ranks=[0, 2], unique_name="dp", rank_in_group=1)
            with diag.phase("dp_dispatch"):
                diag.trace_cpu_all_reduce(lambda *args: tensor)(group, tensor)
            with diag.phase("metadata_prepare"), diag.phase("replay_dp_sync"):
                pass

        scheduler = SimpleNamespace(_kv_pipeline_trace=self.trace, enable_lookup=True)
        request = SimpleNamespace(request_id="private", prompt_token_ids=[1, 2])

        @diag.trace_lookup
        def lookup(self, request, local_computed):
            self._kv_pipeline_trace.emit("lookup_hit", hit_tokens=128)
            return 128, False

        self.assertEqual(lookup(scheduler, request, 0), (128, False))
        self.trace.close()
        output = self.directory / "summary"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/diagnostics/summarize_kv_pipeline.py"),
                str(self.trace.path),
                "--output",
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        import csv

        def table(name):
            with (output / (name + ".csv")).open() as stream:
                return list(csv.DictReader(stream))

        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual((summary["backend_put_calls"], summary["backend_get_calls"]), (1, 0))
        self.assertEqual((summary["orphan_jobs"], summary["incomplete_spans"]), (0, 0))
        self.assertEqual(summary["active_worker_dp"], [2])
        self.assertEqual(summary["missing_active_worker_dp"], [0, 1, 3])
        self.assertEqual(summary["worker_dp_with_padding_records"], [2])
        job = table("jobs")[0]
        self.assertEqual((job["batch"], job["execution"], job["put_bytes"], job["put_calls"]), ("17", "100", "12", "1"))
        batch_row = table("batches")[0]
        self.assertEqual(
            (batch_row["enqueue_execution"], batch_row["fence_execution"], batch_row["complete"]),
            ("100", "200", "True"),
        )
        self.assertGreaterEqual(float(batch_row["signal_to_main_return_ms"]), 0)
        execution = table("executions")[0]
        self.assertGreaterEqual(float(execution["save_exit_to_padding_enter_ms"]), 0)
        self.assertGreaterEqual(float(execution["metadata_host_ms"]), float(execution["replay_sync_host_ms"]))
        self.assertEqual(table("transfers")[0]["group"], "3")
        hit = table("lookups")[0]
        self.assertEqual((hit["hit_tokens"], hit["external_to_allocate"]), ("128", "128"))
        status = json.loads((output / "padding_status.json").read_text())[0]
        self.assertEqual(status["output"]["values"], [12])

    def test_unarmed_background_request_does_not_bypass_gate(self):
        sender = SimpleNamespace(_kv_pipeline_trace=self.trace)
        request = SimpleNamespace(req_id="hidden", store_job_id=-1)
        original = Mock(return_value="unchanged")
        self.assertEqual(diag.trace_transfer_request(original)(sender, request), "unchanged")
        original.assert_called_once_with(sender, request)
        self.assertFalse(any(r.get("phase") in ("save_request", "load_request") for r in self.rows()))

    def test_load_plan_and_real_get_result_are_distinct(self):
        worker = SimpleNamespace(_kv_pipeline_trace=self.trace, load_async=False)
        backend_get = Mock(return_value=[0, -1])

        @diag.trace_store_load
        def load(self, metadata):
            return diag.trace_backend_io("get")(backend_get)(object(), ["k1", "k2"], [[1], [2]], [[8], [8]])

        # Without the marker, the wrapper must not even inspect load metadata.
        self.assertEqual(load(worker, object()), [0, -1])
        self.arm()
        metadata = SimpleNamespace(
            requests=[
                SimpleNamespace(req_id="r1", load_spec=None),
                SimpleNamespace(
                    req_id="r2",
                    load_spec=SimpleNamespace(can_load=True, kvpool_cached_tokens=128, vllm_cached_tokens=0),
                ),
            ]
        )
        self.assertEqual(load(worker, metadata), [0, -1])
        self.assertEqual(backend_get.call_count, 2)
        rows = self.rows()
        plans = next(r["plans"] for r in rows if r["event"] == "begin" and r.get("phase") == "store_load")
        self.assertFalse(plans[0]["can_load"])
        self.assertEqual(plans[1]["external_cached"], 128)
        calls = [r for r in rows if r["event"] == "begin" and r.get("phase") == "backend_get"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["bytes"], 16)
        result = next(r for r in rows if r["event"] == "backend_io_result")
        self.assertEqual((result["operation"], result["success_keys"], result["result_count"]), ("get", 1, 2))

    def test_typed_config_accepts_nested_json_and_rejects_bad_values(self):
        try:
            from pydantic import ConfigDict, TypeAdapter
            from pydantic.dataclasses import dataclass
        except ImportError:
            self.skipTest("pydantic not installed")

        @dataclass(config=ConfigDict(extra="forbid"))
        class Parent:
            kv_pipeline_diagnostics: diag.KVPipelineDiagnosticsConfig

        adapter = TypeAdapter(Parent)
        parsed = adapter.validate_python({"kv_pipeline_diagnostics": {"output_dir": "/tmp/diag", "max_events": 16}})
        self.assertIsInstance(parsed.kv_pipeline_diagnostics, diag.KVPipelineDiagnosticsConfig)
        self.assertEqual(parsed.kv_pipeline_diagnostics.max_events, 16)
        with self.assertRaises(ValueError):
            adapter.validate_python({"kv_pipeline_diagnostics": {"max_events": 0}})

    def test_actual_save_enqueue_keeps_fifo_and_correlates_jobs(self):
        self.arm()
        source = ROOT / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py"
        tree = ast.parse(source.read_text())
        sending = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVCacheStoreSendingThread")
        function = next(n for n in sending.body if isinstance(n, ast.FunctionDef) and n.name == "add_save_batch")

        class Batch:
            def __init__(self):
                self.done = threading.Event()
                self.pipeline_diag_id = None

        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
            type_ignores=[],
        )
        namespace = dict(KVCacheStoreBatch=Batch, job_fields=diag.job_fields)
        exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
        import queue

        jobs = [SimpleNamespace(req_id="r1", store_job_id=None), SimpleNamespace(req_id="r2", store_job_id=None)]

        def register(request):
            request.store_job_id = -jobs.index(request) - 1

        sender = SimpleNamespace(
            _request_submit_lock=threading.Lock(),
            _stopping=threading.Event(),
            _fatal_error=None,
            add_stored_request=register,
            request_queue=queue.Queue(),
            _kv_pipeline_trace=self.trace,
        )
        batch = namespace["add_save_batch"](sender, jobs)
        self.assertIs(sender.request_queue.get_nowait(), jobs[0])
        self.assertIs(sender.request_queue.get_nowait(), jobs[1])
        self.assertIs(sender.request_queue.get_nowait(), batch)
        self.assertFalse(batch.done.is_set())
        row = next(r for r in self.rows() if r["event"] == "save_batch_enqueue")
        self.assertEqual(row["batch"], batch.pipeline_diag_id)
        self.assertEqual([j["job"] for j in row["jobs"]], [-1, -2])

    def test_backend_exception_identity_and_unknown_sizes(self):
        self.arm()
        error = RuntimeError("transport")
        original = Mock(side_effect=error)
        with self.assertRaises(RuntimeError) as found, self.trace.scope("save_request"):
            diag.trace_backend_io("put")(original)(object(), ["k"], [[3]], None)
        self.assertIs(found.exception, error)
        self.assertEqual(original.call_count, 1)

    def test_existing_device_event_sync_call_count_is_unchanged(self):
        relative = "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/kv_transfer.py"
        after = (ROOT / relative).read_text()

        def count(source):
            return sum(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "synchronize"
                for n in ast.walk(ast.parse(source))
            )

        # The release baseline contains these two existing readiness waits.
        self.assertEqual(count(after), 2)
        helper = ast.parse(MODULE_PATH.read_text())
        self.assertFalse(
            any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr in ("synchronize", "item", "cpu", "npu")
                for n in ast.walk(helper)
            )
        )


if __name__ == "__main__":
    unittest.main()
