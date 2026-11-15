# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for exact decode boundaries; no model or NPU imports."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import profile_vq2a8_decode as profile


class FakeScheduler:
    def __init__(self, batch=2):
        self.requests = {
            str(index): SimpleNamespace(
                num_prompt_tokens=16, num_computed_tokens=0, num_output_tokens=0, num_preemptions=0
            )
            for index in range(batch)
        }
        self.running = list(self.requests.values())
        self.waiting = []
        self.override = None

    def schedule(self):
        counts = {key: 1 if request.num_output_tokens else 16 for key, request in self.requests.items()}
        result = SimpleNamespace(
            num_scheduled_tokens=counts,
            total_num_scheduled_tokens=sum(counts.values()),
            scheduled_new_reqs=[] if all(r.num_output_tokens for r in self.requests.values()) else [object()],
            scheduled_spec_decode_tokens={},
        )
        if self.override:
            self.override(result)
        for key, count in result.num_scheduled_tokens.items():
            self.requests[key].num_computed_tokens += count
        return result


class FakeExecutor:
    def __init__(self):
        self.profiling = False
        self.events = []
        self.states = [{"rank": rank, "running": True} for rank in range(4)]
        self.stop_states = [{"rank": rank, "saved": True} for rank in range(4)]

    def collective_rpc(self, method, args=()):
        if method is profile.start_worker_profiler:
            self.profiling = True
            self.events.append("start")
            assert args == ("traces",)
            return self.states
        elif method is profile.stop_worker_profiler:
            self.profiling = False
            self.events.append("stop")
            return self.stop_states
        elif method == "synchronize_device":
            self.events.append("sync")
        else:
            pytest.fail(f"Unexpected RPC: {method}")


class FakeEngine:
    def __init__(self):
        self.scheduler = FakeScheduler()
        self.executor = FakeExecutor()
        self.core = SimpleNamespace(
            scheduler=self.scheduler,
            model_executor=self.executor,
            batch_queue=None,
            vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(async_scheduling=False)),
        )
        self.engine_core = SimpleNamespace(engine_core=self.core)
        self.profiled_forwards = []
        self.all_forwards = []
        self.error = False
        self.extra_output = False

    def step(self):
        output = self.scheduler.schedule()
        self.all_forwards.append(output)
        if self.executor.profiling:
            self.profiled_forwards.append(output)
            if self.error:
                raise RuntimeError("device failure")
        for request in self.scheduler.requests.values():
            request.num_output_tokens += 1 + int(self.extra_output and self.executor.profiling)


def test_only_one_complete_decode_iteration_is_profiled():
    engine = FakeEngine()
    original = engine.scheduler.schedule
    result = profile.capture_decode(engine, batch_size=2, warmup_steps=8, num_devices=4, trace_dir="traces")
    assert result["captured_decode_steps"] == 1
    assert result["actual_batch_size"] == 2
    assert result["unprofiled_engine_steps"] == 9  # prefill + eight decodes
    assert len(engine.all_forwards) == 10
    assert len(engine.profiled_forwards) == 1
    assert engine.profiled_forwards[0].num_scheduled_tokens == {"0": 1, "1": 1}
    assert result["before"]["0"]["output_tokens"] == 9
    assert result["after"]["0"]["output_tokens"] == 10
    assert engine.executor.events == ["sync", "start", "sync", "stop"]
    assert engine.scheduler.schedule == original


def test_throughput_excludes_prefill_warmup_and_initial_sync_and_counts_tokens_once():
    engine = FakeEngine()
    original_step, original_rpc = engine.step, engine.executor.collective_rpc
    elapsed = [0.0]

    def step():
        elapsed[0] += 100 if not engine.all_forwards else 2
        original_step()

    def rpc(method, args=()):
        assert method == "synchronize_device"  # No profiler RPC in throughput mode.
        elapsed[0] += 7
        return original_rpc(method, args)

    engine.step, engine.executor.collective_rpc = step, rpc
    original_schedule = engine.scheduler.schedule
    result = profile.measure_decode(engine, batch_size=2, warmup_steps=8, steps=3, clock=lambda: elapsed[0])
    assert result["duration_s"] == 3 * 2 + 7  # Includes the final synchronization RPC.
    assert result["decode_output_tokens"] == 6
    assert result["decode_output_throughput"] == 6 / 13
    assert result["mean_decode_step_ms"] == 13000 / 3
    assert result["prefill_and_warmup_engine_steps"] == 9
    assert result["before"]["0"]["output_tokens"] == 9
    assert result["after"]["0"]["output_tokens"] == 12
    assert engine.scheduler.schedule == original_schedule
    assert not engine.profiled_forwards
    assert engine.executor.events == ["sync", "sync"]


@pytest.mark.parametrize("fault", ["new_prefill", "short_batch", "preemption", "finished", "extra_token", "device"])
def test_throughput_refuses_invalid_decode_windows_and_restores_scheduler(fault):
    engine = FakeEngine()
    engine.scheduler = warmed_scheduler()
    engine.core.scheduler = engine.scheduler
    original_step, original_schedule = engine.step, engine.scheduler.schedule

    def step():
        if fault == "device":
            raise RuntimeError("device failure")
        if fault == "new_prefill":
            engine.scheduler.override = lambda output: output.scheduled_new_reqs.append(object())
        elif fault == "short_batch":
            engine.scheduler.override = lambda output: output.num_scheduled_tokens.pop("0")
        elif fault == "preemption":
            engine.scheduler.override = lambda _: setattr(engine.scheduler.requests["0"], "num_preemptions", 1)
        original_step()
        if fault == "finished":
            engine.scheduler.requests.pop("0")
        elif fault == "extra_token":
            engine.scheduler.requests["0"].num_output_tokens += 1

    engine.step = step
    with pytest.raises(RuntimeError):
        profile.measure_decode(engine, 2, 8, 1)
    assert engine.scheduler.schedule == original_schedule
    assert not engine.profiled_forwards


@pytest.mark.parametrize("fail_second", [False, True])
def test_throughput_repeats_start_with_fresh_requests_and_untimed_prefill(fail_second):
    engine = FakeEngine()
    engine.scheduler.requests.clear()
    engine.scheduler.running.clear()

    def add(request_id, prompt, _params):
        if fail_second and request_id == "throughput-2-1":
            raise RuntimeError("request preparation failed")
        request = SimpleNamespace(
            num_prompt_tokens=len(prompt["prompt_token_ids"]),
            num_computed_tokens=0,
            num_output_tokens=0,
            num_preemptions=0,
        )
        engine.scheduler.requests[request_id] = request
        engine.scheduler.running.append(request)

    def abort(request_ids):
        for key in request_ids:
            engine.scheduler.running.remove(engine.scheduler.requests.pop(key))

    engine.add_request, engine.abort_request = add, abort
    args = SimpleNamespace(batch_size=2, warmup_decode_steps=8, decode_steps=3, repeats=2)
    report = {}
    if fail_second:
        with pytest.raises(RuntimeError, match="request preparation failed"):
            profile.measure_repeats(engine, [list(range(16))] * 2, object(), args, report)
        assert "median_decode_output_throughput" not in report
    else:
        profile.measure_repeats(engine, [list(range(16))] * 2, object(), args, report)
        assert report["median_decode_output_throughput"] > 0
    assert len(report["runs"]) == (1 if fail_second else 2)
    assert all(run["prefill_and_warmup_engine_steps"] == 9 for run in report["runs"])
    assert all(run["decode_output_tokens"] == 6 for run in report["runs"])
    assert not engine.scheduler.requests


def test_throughput_plan_uses_automatic_kv_and_does_not_analyse_traces(tmp_path, monkeypatch):
    output = tmp_path / "throughput"
    args = profile.parse_args(["--variant", "vq2a8", "--mode", "throughput"])
    assert args.kv_cache_mib is None
    assert "kv_cache_memory_bytes" not in profile.engine_options(args)
    assert profile.engine_options(args)["gpu_memory_utilization"] == 0.9
    assert args.decode_steps == 128 and args.repeats == 1
    monkeypatch.setattr(profile, "launch_environment", lambda _: {})
    monkeypatch.setattr(profile, "run", lambda *_: None)
    monkeypatch.setattr(
        profile, "analyse_trace_exports", lambda *_: pytest.fail("throughput invoked profiler analysis")
    )
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    assert profile.main(["--variant", "vq2a8", "--mode", "throughput", "--output-dir", str(output)]) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "complete"
    assert "trace_files" not in report
    assert "prefill" in report["timing_scope"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--decode-steps", "0"],
        ["--decode-steps", "1015"],
        ["--repeats", "0"],
        ["--memory-fraction", "0"],
        ["--memory-fraction", "1.1"],
        ["--memory-fraction", "nan"],
    ],
)
def test_throughput_invalid_measurement_settings(extra):
    with pytest.raises(SystemExit):
        profile.parse_args(["--variant", "vq2a8", "--mode", "throughput", *extra])


def warmed_scheduler():
    scheduler = FakeScheduler()
    for request in scheduler.requests.values():
        request.num_computed_tokens = 24
        request.num_output_tokens = 9
    return scheduler


@pytest.mark.parametrize("case", ["one_token_prefill", "mixed", "incomplete_batch", "speculation", "preemption"])
def test_reject_bad_schedule_before_model_dispatch(case):
    scheduler = warmed_scheduler()
    if case == "one_token_prefill":
        scheduler.requests["0"].num_computed_tokens = 15
    elif case == "mixed":
        scheduler.override = lambda output: output.scheduled_new_reqs.append(object())
    elif case == "incomplete_batch":
        scheduler.override = lambda output: output.num_scheduled_tokens.pop("0")
    elif case == "speculation":
        scheduler.override = lambda output: output.scheduled_spec_decode_tokens.update({"0": [1]})
    else:
        scheduler.override = lambda _: setattr(scheduler.requests["0"], "num_preemptions", 1)
    original = scheduler.schedule
    with pytest.raises(RuntimeError, match="Capture rejected"), profile.decode_guard(scheduler, {"0", "1"}):
        scheduler.schedule()
    assert scheduler.schedule == original


def test_reject_second_step_inside_capture():
    scheduler = warmed_scheduler()
    with profile.decode_guard(scheduler, {"0", "1"}):
        scheduler.schedule()
        with pytest.raises(RuntimeError, match="More than 1"):
            scheduler.schedule()


@pytest.mark.parametrize("fault", ["device", "missing_profiler_rank", "failed_profiler", "failed_stop", "extra_token"])
def test_capture_failure_still_stops_profiler_and_restores_scheduler(fault):
    engine = FakeEngine()
    original = engine.scheduler.schedule
    if fault == "device":
        engine.error = True
    elif fault == "missing_profiler_rank":
        engine.executor.states.pop()
    elif fault == "failed_profiler":
        engine.executor.states[0]["running"] = False
    elif fault == "failed_stop":
        engine.executor.stop_states[0]["saved"] = False
    else:
        engine.extra_output = True
    with pytest.raises(RuntimeError):
        profile.capture_decode(engine, 2, 8, 4, "traces")
    assert engine.executor.events[-1] == "stop"
    assert not engine.executor.profiling
    assert engine.scheduler.schedule == original


def test_preemption_during_warmup_does_not_start_profiler():
    engine = FakeEngine()
    engine.scheduler.requests["0"].num_preemptions = 1
    with pytest.raises(RuntimeError, match="preemption"):
        profile.capture_decode(engine, 2, 8, 4, "traces")
    assert engine.executor.events == []


def test_async_batch_queue_is_rejected():
    engine = FakeEngine()
    engine.core.batch_queue = []
    with pytest.raises(RuntimeError, match="synchronous"):
        profile.capture_decode(engine, 2, 8, 4, "traces")


@pytest.mark.parametrize("variant", ["baseline", "vq2a8"])
def test_plan_preserves_real_weights_graph_mode_and_tp_layout(variant):
    args = profile.parse_args(["--variant", variant, "--devices", "0,1", "--batch-size", "1"])
    options = profile.engine_options(args)
    assert options["tensor_parallel_size"] == 2
    assert options["data_parallel_size"] == 1
    assert options["enable_expert_parallel"]
    assert options["load_format"] == "safetensors"
    assert options["speculative_config"] is None
    assert not options["async_scheduling"]
    assert not options["enable_prefix_caching"]
    assert options["compilation_config"]["cudagraph_mode"] == "FULL_DECODE_ONLY"
    assert "profiler_config" not in options  # Avoid vLLM's automatic per-forward profiler hook.
    assert options["additional_config"]["multistream_dsv4_dsa_overlap"] is (variant == "baseline")
    assert options["additional_config"]["multistream_overlap_shared_expert"] is (variant == "baseline")
    if variant == "vq2a8":
        assert options["quantization"] == "vq2a8"
        assert "vq2a8" not in options["additional_config"]
        expected_model = Path(
            "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero"
        )
    else:
        assert "quantization" not in options
        assert options["additional_config"]["multistream_overlap_shared_expert"]
        expected_model = Path("/mnt/share/g00872988/DeepSeek-V4-Flash-0731")
    assert args.model == expected_model
    assert Path(options["model"]) == expected_model.resolve()


@pytest.mark.parametrize("dsa_overlap", [False, True])
@pytest.mark.parametrize("shared_overlap", [False, True])
def test_baseline_ablation_choices_are_explicit_in_plan(dsa_overlap, shared_overlap, capsys):
    profile.main(
        [
            "--variant",
            "baseline",
            "--dsa-overlap" if dsa_overlap else "--no-dsa-overlap",
            "--shared-expert-overlap" if shared_overlap else "--no-shared-expert-overlap",
            "--dry-run",
        ]
    )
    additional = json.loads(capsys.readouterr().out)["engine_options"]["additional_config"]
    assert additional["multistream_dsv4_dsa_overlap"] is dsa_overlap
    assert additional["multistream_overlap_shared_expert"] is shared_overlap


def test_vq2a8_can_opt_in_to_dsa_without_enabling_shared_overlap():
    args = profile.parse_args(["--variant", "vq2a8", "--dsa-overlap"])
    additional = profile.engine_options(args)["additional_config"]
    assert additional["multistream_dsv4_dsa_overlap"] is True
    assert additional["multistream_overlap_shared_expert"] is False


def test_vq2a8_rejects_shared_overlap_before_initializing_runtime():
    with pytest.raises(SystemExit):
        profile.parse_args(["--variant", "vq2a8", "--shared-expert-overlap"])


@pytest.mark.parametrize("mode", ["profile", "throughput"])
def test_vq2a8_preflight_uses_the_same_overlap_and_topology(monkeypatch, mode):
    args = profile.parse_args(["--variant", "vq2a8", "--devices", "0,1", "--dsa-overlap", "--mode", mode])
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=object))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", SimpleNamespace(EngineArgs=object))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.llm_engine", SimpleNamespace(LLMEngine=object))
    monkeypatch.setitem(sys.modules, "vllm.v1.executor", SimpleNamespace(Executor=object))
    monkeypatch.setattr(profile.serve, "check_native_dependencies", lambda: None)
    monkeypatch.setattr(profile.serve, "build_command", lambda _: None)

    def check(preflight):
        assert preflight.dsa_overlap is True
        assert preflight.ep_size == args.num_devices
        assert preflight.max_num_seqs == args.max_num_seqs
        assert preflight.max_model_len == args.max_model_len
        assert preflight.max_num_batched_tokens == args.max_num_batched_tokens
        assert preflight.kv_cache_mib == args.kv_cache_mib
        assert preflight.memory_fraction == args.memory_fraction
        assert preflight.dspark is False
        raise RuntimeError("checked preflight without loading the model")

    monkeypatch.setattr(profile.serve, "build_command", check)
    with pytest.raises(RuntimeError, match="checked preflight"):
        profile.run(args, {})


@pytest.mark.parametrize(
    "extra", [["--devices", "0,00"], ["--devices", "0,1,2"], ["--batch-size", "65"], ["--warmup-decode-steps", "0"]]
)
def test_invalid_settings(extra):
    with pytest.raises(SystemExit):
        profile.parse_args(["--variant", "baseline", *extra])


def test_dry_run_needs_no_model_or_runtime_and_creates_no_files(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(profile, "run", lambda *_: pytest.fail("dry run loaded a model"))
    output = tmp_path / "absent"
    assert profile.main(["--variant", "vq2a8", "--output-dir", str(output), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "planned"
    assert not output.exists()


def test_prompt_identity_and_exact_length():
    baseline = profile.parse_args(["--variant", "baseline", "--input-tokens", "16", "--batch-size", "2"])
    quantized = profile.parse_args(["--variant", "vq2a8", "--input-tokens", "16", "--batch-size", "2"])
    config = {"vocab_size": 12, "bos_token_id": 0, "eos_token_id": [1, 2], "pad_token_id": 3}
    prompts = profile.make_prompts(config, baseline)
    assert prompts == profile.make_prompts(config, quantized)
    assert [len(prompt) for prompt in prompts] == [16, 16]
    assert not {0, 1, 2, 3}.intersection(token for prompt in prompts for token in prompt)


def test_missing_request_during_warmup_is_not_profiled():
    scheduler = warmed_scheduler()
    scheduler.requests.pop("0")
    with pytest.raises(RuntimeError, match="finished/disappeared"):
        profile.ready_for_decode(scheduler, {"0", "1"}, 8)


def test_never_ready_batch_stops_without_capture(monkeypatch):
    engine = FakeEngine()
    engine.scheduler.waiting = [object()]
    monkeypatch.setattr(profile, "MAX_WARMUP_STEPS", 3)
    with pytest.raises(RuntimeError, match="step limit"):
        profile.capture_decode(engine, 2, 8, 4, "traces")
    assert len(engine.all_forwards) == 3
    assert engine.executor.events == []


def test_missing_or_empty_rank_trace_is_not_success(tmp_path):
    with pytest.raises(RuntimeError, match="one Ascend profiler trace"):
        profile.verify_trace_exports(tmp_path, 2)
    for rank in range(2):
        output = tmp_path / "traces" / f"rank{rank}_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
        output.mkdir(parents=True)
        (output / "trace_view.json").write_text('{"traceEvents": []}' if rank == 0 else "")
    with pytest.raises(RuntimeError, match="Missing/empty"):
        profile.verify_trace_exports(tmp_path, 2)
    (output / "trace_view.json").write_text('{"traceEvents": []}')
    assert len(profile.verify_trace_exports(tmp_path, 2)) == 2


def test_failed_run_writes_failed_summary(tmp_path, monkeypatch):
    output = tmp_path / "run"
    monkeypatch.setattr(profile, "launch_environment", lambda _: {})

    def fail(*_):
        raise RuntimeError("capture rejected")

    monkeypatch.setattr(profile, "run", fail)
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    with pytest.raises(RuntimeError, match="capture rejected"):
        profile.main(["--variant", "baseline", "--output-dir", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert "capture rejected" in summary["error"]


def test_refuses_to_mix_old_results(tmp_path):
    (tmp_path / "keep.json").write_text("old data")
    with pytest.raises(FileExistsError):
        profile.main(["--variant", "baseline", "--output-dir", str(tmp_path)])
    assert (tmp_path / "keep.json").read_text() == "old data"


@pytest.fixture
def npu_profiler_api(monkeypatch):
    """Model the schedule boundary and daemon restriction without NPU imports."""
    events = []
    instances = []
    actions = SimpleNamespace(NONE=0, RECORD=2, RECORD_AND_SAVE=3)

    def schedule(wait, warmup, active, repeat):
        assert (wait, warmup, active, repeat) == (0, 0, 1, 1)
        return lambda step: actions.RECORD_AND_SAVE if step == 0 else actions.NONE

    def handler(trace_dir, worker_name, analyse_flag=True):
        events.append((trace_dir, worker_name))

        def on_ready(_):
            if analyse_flag:
                pytest.fail("Parsing attempted inside a daemon TP worker")
            events.append("raw_saved")

        return on_ready

    class Profiler:
        def __init__(self, **kwargs):
            self.options = kwargs
            self.step_num = 0
            self.current_action = kwargs.get("schedule", lambda _: actions.RECORD)(0)
            self.stopped = True
            instances.append(self)

        def start(self):
            events.append("start")
            self.stopped = False

        def step(self):
            assert not self.stopped
            events.append("profiler_step")
            self.step_num += 1
            self.current_action = self.options["schedule"](self.step_num)
            self.options["on_trace_ready"](self)

        def stop(self):
            events.append("stop")
            if self.current_action != actions.NONE:
                events.append("incomplete_schedule_warning")
            self.stopped = True

    api = SimpleNamespace(
        profile=Profiler,
        schedule=schedule,
        tensorboard_trace_handler=handler,
        _ExperimentalConfig=lambda **kwargs: kwargs,
        ProfilerActivity=SimpleNamespace(CPU="cpu", NPU="npu"),
        ProfilerLevel=SimpleNamespace(Level1=1),
        ExportType=SimpleNamespace(Text="text"),
        AiCMetrics=SimpleNamespace(PipeUtilization="pipe"),
        ProfilerAction=actions,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(profiler=api))
    return SimpleNamespace(events=events, instances=instances)


def test_worker_saves_raw_data_and_finishes_schedule_without_online_analysis(npu_profiler_api):
    worker = SimpleNamespace(rank=2, profiler=None)
    assert profile.start_worker_profiler(worker, "traces") == {"rank": 2, "running": True}
    assert worker.profiler is None  # No pre-forward automatic step() by vLLM.
    raw = npu_profiler_api.instances[0]
    assert raw.options["activities"] == ["cpu", "npu"]
    assert profile.stop_worker_profiler(worker) == {"rank": 2, "saved": True}
    assert npu_profiler_api.events == [("traces", "rank2"), "start", "profiler_step", "raw_saved", "stop"]
    assert not hasattr(worker, "_decode_profiler")
    assert profile.stop_worker_profiler(worker) == {"rank": 2, "saved": False}


def test_worker_rejects_overlapping_profiler(npu_profiler_api):
    worker = SimpleNamespace(rank=0, profiler=object())
    with pytest.raises(RuntimeError, match="overlapping"):
        profile.start_worker_profiler(worker, "traces")
    assert not npu_profiler_api.instances


def test_worker_finalization_error_still_stops_and_releases_profiler(npu_profiler_api, monkeypatch):
    worker = SimpleNamespace(rank=0, profiler=None)
    profile.start_worker_profiler(worker, "traces")

    def fail_step():
        raise RuntimeError("raw finalization failed")

    monkeypatch.setattr(worker._decode_profiler, "step", fail_step)
    with pytest.raises(RuntimeError, match="raw finalization failed"):
        profile.stop_worker_profiler(worker)
    assert "stop" in npu_profiler_api.events
    assert not hasattr(worker, "_decode_profiler")


@pytest.mark.parametrize("missing_rank", [None, 1])
def test_offline_analysis_precedes_export_validation(tmp_path, monkeypatch, missing_rank):
    directories = [tmp_path / "traces" / f"rank{rank}_ascend_pt" for rank in range(2)]
    for directory in directories:
        (directory / "FRAMEWORK").mkdir(parents=True)
    analysed = []

    def analyse(path):
        assert not profile.multiprocessing.current_process().daemon
        directory = Path(path)
        analysed.append(directory)
        if missing_rank is not None and directory == directories[missing_rank]:
            return  # torch_npu can swallow analysis failures; must not report success.
        output = directory / "ASCEND_PROFILER_OUTPUT"
        output.mkdir()
        (output / "trace_view.json").write_text('{"traceEvents": []}')

    monkeypatch.setitem(sys.modules, "torch_npu.profiler.profiler", SimpleNamespace(analyse=analyse))
    if missing_rank is None:
        assert len(profile.analyse_trace_exports(tmp_path, 2)) == 2
    else:
        with pytest.raises(RuntimeError, match="Missing/empty"):
            profile.analyse_trace_exports(tmp_path, 2)
    assert analysed == directories


def test_offline_analysis_rejects_daemon_before_importing_npu(tmp_path, monkeypatch):
    monkeypatch.setattr(profile.multiprocessing, "current_process", lambda: SimpleNamespace(daemon=True))
    with pytest.raises(RuntimeError, match="outside daemon"):
        profile.analyse_trace_exports(tmp_path, 4)


def test_analysis_failure_preserves_successful_capture_for_offline_recovery(tmp_path, monkeypatch):
    output = tmp_path / "run"
    events = []
    monkeypatch.setattr(profile, "launch_environment", lambda _: {})
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)

    def run(_, report):
        report.update(captured_decode_steps=1, capture_status="complete")
        events.append("capture_and_shutdown")

    def analyse(*_):
        assert events == ["capture_and_shutdown"]
        persisted = json.loads((output / "summary.json").read_text())
        assert persisted["capture_status"] == "complete"
        assert persisted["analysis_status"] == "running"
        raise RuntimeError("offline analysis failed")

    monkeypatch.setattr(profile, "run", run)
    monkeypatch.setattr(profile, "analyse_trace_exports", analyse)
    with pytest.raises(RuntimeError, match="offline analysis failed"):
        profile.main(["--variant", "baseline", "--output-dir", str(output)])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["capture_status"] == "complete"
    assert summary["captured_decode_steps"] == 1
    assert summary["analysis_status"] == "failed"
