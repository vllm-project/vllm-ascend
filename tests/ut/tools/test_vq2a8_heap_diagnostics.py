# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import reproduce_vq2a8_heap as repro
from tools import serve_vq2a8 as serve

REPO = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("heap_diagnostics", REPO / "vllm_ascend/worker/v2/diagnostics.py")
diagnostics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostics)


@pytest.fixture
def trace(tmp_path):
    instance = diagnostics.WorkerDiagnostics(tmp_path, rank=0)
    yield instance
    instance.events.close()
    instance.faults.close()


def scheduler(counts=(1, 8191), computed=(16385, 8191), output=(2, 0)):
    return SimpleNamespace(
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["decode", "prefill"], num_computed_tokens=computed, num_output_tokens=output
        ),
        num_scheduled_tokens=dict(zip(("decode", "prefill"), counts)),
        total_num_scheduled_tokens=sum(counts),
        new_block_ids_to_zero=[2, 3, 12207],
    )


def test_exact_crash_shape_and_false_positives():
    record = diagnostics.scheduler_record(scheduler())
    assert record["mixed_1_8191"] and record["total_tokens"] == 8192
    assert record["zero_blocks"] == {"count": 3, "min": 2, "max": 12207}
    assert not diagnostics.scheduler_record(scheduler(output=(0, 0)))["mixed_1_8191"]
    assert not diagnostics.scheduler_record(scheduler(computed=(16385, 0)))["mixed_1_8191"]
    assert not diagnostics.scheduler_record(scheduler(counts=(1, 8190)))["mixed_1_8191"]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"directory": "/tmp/d", "synchronize": "false"},
        {"directory": "relative", "synchronize": False},
        {"directory": "/tmp/d", "synchronize": False, "unknown": 1},
    ],
)
def test_invalid_diagnostic_options_fail_before_worker_hooks(options):
    with pytest.raises(ValueError):
        diagnostics.validate_options(options)


class Counts:
    def __getitem__(self, index):
        return [[2, 4], [1, 3]][index[0]][index[1]]


def tables():
    return SimpleNamespace(
        max_num_reqs=2,
        num_kv_cache_groups=2,
        num_blocks=SimpleNamespace(np=Counts()),
        blocks_per_kv_block=[2, 1],
        block_tables=[SimpleNamespace(gpu=SimpleNamespace(shape=(2, 8))) for _ in range(2)],
    )


def test_append_checks_expanded_rows_before_device_write():
    updates = diagnostics.check_append(tables(), 20, 1, ([2, 3], [4]), False)
    assert updates[0] == {"group": 0, "start": 4, "end": 8, "capacity": 8}
    with pytest.raises(ValueError, match="overflow"):
        diagnostics.check_append(tables(), 20, 1, ([2, 3, 4], [4]), False)
    # Overwrite starts at zero rather than the previous request's count.
    diagnostics.check_append(tables(), 20, 1, ([2, 3, 4], [4]), True)


@pytest.mark.parametrize(
    "index,ids", [(2, ([1], [2])), (-1, ([1], [2])), (0, ([1],)), (0, ([-1], [2])), (0, ([20], [2]))]
)
def test_append_rejects_bad_request_group_or_physical_block(index, ids):
    with pytest.raises(ValueError):
        diagnostics.check_append(tables(), 20, index, ids, False)


def test_gather_rejects_bad_mapping_counts_and_padding():
    diagnostics.check_gather([1], [[2, 4]], [4], 2, 2)
    for indices, counts, padded in [
        ([-1], [[2, 4]], 1),
        ([2], [[2, 4]], 1),
        ([1], [[2, 5]], 1),
        ([1], [[2, -1]], 1),
        ([1], [[2, 4]], 3),
    ]:
        with pytest.raises(ValueError):
            diagnostics.check_gather(indices, counts, [4], padded, 2)


def test_slot_boundary_with_8191_offset_and_empty_padding():
    # One decode, then a continuation starting at 8191, plus an empty padded row.
    diagnostics.check_slots(
        [0, 1, -1], [0, 1, 4, 4], [16385, 8191, 8192, 8193], [[513, 257], [1, 1]], [32, 1], [True, False], 8192
    )
    with pytest.raises(ValueError, match="beyond assigned"):
        diagnostics.check_slots([0], [0, 1], [8192], [[256]], [32], [True], 8192)
    with pytest.raises(ValueError, match="token range"):
        diagnostics.check_slots([0], [0, 8193], [0], [[1]], [32], [True], 8192)


def test_hooks_are_inactive_during_warmup_and_flush_errors(trace):
    calls = []
    owner = SimpleNamespace(run=lambda value: calls.append(value))

    def reject(arguments):
        raise ValueError("bad metadata")

    trace.wrap(owner, "run", "gather", reject)
    owner.run(1)  # Startup/graph capture bypasses the instrumentation.
    assert calls == [1]
    with pytest.raises(ValueError, match="bad metadata"), trace.execution(scheduler(counts=(1, 2))):
        owner.run(2)
    assert not trace.active and calls == [1]
    events = [json.loads(line) for line in Path(trace.events.name).read_text().splitlines()]
    assert [(event["phase"], event["event"]) for event in events][-2:] == [
        ("gather", "error"),
        ("execute_model", "error"),
    ]
    assert "bad metadata" in Path(trace.faults.name).read_text()


def test_sync_is_opt_in_and_surrounds_the_actual_call(trace):
    calls = []
    trace.sync = lambda: calls.append("sync")
    trace.active = True
    owner = SimpleNamespace(run=lambda: calls.append("run"))
    trace.wrap(owner, "run", "gather")
    owner.run()
    assert calls == ["run"]
    calls.clear()
    trace.synchronize = True
    owner.run()
    assert calls == ["sync", "run", "sync"]


class MetadataTensor:
    """Metadata transport double; does not simulate NPU numerical execution."""

    def __init__(self, values):
        self.values = values
        self.shape = (len(values), len(values[0])) if values and isinstance(values[0], list) else (len(values),)
        self.dtype = "int32"
        self.device = "npu"
        self.reads = 0

    def stride(self):
        return (self.shape[1], 1) if len(self.shape) == 2 else (1,)

    def data_ptr(self):
        return id(self)

    def cpu(self):
        self.reads += 1
        return self

    def tolist(self):
        return self.values


def instrumented_runner(trace):
    table = tables()
    counts = MetadataTensor([[2, 4], [1, 3]])
    table.num_blocks.gpu = counts
    table.num_blocks.cpu = counts
    table.num_blocks.pool = SimpleNamespace(_uva_bufs=[])
    table.kernel_block_sizes = [32, 32]
    table.slot_mapping_enabled = [True, True]
    table.max_num_batched_tokens = 8192
    table.block_tables = [SimpleNamespace(gpu=MetadataTensor([[0] * 8] * 2)) for _ in range(2)]
    table.input_block_tables = [entry.gpu for entry in table.block_tables]
    calls = []
    table.append_block_ids = lambda req_index, new_block_ids, overwrite: calls.append("append")
    table.apply_staged_writes = lambda: calls.append("apply")
    table.gather_block_tables = lambda idx_mapping, num_reqs_padded, out=None, out_ptrs=None: calls.append("gather")
    table.compute_slot_mappings = lambda idx_mapping, query_start_loc, positions, num_tokens_padded, out=None: None
    runner = SimpleNamespace(
        block_tables=table,
        kv_cache_config=SimpleNamespace(num_blocks=20),
        kv_block_zeroer=SimpleNamespace(zero_block_ids=lambda block_ids: calls.append("zero")),
        model=SimpleNamespace(forward=lambda: None),
        **{name: lambda: None for name in ("add_requests", "update_requests", "prepare_inputs", "prepare_attn")},
    )
    trace.install(runner)
    return runner, calls


def test_installed_hooks_do_not_read_device_metadata_in_trace_mode(trace):
    runner, calls = instrumented_runner(trace)
    indices = MetadataTensor([1])
    with trace.execution(scheduler(counts=(1, 2))):
        runner.block_tables.append_block_ids(1, ([2, 3], [4]), False)
        runner.block_tables.gather_block_tables(indices, 2)
        runner.kv_block_zeroer.zero_block_ids([1, 19])
    assert calls == ["append", "gather", "zero"]
    assert indices.reads == runner.block_tables.num_blocks.gpu.reads == 0


def test_installed_sync_hook_rejects_stale_counts_before_gather(trace):
    runner, calls = instrumented_runner(trace)
    trace.synchronize = True
    trace.sync = lambda: None
    runner.block_tables.num_blocks.gpu.values[0][1] = 3
    with pytest.raises(ValueError, match="Stale block count"), trace.execution(scheduler(counts=(1, 2))):
        runner.block_tables.gather_block_tables(MetadataTensor([1]), 2)
    assert calls == []


def test_worker_records_graph_replay_and_separate_sampling_rpc(trace, monkeypatch):
    class BaseWorker:
        def execute_model(self, output):
            return self.model_runner.cudagraph_manager.run_fullgraph(None)

        def sample_tokens(self, grammar):
            assert self.diagnostics.active
            if grammar == "fail":
                raise RuntimeError("sampler failed")
            return "sampled"

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.worker", SimpleNamespace(NPUWorker=BaseWorker))
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2.diagnostics", diagnostics)
    spec = importlib.util.spec_from_file_location(
        "diagnostic_worker_test", REPO / "vllm_ascend/worker/v2/diagnostic_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    worker = object.__new__(module.DiagnosticNPUWorker)
    worker.diagnostics = trace
    worker.model_runner = SimpleNamespace(cudagraph_manager=SimpleNamespace(run_fullgraph=lambda desc: "graph"))
    monkeypatch.setattr(trace, "enable_faults", lambda: None)
    monkeypatch.setattr(trace, "snapshot_runtime", lambda label: None)
    assert worker.execute_model(scheduler(counts=(1, 2))) == "graph"
    assert worker.sample_tokens(None) == "sampled"
    with pytest.raises(RuntimeError, match="sampler failed"):
        worker.sample_tokens("fail")
    assert not trace.active and trace.step == 1
    events = [json.loads(line) for line in Path(trace.events.name).read_text().splitlines()]
    assert any(event["phase"] == "decode_graph" and event["event"] == "end" for event in events)
    assert events[-1]["phase"] == "sample_tokens" and events[-1]["event"] == "error"


@pytest.fixture
def runtime(tmp_path):
    return {
        "port": 8003,
        "model_path": "/models/vq2a8",
        "diagnostics": {"directory": str(tmp_path / "traces"), "synchronize": False},
        "serving_config": {
            "tensor_parallel_size": 4,
            "data_parallel_size": 1,
            "expert_parallel_size": 4,
            "max_num_batched_tokens": 8192,
            "max_num_seqs": 64,
            "max_model_len": 136192,
            "enable_prefix_caching": False,
            "block_size": 32,
        },
    }


def client_args(tmp_path, runtime, *options):
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps(runtime))
    return repro.parse_args(["--runtime-record", str(path), "--output", str(tmp_path / "run"), *options])


def test_reproduction_plan_preserves_order_request_count_and_official_dataset(tmp_path, runtime):
    args = client_args(tmp_path, runtime, "--scenario", "4k-then16k", "--concurrencies", "1", "64")
    points = repro.plan(args, runtime)
    formal = [point for point in points if not point["warmup"]]
    assert [(p["input_tokens"], p["num_prompts"], p["output_tokens"]) for p in formal] == [
        (4096, 4, 2048),
        (4096, 256, 2048),
        (16384, 4, 1024),
        (16384, 256, 1024),
    ]
    assert all(p["command"][p["command"].index("--dataset-name") + 1] == "prefix_repetition" for p in points)


def test_pc90_warms_only_prefix_and_rejects_disabled_cache(tmp_path, runtime):
    args = client_args(tmp_path, runtime, "--scenario", "128k-p90", "--concurrencies", "2")
    with pytest.raises(ValueError, match="enable_prefix_caching"):
        repro.load_runtime(args)
    runtime["serving_config"]["enable_prefix_caching"] = True
    args = client_args(tmp_path, runtime, "--scenario", "128k-p90", "--concurrencies", "2")
    points = repro.plan(args, repro.load_runtime(args))
    assert points[0]["input_tokens"] == 117964 and points[0]["output_tokens"] == 1
    assert points[1]["input_tokens"] == 131072 and points[1]["num_prompts"] == 8


def test_partial_summary_survives_benchmark_failure(tmp_path, runtime, monkeypatch):
    args = client_args(tmp_path, runtime, "--concurrencies", "2")
    monkeypatch.setattr(
        repro,
        "read_json_http",
        lambda base, endpoint, method="GET": (
            {"data": [{"id": "vq2a8", "root": runtime["model_path"]}]}
            if endpoint == "/v1/models"
            else {"success": True}
        ),
    )

    def execute(point, timeout):
        summary = json.loads((args.output / "summary.json").read_text())
        assert summary["points"][-1]["status"] == "running"
        if not point["warmup"]:
            assert summary["points"][0]["status"] == "passed"
            raise RuntimeError("worker aborted")
        return {"completed": 1, "failed": 0}

    monkeypatch.setattr(repro, "execute_point", execute)
    with pytest.raises(RuntimeError, match="worker aborted"):
        repro.run(args, runtime, repro.plan(args, runtime))
    result = json.loads((args.output / "summary.json").read_text())
    assert result["status"] == "failed"
    assert [p["status"] for p in result["points"]] == ["passed", "failed"]
    assert result["performance_valid"] is False


def test_trace_coverage_excludes_old_events_and_incomplete_tail(tmp_path):
    path = tmp_path / "rank0-pid1.jsonl"
    event = {"phase": "execute_model", "event": "begin", "mixed_1_8191": True, "requests": []}
    line = json.dumps(event) + "\n"
    path.write_text(line)
    offsets = {str(path): path.stat().st_size}
    with path.open("a") as stream:
        stream.write(line + '{"phase":')
    result = repro.trace_coverage(tmp_path, offsets)
    assert result[path.name]["mixed_steps"] == 1


def test_diagnostic_launcher_is_opt_in_and_records_worker_options(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"quantization_config": {"quant_method": "vq2a8", "format": "vq2_mixed_gs32_source", "format_version": 3}}
        )
    )
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    base = ["--model", str(tmp_path)]
    assert "--worker-cls" not in serve.build_command(serve.parse_args(base))
    args = serve.parse_args(base + ["--diagnostics-dir", str(tmp_path / "diag"), "--diagnostics-sync"])
    command = serve.build_command(args)
    assert command[command.index("--worker-cls") + 1].endswith("DiagnosticNPUWorker")
    config = json.loads(command[command.index("--additional-config") + 1])
    assert config["vq2a8_diagnostics"] == {"directory": str(tmp_path / "diag"), "synchronize": True}
    torch_args = serve.parse_args(
        base + ["--diagnostics-dir", str(tmp_path / "diag"), "--diagnostics-sync", "--diagnostics-gather", "torch"]
    )
    torch_command = serve.build_command(torch_args)
    torch_config = json.loads(torch_command[torch_command.index("--additional-config") + 1])
    assert torch_config["vq2a8_diagnostics"]["gather_backend"] == "torch"
    with pytest.raises(ValueError, match="requires --diagnostics-dir"):
        serve.build_command(serve.parse_args(base + ["--diagnostics-gather", "torch"]))
    with pytest.raises(ValueError, match="requires --diagnostics-dir"):
        serve.build_command(serve.parse_args(base + ["--diagnostics-sync"]))
    with pytest.raises(ValueError, match="synchronous scheduling"):
        serve.build_command(serve.parse_args(base + ["--diagnostics-dir", str(tmp_path), "--async-scheduling"]))
