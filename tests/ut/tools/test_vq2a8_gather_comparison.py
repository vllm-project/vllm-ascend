# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import json
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tools import compare_vq2a8_gather as compare

REPO = Path(__file__).resolve().parents[3]


def load_worker_module(name):
    spec = importlib.util.spec_from_file_location(name, REPO / f"vllm_ascend/worker/v2/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("custom_output", [False, True])
def test_reference_preserves_valid_cells_tails_padding_and_storage(custom_output):
    reference = load_worker_module("gather_reference")
    widths = (34, 8193, 1064)
    counts = torch.tensor([[0, 34, 1, 2], [1, 8191, 2, 0], [0, 1064, 1, 513]], dtype=torch.int32)
    sources = [torch.arange(4 * width, dtype=torch.int32).reshape(4, width) for width in widths]
    defaults = [torch.full_like(source, -17) for source in sources]
    output = [torch.full_like(source, -23) for source in sources] if custom_output else defaults
    expected = [table.clone() for table in output]
    original_sources = [source.clone() for source in sources]
    indices = torch.tensor([3, 1], dtype=torch.int32)
    for group in range(len(widths)):
        for row, req in enumerate(indices.tolist()):
            count = int(counts[group, req])
            expected[group][row, :count] = sources[group][req, :count]
        expected[group][2].zero_()
    tables = SimpleNamespace(
        num_kv_cache_groups=len(widths),
        block_tables=[SimpleNamespace(gpu=source) for source in sources],
        num_blocks=SimpleNamespace(gpu=counts),
        input_block_tables=defaults,
    )
    pointers = [table.data_ptr() for table in output]
    result = reference.torch_gather_block_tables(
        tables,
        indices,
        3,
        out=tuple(output) if custom_output else None,
        out_ptrs=torch.tensor(pointers) if custom_output else None,
    )
    for group, actual in enumerate(result):
        assert actual.data_ptr() == pointers[group]
        assert actual.shape == (3, widths[group])
        assert torch.equal(output[group], expected[group])
        assert torch.equal(sources[group], original_sources[group])
        if custom_output:
            assert torch.all(defaults[group] == -17)


def test_reference_zero_requests_and_zero_groups():
    reference = load_worker_module("gather_reference")
    output = torch.full((4, 8), -1, dtype=torch.int32)
    tables = SimpleNamespace(num_kv_cache_groups=1, input_block_tables=[output])
    result = reference.torch_gather_block_tables(tables, torch.empty(0, dtype=torch.int32), 2)
    assert result[0].data_ptr() == output.data_ptr()
    assert torch.all(output[:2] == 0) and torch.all(output[2:] == -1)
    assert reference.torch_gather_block_tables(SimpleNamespace(num_kv_cache_groups=0), None, 0) == ()


def test_fatal_dump_focuses_current_thread_and_manual_dump_keeps_all(tmp_path, monkeypatch):
    diagnostics = load_worker_module("diagnostics")
    calls = []
    monkeypatch.setattr(diagnostics.faulthandler, "enable", lambda **kw: calls.append(("fatal", kw)))
    monkeypatch.setattr(diagnostics.faulthandler, "register", lambda sig, **kw: calls.append((sig, kw)))
    trace = diagnostics.WorkerDiagnostics(tmp_path, rank=0)
    try:
        trace.enable_faults()
        assert calls[0][1]["all_threads"] is False
        assert calls[1][0] == signal.SIGUSR2 and calls[1][1]["all_threads"] is True
        diagnostics.validate_options({"directory": str(tmp_path), "synchronize": True, "gather_backend": "torch"})
        with pytest.raises(ValueError, match="gather_backend"):
            diagnostics.validate_options({"directory": str(tmp_path), "synchronize": True, "gather_backend": "bad"})
    finally:
        trace.events.close()
        trace.faults.close()


def test_torch_backend_is_installed_on_instance_and_records_validated_inputs(tmp_path, monkeypatch):
    diagnostics = load_worker_module("diagnostics")
    reference = load_worker_module("gather_reference")
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.v2.gather_reference", reference)
    source = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    destination = torch.full_like(source, -1)
    counts = torch.tensor([[2, 4, 0, 0]], dtype=torch.int32)
    tables = SimpleNamespace(
        max_num_reqs=4,
        num_kv_cache_groups=1,
        max_num_batched_tokens=8192,
        block_tables=[SimpleNamespace(gpu=source)],
        input_block_tables=[destination],
        num_blocks=SimpleNamespace(gpu=counts, cpu=counts, np=counts.numpy(), pool=SimpleNamespace(_uva_bufs=[])),
        block_table_ptrs=torch.tensor([source.data_ptr()]),
        input_block_table_ptrs=torch.tensor([destination.data_ptr()]),
        block_table_strides=torch.tensor([8]),
        kernel_block_sizes=[32],
        slot_mapping_enabled=[True],
        append_block_ids=lambda req_index, new_block_ids, overwrite: None,
        apply_staged_writes=lambda: None,
        compute_slot_mappings=lambda: None,
    )

    def original_gather(idx_mapping, num_reqs_padded, out=None, out_ptrs=None):
        raise AssertionError("The original gather must not run in the torch variant")

    tables.gather_block_tables = original_gather
    runner = SimpleNamespace(
        block_tables=tables,
        kv_cache_config=SimpleNamespace(num_blocks=20),
        kv_block_zeroer=None,
        model=SimpleNamespace(forward=lambda: None),
        **{name: lambda: None for name in ("add_requests", "update_requests", "prepare_inputs", "prepare_attn")},
    )
    trace = diagnostics.WorkerDiagnostics(tmp_path, 0, synchronize=True, sync=lambda: None, gather_backend="torch")
    try:
        trace.install(runner)
        trace.active = trace.mixed_step = True
        tables.gather_block_tables(torch.tensor([1, 0], dtype=torch.int32), 3)
        assert torch.equal(destination[0, :4], source[1, :4])
        assert torch.all(destination[0, 4:] == -1) and torch.all(destination[2] == 0)
        events = [json.loads(line) for line in Path(trace.events.name).read_text().splitlines()]
        assert events[0]["gather_backend"] == "torch"
        validated = next(event for event in events if event["event"] == "validated")
        assert validated["indices"] == [1, 0] and validated["counts"] == [[4, 2]]
        assert validated["source_ptrs"] == validated["expected_source_ptrs"]
        assert validated["destination_ptrs"] == validated["expected_destination_ptrs"]
        assert validated["strides"] == validated["expected_strides"]
        assert events[-1]["event"] == "end"
    finally:
        trace.events.close()
        trace.faults.close()


def test_commands_hold_workload_and_configuration_constant(tmp_path):
    args = compare.parse_args(["--output", str(tmp_path / "run")])
    left = compare.commands(args, "triton")
    right = compare.commands(args, "torch")
    for original, reference in zip(left, right):
        assert [value.replace("triton", "BACKEND") for value in original] == [
            value.replace("torch", "BACKEND") for value in reference
        ]
    assert "--diagnostics-sync" in left[0]
    assert left[0][left[0].index("--moe-comm-method") + 1] == "allgather"
    assert left[1][left[1].index("--decode-tokens") + 1] == "1024"
    assert left[1][left[1].index("--concurrencies") + 1 : left[1].index("--concurrencies") + 3] == ["1", "2"]


def test_auto_moe_communication_is_forwarded_to_both_variants():
    args = compare.parse_args(["--moe-comm-method", "auto"])
    for backend in ("triton", "torch"):
        server, _ = compare.commands(args, backend)
        assert server[server.index("--moe-comm-method") + 1] == "auto"


def test_failed_control_still_runs_reference_and_publishes_comparison(tmp_path, monkeypatch):
    order = []

    def run_variant(args, row):
        order.append(row["backend"])
        row.update(
            stage="benchmark",
            status="failed" if row["backend"] == "triton" else "passed",
            backend_verified=True,
            mixed_observed_on_all_ranks=True,
        )

    monkeypatch.setattr(compare, "run_variant", run_variant)
    monkeypatch.setattr(compare.resource, "setrlimit", lambda *args: None)
    run = tmp_path / "run"
    reports = tmp_path / "reports"
    status = compare.main(["--output", str(run), "--report-dir", str(reports)])
    assert status == 1 and order == ["triton", "torch"]
    result = json.loads((run / "summary.json").read_text())
    assert result["status"] == "completed"
    assert result["moe_comm_method"] == "allgather"
    assert "两组 MoE 通信均为 `allgather`" in (reports / "vq2a8-gather-ab-run.md").read_text()
    assert [row["status"] for row in result["runs"]] == ["failed", "passed"]
    assert "支持原 gather 路径参与触发" in (reports / "vq2a8-gather-ab-run.md").read_text()
    result["runs"][0]["backend_verified"] = False
    assert "不能比较目标场景" in compare.interpretation(result["runs"])


def test_cleanup_targets_owned_group_even_if_parent_already_exited(monkeypatch):
    calls = []
    monkeypatch.setattr(compare.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    process = SimpleNamespace(pid=12345, returncode=1, wait=lambda timeout: 1)
    compare.stop_process_group(process)
    assert calls == [(12345, signal.SIGTERM), (12345, signal.SIGKILL)]


def test_startup_failure_still_saves_failure_report(tmp_path, monkeypatch):
    class FailedServer:
        pid = 12345
        returncode = 1

        def poll(self):
            return self.returncode

    monkeypatch.setattr(compare.subprocess, "Popen", lambda *args, **kwargs: FailedServer())
    stopped = []
    monkeypatch.setattr(compare, "stop_process_group", lambda process: stopped.append(process))
    args = compare.parse_args(["--output", str(tmp_path / "run"), "--report-dir", str(tmp_path / "reports")])
    args.port = 0  # Reserve an OS-assigned port without touching a real service.
    args.output.mkdir()
    row = {"backend": "triton", "status": "running"}
    compare.run_variant(args, row)
    assert row["status"] == "failed" and row["stage"] == "startup"
    assert "before readiness" in row["error"]
    assert stopped[-1].pid == 12345
    assert Path(row["report"]).is_file()


def test_cleanup_escalates_after_timeout(monkeypatch):
    calls = []
    waits = []

    def wait(timeout):
        waits.append(timeout)
        if len(waits) == 1:
            raise subprocess.TimeoutExpired("server", timeout)
        return -9

    monkeypatch.setattr(compare.os, "killpg", lambda pid, sig: calls.append(sig))
    compare.stop_process_group(SimpleNamespace(pid=12345, wait=wait))
    assert calls == [signal.SIGTERM, signal.SIGKILL] and len(waits) == 2


def test_request_failure_is_reported_and_reference_still_runs(tmp_path, monkeypatch):
    started = []
    stopped = []

    def launch(command, **kwargs):
        if "tools.serve_vq2a8" in command:
            backend = command[command.index("--diagnostics-gather") + 1]
            started.append(backend)
            return SimpleNamespace(pid=100 + len(started), returncode=None)
        run = Path(command[command.index("--output") + 1]).parent
        backend = run.name
        (run / "direct16k").mkdir()
        (run / "workers").mkdir()
        for rank in range(4):
            (run / "workers" / f"rank{rank}-pid{rank}.jsonl").write_text(
                json.dumps({"phase": "install", "event": "ready", "gather_backend": backend}) + "\n"
            )
        (run / "direct16k/summary.json").write_text(
            json.dumps(
                {
                    "status": "failed" if backend == "triton" else "passed",
                    "mixed_observed_on_all_ranks": True,
                    "points": [],
                    "rank_traces": {},
                }
            )
        )
        return SimpleNamespace(pid=200 + len(started), wait=lambda timeout: int(backend == "triton"))

    monkeypatch.setattr(compare.subprocess, "Popen", launch)
    monkeypatch.setattr(compare, "wait_ready", lambda *args: None)
    monkeypatch.setattr(compare, "stop_process_group", lambda process: stopped.append(process.pid))
    monkeypatch.setattr(compare.resource, "setrlimit", lambda *args: None)
    args = compare.parse_args(["--output", str(tmp_path / "run"), "--report-dir", str(tmp_path / "reports")])
    args.port = 0
    monkeypatch.setattr(compare, "parse_args", lambda argv: args)
    assert compare.main([]) == 1
    assert started == ["triton", "torch"] and stopped == [201, 101, 202, 102]
    result = json.loads((args.output / "summary.json").read_text())
    assert [row["status"] for row in result["runs"]] == ["failed", "passed"]
    assert all(row["backend_verified"] and Path(row["report"]).is_file() for row in result["runs"])
    report = (args.report_dir / "vq2a8-gather-ab-run.md").read_text()
    assert "原实现失败、PyTorch 实现通过" in report and "## triton" in report and "## torch" in report
