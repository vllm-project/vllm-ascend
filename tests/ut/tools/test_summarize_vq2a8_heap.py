# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tools import summarize_vq2a8_heap as summary


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_first_native_failure_survives_large_cascading_error_log(tmp_path):
    path = tmp_path / "serve.log"
    with path.open("w") as stream:
        for _ in range(5000):
            stream.write("normal serving traffic\n")
        stream.write("corrupted size vs. prev_size while consolidating\n")
        stream.write("at_npu::native::OpCommand::Run()\ntriton_async_launch\n")
        for _ in range(5000):
            stream.write("EngineDeadError: request failed\n")
    excerpt = summary.log_excerpt(path)
    assert "L5001: corrupted size" in excerpt
    assert "L5002: at_npu::native::OpCommand::Run()" in excerpt
    assert "L10003: EngineDeadError" in excerpt
    assert len(excerpt) < 20000


def test_official_client_report_keeps_failed_stage_and_uses_actual_point_directory(tmp_path):
    write_json(
        tmp_path / "summary.json",
        {
            "complete": False,
            "completed_points": 1,
            "failed_points": 1,
            "runs": [
                {
                    "case": "16k-1k-p0",
                    "concurrency": 2,
                    "repeat": 1,
                    "status": "failed",
                    "failure": {"stage": "validate_result", "exit_code": 1},
                }
            ],
        },
    )
    directory = tmp_path / "16k-1k-p0_c2_r1"
    directory.mkdir()
    (directory / "bench.log").write_text("request failed at C2\n")
    (directory / "validation.log").write_text("Output token mismatch\n")
    report = summary.render_run(tmp_path)
    assert "validate_result" in report and "request failed at C2" in report
    assert "Output token mismatch" in report
    assert "Worker 概况" not in report


def test_communication_records_survive_large_normal_startup_log(tmp_path):
    path = tmp_path / "serve.log"
    path.write_text("loading weights\n" * 5000 + 'ASCEND_HCCL_PG {"action":"reused","rank":2}\n' + "ready\n" * 5000)
    excerpt = summary.communication_evidence(path)
    assert 'L5001: ASCEND_HCCL_PG {"action":"reused","rank":2}' in excerpt
    assert len(excerpt) < 1024


def test_current_thread_in_middle_survives_report_section_truncation(tmp_path):
    root = tmp_path / "run"
    workers = root / "workers"
    workers.mkdir(parents=True)
    path = workers / "rank0-pid10.faults.log"
    idle = 'Thread 0x111 (most recent call first):\n  File "threading.py", line 1 in wait\n\n'
    path.write_text(
        "Fatal Python error: Segmentation fault\n\n"
        + idle * 100
        + 'Current thread 0x222 (most recent call first):\n  File "block_table.py", line 42 in gather_block_tables\n\n'
        + idle * 100
    )
    report = summary.render_run(root)
    assert "L303: Current thread 0x222" in report
    assert 'L304:   File "block_table.py", line 42 in gather_block_tables' in report
    assert report.index("Current thread 0x222") < report.index("Thread 0x111")


def test_fault_log_without_current_thread_reports_missing_evidence(tmp_path):
    path = tmp_path / "faults.log"
    path.write_text('Fatal Python error: Aborted\nThread 0x111:\n  File "threading.py", line 1 in wait\n')
    excerpt = summary.fault_excerpt(path)
    assert "源文件未找到 Current thread 栈" in excerpt
    assert "Fatal Python error: Aborted" in excerpt
    assert summary.fault_excerpt(tmp_path / "missing.log") == "缺失：missing.log"


def test_current_thread_excerpt_limits_repeated_dumps(tmp_path):
    path = tmp_path / "faults.log"
    path.write_text(
        "".join(
            f"Current thread 0x{index} (most recent call first):\n"
            + '  File "kernel.py", line 1 in launch\n' * (summary.FAULT_THREAD_LINES + 1)
            + "\n"
            for index in range(summary.FAULT_THREAD_LIMIT + 1)
        )
    )
    focus = summary.fault_excerpt(path).split("错误及文件头尾：", 1)[0]
    assert "4 个 Current thread 栈" in focus
    assert "行数上限" in focus
    assert "Current thread 0x3" not in focus
    assert len(focus.encode("utf-8")) < summary.FAULT_THREAD_BYTES + 512


def test_worker_keeps_first_error_last_shape_and_partial_line_counts(tmp_path):
    path = tmp_path / "rank0-pid10.jsonl"
    events = [
        {
            "phase": "execute_model",
            "event": "begin",
            "step": 1,
            "mixed_1_8191": True,
            "requests": [{"scheduled": 1}, {"scheduled": 8191}],
        },
        {"phase": "gather_block_tables", "event": "begin", "step": 1},
        {"phase": "gather_block_tables", "event": "error", "step": 1, "error": "Stale block count"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in events) + '\nnot json\n{"step":')
    result = summary.scan_worker(path)
    assert result["counts"] == {
        "lines": 5,
        "steps_started": 1,
        "mixed_steps": 1,
        "errors": 1,
        "invalid_lines": 1,
        "incomplete_lines": 1,
    }
    assert result["first_error"]["line"] == result["last_event"]["line"] == 3
    assert result["last_step"]["requests"][1]["scheduled"] == 8191
    assert "steps_returned" not in result["counts"]


def test_report_contains_config_failed_client_and_runtime_sources(tmp_path):
    root = tmp_path / "run"
    write_json(
        root / "service-runtime.json",
        {"diagnostics": {"synchronize": True}, "serving_config": {"max_num_batched_tokens": 8192}},
    )
    write_json(
        root / "direct16k/summary.json",
        {
            "status": "failed",
            "error": "worker aborted",
            "points": [{"case": "16k-c2", "status": "failed", "concurrency": 2, "num_prompts": 8}],
        },
    )
    (root / "direct16k/16k-c2").mkdir()
    (root / "direct16k/16k-c2/bench.log").write_text("RuntimeError: engine died\n")
    runtime = {
        "versions": {"triton-ascend": "test-version"},
        "modules": {"vllm.v1.worker.gpu.block_table": "/installed/block_table.py", "vllm.unrelated": "/irrelevant.py"},
    }
    write_json(root / "workers/rank0-pid10.init.runtime.json", runtime)
    write_json(root / "workers/rank1-pid11.init.runtime.json", runtime)
    (root / "workers/rank0-pid10.first_mixed.maps").write_text(
        "1000-2000 r-xp 000000 00:00 1 /cache/triton_launcher.so\n"
        "2000-3000 rw-p 000000 00:00 1 /cache/triton_launcher.so\n"
    )
    output = tmp_path / "report.md"
    summary.main([str(root), "-o", str(output)])
    report = output.read_text()
    for expected in (
        "8192",
        "worker aborted",
        "16k-c2",
        "engine died",
        "test-version",
        "/installed/block_table.py",
        "rank1-pid11.init.runtime.json",
        "triton_launcher.so",
        "缺失 Worker JSONL",
    ):
        assert expected in report
    assert report.count("test-version") == 1
    assert "irrelevant.py" not in report


def test_missing_and_malformed_optional_files_are_reported(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    (root / "service-runtime.json").write_text("{invalid")
    write_json(root / "client/summary.json", {"status": "running", "points": None, "rank_traces": None})
    write_json(root / "workers/rank0-pid1.init.runtime.json", {"modules": None})
    result = summary.render_run(root)
    assert "read_error" in result and "测试点列表格式错误" in result
    assert "缺失：serve.log" in result
    assert "缺失 faults.log" in result


def test_output_is_bounded_valid_markdown_and_does_not_overwrite_inputs(tmp_path):
    roots = [tmp_path / "trace", tmp_path / "sync"]
    for root in roots:
        root.mkdir()
        write_json(root / "service-runtime.json", {"model_path": "模型" * 50000})
    output = tmp_path / "report.md"
    summary.main([*map(str, roots), "-o", str(output), "--max-kib", "16"])
    data = output.read_bytes()
    report = data.decode("utf-8")
    assert len(data) <= 16 * 1024
    assert str(roots[0]) in report and str(roots[1]) in report
    assert "截断" in report or "大小上限" in report
    assert sum(line.startswith("~~~~") for line in report.splitlines()) % 2 == 0
    with pytest.raises(SystemExit):
        summary.main([str(roots[0]), "-o", str(output)])
    assert output.read_bytes() == data


def test_large_json_is_explicitly_skipped(tmp_path, monkeypatch):
    path = tmp_path / "summary.json"
    path.write_text('{"oversized": "record"}')
    monkeypatch.setattr(summary, "JSON_LIMIT", 4)
    assert "未载入" in summary.read_json(path)["read_error"]


def test_only_a_small_worker_tail_is_retained(tmp_path):
    path = tmp_path / "rank0-pid1.jsonl"
    with path.open("w") as stream:
        for step in range(10000):
            stream.write(json.dumps({"phase": "execute_model", "event": "end", "step": step}) + "\n")
    result = summary.scan_worker(path)
    assert len(result["tail"]) == summary.TAIL_EVENTS
    assert result["counts"]["steps_returned"] == 10000
    assert result["last_event"]["step"] == 9999
