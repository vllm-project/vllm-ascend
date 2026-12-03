# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline text extraction, schema handling and interval attribution boundaries."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools import summarize_vq2a8_decode_profile as report


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def make_run(tmp_path, name="baseline", tp=2):
    root = tmp_path / name
    root.mkdir()
    summary = {
        "status": "complete",
        "actual_batch_size": 1,
        "requested_batch_size": 1,
        "input_tokens": 1024,
        "captured_decode_steps": 1,
        "warmup_decode_steps": 8,
        "prompt_token_ids_sha256": "same",
        "devices": "4,5",
        "engine_options": {"tensor_parallel_size": tp, "additional_config": {"shared_overlap": True}},
        "before": {"request0": {"prompt_tokens": 1024, "computed_tokens": 1032, "output_tokens": 9}},
        "after": {"request0": {"prompt_tokens": 1024, "computed_tokens": 1033, "output_tokens": 10}},
    }
    (root / "summary.json").write_text(json.dumps(summary))
    for rank in range(tp):
        output = root / "traces" / f"rank{rank}_ascend_pt" / "ASCEND_PROFILER_OUTPUT"
        write_csv(
            output / "op_statistic.csv",
            ["Device_id", "OP Type", "Core Type", "Count", "Total Time(us)"],
            [
                [rank + 4, "Fill", "AI_CPU", 2, 30],
                [rank + 4, "Fill", "AI_CPU", 1, 20],
                [rank + 4, "LargeMatmul", "AI_CORE", 1, 100],
            ],
        )
        write_csv(output / "step_trace_time.csv", ["Device_id", "Step", "Computing", "Stage"], [[rank + 4, 0, 40, 70]])
        write_csv(
            output / "kernel_details.csv",
            [
                "Device_id",
                "Name",
                "Type",
                "Task Start Time(us)",
                "Duration(us)",
                "Stream ID",
                "Task ID",
                "Input Shapes",
            ],
            [
                [rank + 4, "fill_1", "Fill", 0, 5, 1, 1, "1,64"],
                [rank + 4, "ffn_1", "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz", 2, 5, 2, 2, "1,4096"],
                [rank + 4, "finish_1", "_finish_full_ffn_kernel", 10, 1, 1, 3, "1,4096"],
            ],
        )
        write_csv(
            output / "operator_details.csv",
            ["Name", "Host Self Duration(us)", "Device Self Duration(us)"],
            [["aten::_local_scalar_dense", 7, 1], ["aten::add", 2, 2]],
        )
        write_csv(output / "api_statistic.csv", ["Name", "Count", "Total Time(us)"], [["aclrtSynchronizeStream", 1, 5]])
        (output / "trace_view.json").write_text("invalid JSON: must not be read by default")
    return root, summary


def output_directory(root, rank=0):
    return root / "traces" / f"rank{rank}_ascend_pt" / "ASCEND_PROFILER_OUTPUT"


def parsed_lines(text, prefix):
    return [json.loads(line[len(prefix) :]) for line in text.splitlines() if line.startswith(prefix)]


def test_cli_reads_all_ranks_and_full_op_table_before_top_filter(tmp_path, capsys):
    root, _ = make_run(tmp_path)
    assert report.main([str(root), "--top", "1"]) == 0
    text = capsys.readouterr().out
    assert '"actual_batch_size": 1' in text
    assert "verified from summary snapshots" in text
    assert "RANK_OUTPUTS: found=2, expected_TP=2" in text
    assert "rank0_ascend_pt" in text and "rank1_ascend_pt" in text
    assert text.count("cumulative_task_us=150.000") == 2  # Includes the omitted Fill rows.
    assert '"type": "LargeMatmul"' in text
    assert "total=2, shown=1, omitted=1" in text
    assert "TRACE_NOT_READ" in text
    assert "INVALID trace_view" not in text
    assert "NOT wall time or TPOT" in text


def test_nested_config_differences_are_all_shown_even_with_top_one(tmp_path, capsys):
    first, _ = make_run(tmp_path, "baseline", tp=1)
    second, summary = make_run(tmp_path, "vq", tp=1)
    summary["engine_options"]["additional_config"] = {"shared_overlap": False, "new_mode": "native"}
    summary["engine_options"]["dtype"] = "bfloat16"
    summary["engine_options"]["nullable"] = None
    (second / "summary.json").write_text(json.dumps(summary))
    assert report.main([str(first), str(second), "--top", "1"]) == 0
    text = capsys.readouterr().out
    comparison = text.split("CONFIGURATION COMPARISON:", 1)[1]
    assert "additional_config.shared_overlap" in comparison
    assert "additional_config.new_mode" in comparison
    assert '"option": "dtype"' in comparison
    assert '"option": "nullable"' in comparison
    assert "before_token_position_histogram_equal=True" in comparison
    assert "do not prove identical generated tokens" in comparison


@pytest.mark.parametrize("unit,multiplier", [("μs", 1), ("ms", 1000), ("ns", 0.001)])
def test_unit_and_header_variants_do_not_change_total_meaning(tmp_path, capsys, unit, multiplier):
    write_csv(
        tmp_path / "op_statistic.csv",
        ["Type", "Accelerator Core", "Count", f"Total Time ({unit})"],
        [
            ["Fill", "AI_CPU", 2, "1,000"],
            ["Fill", "AI_CPU", 1, 5],
            ["invalid", "AI_CORE", 1, "NaN"],
            ["invalid", "AI_CORE", 1.5, 2],
        ],
    )
    report.op_statistics(tmp_path, 10)
    text = capsys.readouterr().out
    assert "read=4, invalid=2" in text
    assert f"cumulative_task_us={1005 * multiplier:.3f}" in text
    rows = parsed_lines(text, "  ")
    assert rows[0]["count"] == 3
    assert rows[0]["total_us"] == round(1005 * multiplier, 3)


def test_unknown_duration_schema_is_not_labeled_as_microseconds(tmp_path, capsys):
    write_csv(tmp_path / "op_statistic.csv", ["OP Type", "Count", "Duration(cycles)"], [["Fill", 1, 400]])
    report.op_statistics(tmp_path, 5)
    text = capsys.readouterr().out
    assert "UNKNOWN op_statistic schema" in text
    assert "Unsorted op samples" in text
    assert "cumulative_task_us=" not in text


def test_invalid_csv_and_missing_file_are_reported(tmp_path, capsys):
    (tmp_path / "op_statistic.csv").write_text("Name,Name\nA,B\n")
    report.op_statistics(tmp_path, 5)
    report.host_statistics(tmp_path, "operator_details.csv", 5)
    text = capsys.readouterr().out
    assert "INVALID op_statistic.csv" in text
    assert "MISSING: operator_details.csv" in text


def test_interval_union_and_multi_stream_overlap_exclude_double_counting(capsys):
    report.interval_summary([(0, 5, "1", "a"), (1, 4, "1", "nested"), (2, 7, "2", "b"), (10, 11, "1", "c")], 5)
    text = capsys.readouterr().out
    result = parsed_lines(text, "INTERVALS: ")[0]
    assert result["window_span_us"] == 11
    assert result["selected_union_us"] == 8
    assert result["multi_stream_overlap_us"] == 3
    assert result["internal_gap_us"] == 3
    gap = parsed_lines(text, "  ")[0]
    assert gap["previous_task"] == "b" and gap["next_task"] == "c"
    assert "not proven idle" in text


def test_kernel_csv_never_combines_different_device_timelines(tmp_path, capsys):
    fields = ["Device_id", "Name", "Type", "Start Time(ms)", "Task Duration(us)", "Stream ID"]
    write_csv(
        tmp_path / "kernel_details.csv",
        fields,
        [
            [4, "GroupedMatmul_0", "GroupedMatmul", 1, 10, 1],
            [5, "SwigluGroupQuant_0", "SwigluGroupQuant", 1, 20, 2],
            [5, "Hccl_0", "HcclLaunchAicpuKernel", 2, 5, 3],
        ],
    )
    report.kernel_details(tmp_path, 10)
    text = capsys.readouterr().out
    results = parsed_lines(text, "INTERVALS: ")
    assert len(results) == 2
    assert all(result["multi_stream_overlap_us"] == 0 for result in results)
    assert results[0]["window_start_us"] == 1000
    assert '"type_or_name": "GroupedMatmul"' in text
    assert '"type_or_name": "SwigluGroupQuant"' in text
    assert '"type_or_name": "HcclLaunchAicpuKernel"' in text


def test_missing_device_column_does_not_fabricate_overlap(tmp_path, capsys):
    write_csv(
        tmp_path / "kernel_details.csv",
        ["Name", "Start Time(us)", "Duration(us)", "Stream ID"],
        [["Fill", 0, 8, 1], ["Fill", 0, 7, 2]],
    )
    report.kernel_details(tmp_path, 5)
    text = capsys.readouterr().out
    assert "no device column" in text
    assert "INTERVALS: {" not in text


def test_focus_samples_do_not_hide_other_types_behind_repeated_ffn_tasks(tmp_path, capsys):
    write_csv(
        tmp_path / "kernel_details.csv",
        ["Device_id", "Name", "Type", "Duration(us)", "Input Shapes"],
        [
            [4, "ffn0", "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz", 40, "ffn shape"],
            [4, "ffn1", "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz", 39, "ffn shape"],
            [4, "ffn2", "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz", 38, "ffn shape"],
            [4, "fill", "Fill", 20, "fill shape"],
            [4, "quant", "DynamicMxQuant", 2, "quant shape"],
        ],
    )
    report.kernel_details(tmp_path, 3)
    text = capsys.readouterr().out
    assert "ffn shape" in text and "fill shape" in text and "quant shape" in text
    assert "ffn1" not in text and "ffn2" not in text


def test_trace_size_guard_runs_before_json_loading(tmp_path, capsys, monkeypatch):
    (tmp_path / "trace_view.json").write_text("this is deliberately invalid JSON")
    monkeypatch.setattr(report.json, "loads", lambda *_: pytest.fail("oversize trace was loaded"))
    report.trace_summary(tmp_path, 5, max_bytes=1)
    assert "TRACE_SKIPPED" in capsys.readouterr().out


def test_trace_requires_explicit_device_metadata_and_reports_host_control(tmp_path, capsys):
    events = [
        {"ph": "M", "name": "process_name", "pid": 7, "args": {"name": "Ascend Hardware"}},
        {"ph": "X", "cat": "kernel", "pid": 7, "tid": 1, "ts": 0, "dur": 5, "name": "one"},
        {"ph": "X", "cat": "kernel", "pid": 7, "tid": 2, "ts": 2, "dur": 5, "name": "two"},
        {"ph": "X", "cat": "kernel", "pid": 99, "tid": 3, "ts": 0, "dur": 100, "name": "unknown"},
        {"ph": "X", "cat": "kernel", "pid": [], "tid": 3, "ts": 0, "dur": 100, "name": "malformed"},
        {"ph": "X", "cat": "cpu_op", "pid": 1, "tid": 3, "ts": 0, "dur": 100, "name": "aten::_local_scalar_dense"},
    ]
    (tmp_path / "trace_view.json").write_text(json.dumps({"traceEvents": events}))
    report.trace_summary(tmp_path, 5, 10000)
    text = capsys.readouterr().out
    results = parsed_lines(text, "INTERVALS: ")
    assert len(results) == 1 and results[0]["window_span_us"] == 7
    assert results[0]["multi_stream_overlap_us"] == 3
    assert "aten::_local_scalar_dense" in text
    assert "other categories excluded" in text


def test_missing_failed_and_malformed_input_do_not_prevent_other_reports(tmp_path, capsys):
    root, summary = make_run(tmp_path, tp=1)
    summary["status"] = "failed"
    summary["after"]["request0"]["output_tokens"] = 11
    summary["engine_options"] = []
    (root / "summary.json").write_text(json.dumps(summary))
    assert report.main([str(tmp_path / "missing"), str(root), "--top", "1"]) == 1
    text = capsys.readouterr().out
    assert "INVALID INPUT" in text
    assert "not exactly one token per request" in text
    assert "diagnostic only" in text
    assert "rank0_ascend_pt" in text


@pytest.mark.parametrize("args", [["--top", "0"], ["--max-trace-mib", "-1"]])
def test_cli_rejects_invalid_limits(tmp_path, args):
    with pytest.raises(SystemExit) as error:
        report.main([str(tmp_path), *args])
    assert error.value.code == 2


def test_module_entrypoint_needs_only_python_and_preserves_inputs(tmp_path):
    root, _ = make_run(tmp_path, tp=1)
    original = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    result = subprocess.run(
        [sys.executable, "-m", "tools.summarize_vq2a8_decode_profile", str(root), "--top", "1"],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "DECODE PROFILE TEXT REPORT" in result.stdout
    assert all(path.read_bytes() == content for path, content in original.items())
