#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Regression tests for the offline trace tools: single-sided requests kept with a STATUS
column, engine-id suffix stripping that only fires for known API ids, cells without
newlines, the lazy pandas import, and the modelling script fixes (the averages row no
longer overwrites the last request, "-" placeholders no longer crash).
"""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOOLS_TRACE_DIR = Path(__file__).parents[3] / "tools" / "trace"
PARSE_LOGS = TOOLS_TRACE_DIR / "parse_logs.py"
PROCESS_MODEL = TOOLS_TRACE_DIR / "process_trace_model.py"

PREFILL_IP, DECODE_IP = "10.1.1.1", "10.2.2.2"
# The log line every Action record is written in.
ACTION_LINE = "{asctime} - <<<Action: {action}; Timestamp:{timestamp}; RequestID:{request_id}; Role:{role}_{ip}\n"
STEP_KEY = "0000000000-0000000001-0123456789abcdef"


def _spec(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None, f"cannot import {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse_module():
    return _spec("lean_parse_logs", PARSE_LOGS)


def _run(script, *args):
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True, timeout=120)


def _write_action(path, action, request_id, role, ip, timestamp):
    line = ACTION_LINE.format(
        asctime="2026-12-24 10:00:00,000",
        action=action,
        timestamp=timestamp,
        request_id=request_id,
        role=role,
        ip=ip,
    )
    with open(path, "a", encoding="utf-8") as file:
        file.write(line)


def _step_line(role_ip, reqs_ids, bs_tokens="[]", step_key=STEP_KEY):
    """One ``profile:`` scheduler record; empty ids/buckets route it to the decode sheet."""
    return f"profile: {role_ip}|1.0|1.5|500.0|1|8|0|{reqs_ids}|{bs_tokens}|1.0|1.5|500.0|0.1|1000|90|10|80|{step_key}"


def _write_raw(path, line):
    with open(path, "a", encoding="utf-8") as file:
        file.write(line if line.endswith("\n") else line + "\n")


def _write_request(logs, name, request_id, *, prefill=True, decode=True, api=True):
    """Write the records of one request into one log file, choosing what each side sees.

    A side is only visible when both its API server and its engine handled the request; a
    request lost before the decode node leaves no decode record at all.
    """
    path = logs / name
    if api and prefill:
        _write_action(path, "PD api server get request", request_id, "prefill", PREFILL_IP, 1.000)
    if prefill:
        _write_action(path, "Start process request in prefill engine", request_id, "prefill", PREFILL_IP, 1.200)
        _write_action(path, "Prefill add waiting queue", request_id, "prefill", PREFILL_IP, 1.300)
    if api and decode:
        _write_action(path, "Enter decode to generate", request_id, "decode", DECODE_IP, 1.100)
    if decode:
        _write_action(path, "Start to dispatch decode request", request_id, "decode", DECODE_IP, 1.400)
        _write_action(path, "First decode output token", request_id, "decode", DECODE_IP, 1.500)
    return path


def _xlsx_stack_available():
    try:
        import openpyxl  # noqa: F401
        import pandas  # noqa: F401
    except ImportError:
        return False
    return True


skip_without_xlsx_stack = pytest.mark.skipif(not _xlsx_stack_available(), reason="pandas/openpyxl not installed")


def _sheet_rows(logs, workbook, sheet):
    import pandas as pd

    return pd.read_excel(logs / workbook, sheet_name=sheet, dtype=object)


def test_rows_keep_single_sided_requests_with_a_status(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_request(logs, "full.log", "req-full")  # both sides
    _write_raw(logs / "p_only.log", "<<<Action: Act; Timestamp:1.2.3; RequestID:bad; Role:p_1")  # malformed on purpose
    _write_request(logs, "p_only.log", "req-p", decode=False)
    _write_request(logs, "d_only.log", "req-d", prefill=False)
    # both API servers saw it, but it never reached an engine on either side
    _write_action(logs / "api_only.log", "PD api server get request", "req-api", "prefill", PREFILL_IP, 1.000)
    _write_action(logs / "api_only.log", "Enter decode to generate", "req-api", "decode", DECODE_IP, 1.100)
    # a request only a node with a role that is neither prefill nor decode ever saw
    for i in range(3):
        _write_action(logs / "unknown.log", "Custom action", "req-x", "other", "10.9.9.9", 2.0 + i)

    rows = _parse_module()._build_request_rows(_parse_module()._scan_action_lines(logs))
    by_id = {row["RequestID"]: row["STATUS"] for row in rows}

    assert by_id == {
        "req-full": "complete",
        "req-p": "prefill_only",
        "req-d": "decode_only",
        "req-api": "api_only",
        "req-x": "unknown",
    }
    # a single-sided request reports the node it reached and "-" for the one it did not
    assert {row["RequestID"]: (row["P_NODE"], row["D_NODE"]) for row in rows}["req-p"] == (PREFILL_IP, "-")


def test_repeated_action_takes_the_earliest_timestamp(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_action(logs / "a.log", "Prefill add waiting queue", "req-r", "prefill", PREFILL_IP, 5.0)
    _write_action(logs / "b.log", "Prefill add waiting queue", "req-r", "prefill", PREFILL_IP, 2.0)

    rows = _parse_module()._build_request_rows(_parse_module()._scan_action_lines(logs))

    assert rows[0]["Prefill add waiting queue"] == 2.0


def test_engine_id_suffix_is_stripped_only_for_known_api_ids(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    # the API server writes "req-1"; the engine saw the vLLM-assigned "req-1-ab12cd34"
    _write_action(logs / "api.log", "PD api server get request", "req-1", "prefill", PREFILL_IP, 1.0)
    _write_action(logs / "engine.log", "Prefill add waiting queue", "req-1-ab12cd34", "prefill", PREFILL_IP, 1.1)
    # a user id that ends in eight hex digits, with no matching API id anywhere
    _write_action(logs / "engine.log", "Prefill add waiting queue", "chatcmpl-job-00000001", "prefill", PREFILL_IP, 1.2)

    rows = _parse_module()._build_request_rows(_parse_module()._scan_action_lines(logs))

    assert {row["RequestID"] for row in rows} == {"req-1", "chatcmpl-job-00000001"}
    by_id = {row["RequestID"]: row for row in rows}
    assert by_id["req-1"]["STATUS"] == "prefill_only"  # its engine record joined the API id
    assert by_id["chatcmpl-job-00000001"]["STATUS"] == "prefill_only"  # an unmerged id of its own


def test_role_value_without_a_separator_is_kept(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_raw(logs / "odd.log", "2026-12-24 10:00:00 - <<<Action: Act; Timestamp:1.0; RequestID:r1; Role:lonely")

    module = _parse_module()
    events = module._scan_action_lines(logs)

    assert events == [(1.0, "r1", "Act", "lonely", "-")]
    # only the last "_" separates the role from the ip; a missing Role field degrades safely
    assert module._split_role("unknown_role_10.0.0.1") == ("unknown_role", "10.0.0.1")
    assert module._split_role(None) == ("", "-")


@skip_without_xlsx_stack
def test_report_has_no_newline_in_cells_and_ignores_profile_stages(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_request(logs, "full.log", "req-full")
    _write_raw(logs / "full.log", f"profile_mainmodel: decode_{DECODE_IP}|bad|1.4|400.0|nope")  # malformed on purpose
    # one scheduler step of the decode node (``[]`` reqs_ids -> decode line) and its worker timing
    _write_raw(logs / "full.log", _step_line(f"decode_{DECODE_IP}", "[]"))
    _write_raw(logs / "full.log", f"profile_mainmodel: decode_{DECODE_IP}|1.0|1.4|400.0|{STEP_KEY}")
    _write_raw(logs / "full.log", f"profile_mtpmodel: decode_{DECODE_IP}|1.4|1.5|100.0|{STEP_KEY}")
    _write_raw(logs / "full.log", "profile_stages: something|that|must|be|ignored")

    assert _parse_module().parse_trace_logs(logs)

    decode = _sheet_rows(logs, "engine_step.xlsx", "decode_engine_step")
    assert decode["engine_core_str"].tolist() == [STEP_KEY]
    assert str(decode["main_model_start_time"].tolist()[0]) in ("1.0", "1")  # the worker timing joined the step
    for column in decode.columns:
        assert all("\n" not in str(value) for value in decode[column].tolist()), column


def test_writing_reports_without_pandas_never_crashes(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_request(logs, "full.log", "req-full")
    _write_raw(logs / "full.log", _step_line(f"decode_{DECODE_IP}", "[]"))
    module = _parse_module()

    monkeypatch.setitem(sys.modules, "pandas", None)  # an import of pandas now raises ImportError
    monkeypatch.setitem(sys.modules, "openpyxl", None)

    assert module.parse_trace_logs(logs) is False
    assert not (logs / "time_analysis.xlsx").exists()
    assert not (logs / "engine_step.xlsx").exists()


@skip_without_xlsx_stack
def test_chinese_header_row_and_status_column(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_request(logs, "full.log", "req-full")

    assert _parse_module().parse_trace_logs(logs)

    sheet = _sheet_rows(logs, "time_analysis.xlsx", "time_analysis")
    header, request = sheet["RequestID"].tolist()[:2]  # the Chinese header row comes first
    assert request == "req-full" and header != header  # an empty cell reads back as NaN
    assert sheet["STATUS"].tolist() == ["请求状态", "complete"]
    assert sheet.loc[1, "P_NODE"] == PREFILL_IP


def _model_script_copied_to(tmp_path):
    """The modelling script reads its workbooks next to itself; copy it to the input directory."""
    directory = tmp_path
    shutil.copy(PROCESS_MODEL, directory / PROCESS_MODEL.name)
    return directory / PROCESS_MODEL.name


@skip_without_xlsx_stack
def test_average_row_does_not_overwrite_the_last_request(tmp_path):
    import pandas as pd

    script = _model_script_copied_to(tmp_path)
    columns = [
        "PD api server get request",
        "Get prefill engine request and start pickle",
        "Finish process request in prefill engine",
        "Prefill add waiting queue",
        "Start process request in prefill engine",
        "try to schedule in waiting queue",
        "success add to seq groups",
        "Start to dispatch decode request",
        "Add need pulling sequence",
        "Start pull kv",
        "Finish pull kv",
    ]

    def request_row(base, request_id):
        offsets = (0, 0.020, 0.070, 0.085, 0.080, 0.100, 0.110, 0.120, 0.130, 0.160, 0.400)
        values = [base + offset for offset in offsets]
        return {
            **dict(zip(columns, values)),
            "RequestID": request_id,
            "P_NODE": PREFILL_IP,
            "D_NODE": DECODE_IP,
            "STATUS": "complete",
        }

    # the header row the parser prepends (RequestID empty), then two requests, then a missing
    # action in the last request: a "-" placeholder that must not break the averages
    rows = [
        {**{column: "中文" for column in columns}, "RequestID": "", "P_NODE": "", "D_NODE": "", "STATUS": "请求状态"},
        request_row(1.000, "req-1"),
        request_row(2.000, "req-2"),
    ]
    rows[2]["Finish pull kv"] = "-"  # the missing action of the last request
    pd.DataFrame(rows).to_excel(tmp_path / "time_analysis.xlsx", sheet_name="time_analysis", index=False)
    engine_rows = [
        {
            "node": f"decode_{DECODE_IP}",
            "engine_step start": 1.0,
            "engine_step end": 1.5,
            "execute time(ms)": "500.0",
            "execute_model_start_time": "1.0",
            "execute_model_end_time": "1.5",
            "execute_model_cost_time(ms)": "None",
            "total_tokens": 8,
        }
    ]
    with pd.ExcelWriter(tmp_path / "engine_step.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(engine_rows).to_excel(writer, sheet_name="engine_step", index=False)
        pd.DataFrame(engine_rows).to_excel(writer, sheet_name="decode_engine_step", index=False)

    result = _run(script)

    assert result.returncode == 0, result.stderr
    sheet = pd.read_excel(tmp_path / "trace_model.xlsx", sheet_name="time_analysis")
    # both request rows survive next to the averages row (the bug overwrote the last one)
    assert sheet["request p_node"].tolist() == [PREFILL_IP, PREFILL_IP, "平均值"]
    assert sheet.loc[0, "tokenizer耗时(ms)"] == pytest.approx(50.0, abs=1e-3)
    # the "-" placeholder became NaN instead of raising
    assert sheet.loc[1, "pull kv耗时(ms)"] != sheet.loc[1, "pull kv耗时(ms)"]
    engine = pd.read_excel(tmp_path / "trace_model.xlsx", sheet_name="engine_step")
    assert "None" not in engine["模型执行耗时(ms)"].tolist()  # the "None" placeholder was coerced


@skip_without_xlsx_stack
def test_model_script_processes_the_parser_output(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _write_request(logs, "full.log", "req-full")
    # a prefill-side scheduler step (non-empty ids -> engine_step sheet) and a decode step
    _write_raw(logs / "full.log", _step_line(f"prefill_{PREFILL_IP}", "['req-full']", "[3]"))
    _write_raw(logs / "full.log", _step_line(f"decode_{DECODE_IP}", "[]"))
    _write_raw(logs / "full.log", f"profile_mainmodel: decode_{DECODE_IP}|1.0|1.4|400.0|{STEP_KEY}")
    script = _model_script_copied_to(tmp_path)

    parsed = _run(PARSE_LOGS, logs)
    assert parsed.returncode == 0, parsed.stderr
    shutil.copy(logs / "engine_step.xlsx", tmp_path / "engine_step.xlsx")
    shutil.copy(logs / "time_analysis.xlsx", tmp_path / "time_analysis.xlsx")

    result = _run(script)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "trace_model.xlsx").exists()
    assert (tmp_path / "trace_model_avg.xlsx").exists()
