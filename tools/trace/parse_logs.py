# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# NOTE: This optional report parser writes .xlsx files through pandas/openpyxl.
# Those packages are only imported when the reports are written, so the log
# scanning itself also works in an environment without them.

import os
import sys
import traceback
from collections import defaultdict

import regex as re

_ACTION_LINE_RE = re.compile(r"<<<Action: (.*?); Timestamp:([\d.]+); RequestID:([^;]+)(?:; Role:(\S+))?")
# vLLM V1 rewrites the id an engine receives into "<external>-<8 hex>".
_INTERNAL_SUFFIX_RE = re.compile(r"^(?P<base>.+)-[0-9a-fA-F]{8}$")
STATUS_LABEL = "请求状态"
STATUS_ORDER = ("complete", "prefill_only", "decode_only", "api_only", "unknown")

# Records the API server writes with the id the client knows. Only these ids prove that an
# engine id "<id>-<8 hex>" was derived from a real API request, so a user id that happens to end
# in eight hex digits is never merged.
_API_LEVEL_ID_ACTIONS = frozenset(
    {
        "PD api server get request",
        "Enter decode to generate",
        "Get prefill engine request and start pickle",
        "Finish process request in prefill engine",
    }
)
# Everything else the API server writes (the token records carry the API-level id as well); a
# request whose records are all in this set never reached an engine on any side.
_API_ACTIONS = _API_LEVEL_ID_ACTIONS | frozenset(
    {
        "First decode output token",
        "Second decode output token",
        "Third decode output token",
        "Finish decode pickle and start response",
    }
)

# Map role-sensitive actions to the field name used in time_analysis.xlsx.
# Actions not listed here keep their original names for every role.
_ACTION_ROLE_MAP: dict[str, dict[str, str]] = {
    "Add need pulling sequence": {
        "prefill": "prefill_Add need pulling sequence",
        "decode": "Add need pulling sequence",
    },
}


def _split_role(role_str):
    """Split the "Role:<role>_<ip>" value into (role, ip).

    Only the last "_" separates the ip: a role value without "_" degrades to (value, "-"),
    so a malformed or missing Role field never breaks the scan.
    """
    if role_str and "_" in role_str:
        role, ip = role_str.rsplit("_", 1)
        return role, ip or "-"
    return role_str or "", "-"


def _map_action(action, role):
    role_action_map = _ACTION_ROLE_MAP.get(action)
    if role_action_map is None:
        return action
    return role_action_map.get(role)


def _normalize_request_id(request_id, api_level_ids):
    """Return the id this record is aggregated under.

    vLLM V1 appends "-<8 hex>" to the id an engine receives. The suffix is only removed when the
    text in front of it is an id this log set really contains, so user ids such as
    "chatcmpl-job-00000001" are never merged.
    """
    if request_id in api_level_ids:
        return request_id
    match = _INTERNAL_SUFFIX_RE.fullmatch(request_id)
    if match and match.group("base") in api_level_ids:
        return match.group("base")
    return request_id


def _iter_log_files(root_dir):
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in sorted(filenames):
            if filename.endswith(".log"):
                yield os.path.join(dirpath, filename)


def _collect_engine_core_timing(root_dir):
    """
    First pass: scan ALL .log files under root_dir and merge profile_mainmodel /
    profile_mtpmodel timing into engine_core_info keyed by engine_core_str.

    Decode `profile:` lines and scheduler main/mtp lines are often in different
    processes and therefore different log files; a single linear pass would
    see `profile:` before worker lines and leave main/mtp timing as 0.
    """
    engine_core_info = {}
    for log_file_path in _iter_log_files(root_dir):
        try:
            with open(log_file_path, encoding="latin1") as file:
                for line in file:
                    if "profile_mainmodel:" in line:
                        _record_model_info(engine_core_info, line, "main")
                    elif "profile_mtpmodel:" in line:
                        _record_model_info(engine_core_info, line, "mtp")
        except Exception as e:
            print(f"Error reading {log_file_path} in timing pre-scan: {str(e)}")
            print(traceback.print_exc())
    return engine_core_info


def _scan_action_lines(root_dir):
    """Collect every Action event: (timestamp, request_id, action, role, ip) per line."""
    events = []
    for log_file_path in _iter_log_files(root_dir):
        print(f"Processing log file: {log_file_path}")
        try:
            with open(log_file_path, encoding="latin1") as file:
                for line in file:
                    if "<<<Action" not in line:
                        continue
                    st_idx = line.find("<<<Action")
                    line = line[st_idx:]  # skip prefix if any
                    match = re.match(_ACTION_LINE_RE, line.strip())
                    if match:
                        action, timestamp, request_id, role = match.groups()
                        role, ip = _split_role(role)
                        try:
                            event_ts = float(timestamp)
                        except ValueError:
                            # "1.2.3" passes the regex but is not a float: skip this one
                            # line instead of aborting the rest of the file
                            continue
                        events.append((event_ts, request_id.strip(), action.strip(), role, ip))
        except Exception as e:
            print(f"Error reading {log_file_path}: {str(e)}")
            print(traceback.print_exc())
    return events


def _scan_step_lines(root_dir, engine_core_info):
    """Collect the engine_step / decode_engine_step records; no cell may carry a newline."""
    engine_step_lines = []
    decode_engine_step_lines = []
    for log_file_path in _iter_log_files(root_dir):
        print(f"Processing log file: {log_file_path}")
        try:
            with open(log_file_path, encoding="latin1") as file:
                for line in file:
                    # main model info
                    if "profile_mainmodel:" in line:
                        _record_model_info(engine_core_info, line, "main")
                    # mtp model info
                    elif "profile_mtpmodel:" in line:
                        _record_model_info(engine_core_info, line, "mtp")
                    # mode 2 per-stage lines carry no request-level information
                    elif "profile_stages:" in line:
                        continue
                    # for engine step
                    elif "profile: " in line:
                        st_idx = line.find("profile: ") + len("profile: ")
                        line = line[st_idx:]
                        if "[]" not in line:
                            engine_step_lines.append(line.rstrip("\n"))
                        else:
                            _set_decode_info(decode_engine_step_lines, engine_core_info, line)
        except Exception as e:
            print(f"Error reading {log_file_path}: {str(e)}")
            print(traceback.print_exc())
    return engine_step_lines, decode_engine_step_lines


def _status(engine_roles):
    """Which sides left engine records: complete / prefill_only / decode_only / api_only / unknown."""
    if not engine_roles:
        return "api_only"
    if "prefill" in engine_roles and "decode" in engine_roles:
        return "complete"
    if "prefill" in engine_roles:
        return "prefill_only"
    if "decode" in engine_roles:
        return "decode_only"
    return "unknown"


def _build_request_rows(events):
    """Aggregate the Action events into the time_analysis rows, one per request id."""
    api_level_ids = {request_id for _, request_id, action, _, _ in events if action in _API_LEVEL_ID_ACTIONS}

    data_by_request = defaultdict(dict)
    request_role = defaultdict(dict)
    request_engine_roles = defaultdict(set)
    for timestamp, request_id, action, role, ip in events:
        request_id = _normalize_request_id(request_id, api_level_ids)
        action = _map_action(action, role)
        if action is None:
            continue
        request_role[request_id][role] = ip
        if action not in _API_ACTIONS:
            request_engine_roles[request_id].add(role)
        # min value
        if action not in data_by_request[request_id] or timestamp < data_by_request[request_id][action]:
            data_by_request[request_id][action] = timestamp

    rows = []
    for request_id, actions in data_by_request.items():
        nodes = request_role[request_id]
        row = {
            "RequestID": request_id,
            "P_NODE": nodes.get("prefill", "-"),
            "D_NODE": nodes.get("decode", "-"),
        }
        row.update(actions)
        row["STATUS"] = _status(request_engine_roles[request_id])
        rows.append(row)
    _print_status_summary(rows)
    return rows


def _print_status_summary(rows):
    counts = defaultdict(int)
    for row in rows:
        counts[row["STATUS"]] += 1
    summary = ", ".join(f"{status}={counts[status]}" for status in STATUS_ORDER if counts[status])
    print(f"Kept {len(rows)} request row(s): {summary}")
    reasons = {
        "prefill_only": "no decode engine record",
        "decode_only": "no prefill engine record",
        "api_only": "API records only",
        "unknown": "no prefill/decode role",
    }
    for row in rows:
        if row["STATUS"] in reasons:
            print(f"request_id: {row['RequestID']} STATUS={row['STATUS']} ({reasons[row['STATUS']]})")


def parse_trace_logs(root_dir):
    """Write time_analysis.xlsx and engine_step.xlsx under root_dir; False when that failed."""
    pd = _import_xlsx_stack()
    if pd is None:
        return False

    time_analysis_path = os.path.join(root_dir, "time_analysis.xlsx")
    engine_step_path = os.path.join(root_dir, "engine_step.xlsx")
    try:
        engine_core_info = _collect_engine_core_timing(root_dir)
        if engine_core_info:
            print(
                f"Pre-scan: merged main/mtp timing for {len(engine_core_info)} "
                "engine_core_str key(s) from profile_mainmodel / profile_mtpmodel."
            )
        events = _scan_action_lines(root_dir)
        rows = _build_request_rows(events) if events else []
        engine_step_lines, decode_engine_step_lines = _scan_step_lines(root_dir, engine_core_info)

        # process time analysis; single-sided and API-only requests are kept, with a STATUS column
        if rows:
            df_final = _get_final_df(pd, rows)

            with pd.ExcelWriter(time_analysis_path, engine="openpyxl") as writer:
                df_final.to_excel(writer, sheet_name="time_analysis", index=False)
                summary_data = {
                    "RequestID": [row["RequestID"] for row in rows],
                    "ActionCount": [sum(isinstance(value, float) for value in row.values()) for row in rows],
                }
                df_summary = pd.DataFrame(summary_data)
                df_summary.to_excel(writer, sheet_name="Summary", index=False)

            print(f"Successfully parsed time analysis files. Check {time_analysis_path}.")

        else:
            print("No valid action record found in any log files.")

        # Process engine_step_lines
        engine_step_headers = _get_engine_step_headers()
        if engine_step_lines or decode_engine_step_lines:
            with pd.ExcelWriter(engine_step_path, engine="openpyxl") as writer:
                # engine_step_sheet
                _engine_step_sheet(pd, engine_step_lines, engine_step_path, writer, engine_step_headers)

                _decode_engine_step_sheet(pd, decode_engine_step_lines, engine_step_path, writer, engine_step_headers)
        else:
            # a workbook without any sheet cannot be opened; say so instead of writing one
            print(f"No engine step record found in any log files; {engine_step_path} was not written.")
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        print(traceback.print_exc())
        return False
    return True


def _import_xlsx_stack():
    """pandas and openpyxl are only needed to write the reports: None (with a message) when absent."""
    try:
        import openpyxl  # noqa: F401
        import pandas as pd
    except ImportError as exc:
        print(f"Writing the .xlsx reports needs pandas and openpyxl ({exc}); no report was written.")
        return None
    return pd


def _get_engine_step_headers():
    return [
        "node",
        "engine_step start",
        "engine_step end",
        "execute time(ms)",
        "running_reqs_num_after_step",
        "total_tokens",
        "waiting_reqs_num_after_step",
        "reqs_ids",
        "bs_tokens",
        "execute_model_start_time",
        "execute_model_end_time",
        "execute_model_cost_time(ms)",
        "kv_cache_usage",
        "kv_blocks_num",
        "start_free_block_num",
        "end_free_block_num",
        "cost_blocks_num",
        "engine_core_str",
    ]


def _get_final_df(pd, rows):
    action_map = _get_action_map()
    fieldnames = ["RequestID", "P_NODE", "D_NODE"] + list(action_map.keys()) + ["STATUS"]
    data = []
    for row in rows:
        data.append(
            {
                "RequestID": row["RequestID"],
                "P_NODE": row["P_NODE"],
                "D_NODE": row["D_NODE"],
                **{action: row.get(action, "-") for action in action_map},
                "STATUS": row["STATUS"],
            }
        )
    df = pd.DataFrame(data, columns=fieldnames)
    # chinese_row
    chinese_row = {"RequestID": "", "P_NODE": "", "D_NODE": "", **action_map, "STATUS": STATUS_LABEL}
    df_cn = pd.DataFrame([chinese_row], columns=fieldnames)
    df_final = pd.concat([df.iloc[:0], df_cn, df.iloc[0:]], ignore_index=True)
    return df_final


def _decode_engine_step_sheet(pd, decode_engine_step_lines, engine_step_path, writer, engine_step_headers):
    if len(decode_engine_step_lines) != 0:
        mtp_model_main_model_headers = _get_mtp_model_main_model_headers()
        decode_data = []
        decode_engine_step_headers = engine_step_headers + mtp_model_main_model_headers
        for line in decode_engine_step_lines:
            values = line.strip().split("|")
            values[-1] = values[-1].split("=")[-1]
            row = dict(zip(decode_engine_step_headers, values))
            decode_data.append(row)

        df_decode = pd.DataFrame(decode_data, columns=decode_engine_step_headers)
        df_decode["prefix"] = (
            df_decode["node"] + "_" + df_decode["engine_core_str"].str.extract(r"(\d+)", expand=False).fillna("unknown")
        )
        df_decode.to_excel(writer, sheet_name="decode_engine_step", index=False)

        print(f"Successfully parsed decode engine step logs. Added 'decode_engine_step' sheet to {engine_step_path}.")

        # dump die load and die time
        _decode_die_load_sheet(pd, engine_step_path, writer, df_decode)

    else:
        print("No valid decode engine step record found in log files.")


def _get_mtp_model_main_model_headers():
    return [
        "main_model_start_time",
        "main_model_end_time",
        "execute_main_model_cost_time",
        "mtp_model_start_time",
        "mtp_model_end_time",
        "execute_mtp_model_cost_time",
    ]


def _engine_step_sheet(pd, engine_step_lines, engine_step_path, writer, engine_step_headers):
    if len(engine_step_lines) != 0:
        engine_data = []
        for line in engine_step_lines:
            values = line.split("|")
            values[-1] = values[-1].split("=")[-1]
            row = dict(zip(engine_step_headers, values))
            engine_data.append(row)

        df_engine = pd.DataFrame(engine_data, columns=engine_step_headers)
        df_engine.to_excel(writer, sheet_name="engine_step", index=False)

        print(f"Successfully parsed engine step logs. Added 'engine_step' {engine_step_path}.")
    else:
        print("No valid engine step record found in log files.")


def _decode_die_load_sheet(pd, engine_step_path, writer, df_decode):
    decode_die_load_columns = _get_decode_die_load_columns()
    grouped = df_decode.groupby("prefix")
    wide_blocks = []

    for prefix, group in grouped:
        group = group.reset_index(drop=True)
        filtered = group[decode_die_load_columns].copy()

        # Rename columns with prefix
        filtered.columns = [f"{prefix}_{col}" for col in filtered.columns]

        # Reset index for alignment and add to list
        wide_blocks.append(filtered.reset_index(drop=True))
    if not wide_blocks:  # every engine_core_str lacked a digit: nothing to pivot
        return
    final_df = pd.concat(wide_blocks, axis=1)
    final_df.to_excel(writer, sheet_name="decode_die_load", index=False)
    print(f"Successfully parsed decode die load. Added 'decode_die_load' sheet to {engine_step_path}.")


def _get_decode_die_load_columns():
    return [
        "execute_model_start_time",
        "total_tokens",
        "running_reqs_num_after_step",
        "waiting_reqs_num_after_step",
        "execute_model_cost_time(ms)",
        "start_free_block_num",
        "cost_blocks_num",
    ]


def _get_action_map() -> dict:
    return {
        "PD api server get request": "prefill api server收到请求",
        "Get prefill engine request and start pickle": "触发engine处理请求",
        "Finish process request in prefill engine": "engine结束tokennizer",
        "Start process request in prefill engine": "engine准备开始处理输入请求",
        "Prefill add waiting queue": "prefill 请求添加到waiting队列",
        "try to schedule in waiting queue": "首次尝试加入running队列",
        "fail to add result of kv insufficient": "首次kv不足加入失败",
        "prefill_Add need pulling sequence": "prefill添加到need pulling队列",
        "Prefill get new_blocks": "P侧申请完成KV",
        "success add to seq groups": "成功加入running队列",
        "Prefill start execute_model": "P开始execute model",
        "Prefill start execute main model": "P开始execute main model",
        "Prefill done execute main model": "P完成execute main model",
        "Prefill start execute mtp model": "P开始execute mtp model",
        "Prefill done execute mtp model": "P完成execute mtp model",
        "Prefill done execute_model": "P完成execute model",
        "Start to send output in prefill stage": "engine异步发送输出",
        "Client get prefill output": "client收到输出并入队",
        "Pop output queues": "client出队",
        "Finish prefill pickle and start response": "api server收到请求准备返回",
        "Enter decode to generate": "decode api server收到请求准备处理",
        "Start to dispatch decode request": "进入engine分发请求",
        "Add need pulling sequence": "添加到need pulling队列",
        "Start pull kv": "开始pull kv",
        "Finish pull kv": "结束pull kv",
        "Prefill free kv blocks": "P侧释放KV(和前后列时间戳可能存在时钟误差)",
        "Start append running sequence for decode": "pull kv结束添加到running队列",
        "Start to send output": "触发首个decode token执行",
        "First decode output token": "decoder返回第一个token",
        "Second decode output token": "decoder返回第二个token",
        "Third decode output token": "decoder返回第三个token",
        "Finish decode pickle and start response": "api server收到推理结果",
    }


_MODEL_TIMING_KEYS = (
    "main_model_start_time",
    "main_model_end_time",
    "execute_main_model_cost_time",
    "mtp_model_start_time",
    "mtp_model_end_time",
    "execute_mtp_model_cost_time",
)


def _set_decode_info(decode_engine_step_lines, engine_core_info, line):
    # Key must match _record_model_info: last "|" field is engine_core_str (the step key of
    # the decode step). Regex search is unsafe because reqs_ids / lists may contain digit-dash
    # patterns. An empty key still gets the six timing fields (0.0): the row keeps its shape.
    parts = line.rstrip("\n").split("|")
    core_str = parts[-1].strip()
    info = engine_core_info.get(core_str, dict.fromkeys(_MODEL_TIMING_KEYS, 0.0))
    line = line.strip() + "|" + "|".join(str(info.get(key)) for key in _MODEL_TIMING_KEYS)
    decode_engine_step_lines.append(line)
    return line


def _record_model_info(engine_core_info, line, prefix):
    """Merge one ``profile_mainmodel`` / ``profile_mtpmodel`` timing line into ``engine_core_info``.

    A line whose numbers do not parse is skipped: one malformed line must not abort the
    rest of the file."""
    parts = line.split("|")
    if len(parts) >= 5:
        core_str = parts[-1].strip()
        try:
            start, end, cost = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            return
        if core_str not in engine_core_info:
            engine_core_info[core_str] = {}
        engine_core_info[core_str].update(
            {
                f"{prefix}_model_start_time": start,
                f"{prefix}_model_end_time": end,
                f"execute_{prefix}_model_cost_time": cost,
            }
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please input log directory. e.g.: python parse_logs.py path/to/all_pd_logs_direcotry")
        exit()
    root_dir = sys.argv[1]
    parse_trace_logs(root_dir)
