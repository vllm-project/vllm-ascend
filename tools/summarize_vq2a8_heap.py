# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize existing heap-diagnostic runs into one bounded Markdown file.

Standard library only. Logs are streamed; inputs are never modified. This
collects evidence, not a root-cause verdict or a new benchmark result.
"""

import argparse
import json
from collections import Counter, deque
from pathlib import Path

JSON_LIMIT = 16 * 1024**2
SECTION_LIMIT = 12 * 1024
LINE_LIMIT = 1600
FILE_LIMIT = 32
TAIL_EVENTS = 12
FAULT_THREAD_LIMIT = 3
FAULT_THREAD_LINES = 110
FAULT_THREAD_BYTES = 6 * 1024
ERROR_MARKERS = (
    "corrupted size",
    "double free",
    "invalid pointer",
    "segfault",
    "segmentation fault",
    "fatal python error",
    "outofmemoryerror",
    "died unexpectedly",
    "block-table overflow",
    "stale block count",
    "slot reads beyond",
    "traceback (most recent call last)",
    "runtimeerror:",
    "valueerror:",
    " error ",
)
MODULE_NAMES = (
    "vllm",
    "vllm_ascend",
    "torch_npu",
    "triton",
    "vllm_ascend.vllm_ascend_C",
    "vllm.v1.worker.gpu.block_table",
    "vllm.v1.worker.gpu.buffer_utils",
    "vllm_ascend.patch.worker.patch_v2.patch_uva",
)
LIBRARY_MARKERS = ("triton", "vllm_ascend", "torch_npu", "libascend", "libc.so", "libstdc++")


def clipped(text, limit):
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    notice = "\n[已截断；完整内容保留在源文件中]\n"
    remaining = max(0, limit - len(notice.encode("utf-8")))
    return encoded[:remaining].decode("utf-8", errors="ignore") + notice


def block(value, limit=SECTION_LIMIT):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    text = clipped(text, limit)
    fence = "~~~~"
    while fence in text:
        fence += "~"
    return f"{fence}text\n{text.rstrip()}\n{fence}\n"


def bounded_markdown(text, limit):
    if len(text.encode("utf-8")) <= limit:
        return text
    notice = "\n\n[本次运行摘要达到大小上限，后续章节省略；可用 --max-kib 增大上限。]\n"
    prefix = text.encode("utf-8")[: max(0, limit - len(notice.encode("utf-8")) - 128)].decode("utf-8", errors="ignore")
    prefix = prefix.rsplit("\n", 1)[0]
    opened = None
    for line in prefix.splitlines():
        if opened and line == opened:
            opened = None
        elif opened is None and line.startswith("~~~~"):
            opened = line.removesuffix("text")
    if opened:
        prefix += "\n" + opened
    return prefix + notice


def read_json(path):
    try:
        if path.stat().st_size > JSON_LIMIT:
            return {"read_error": f"超过 {JSON_LIMIT // 1024**2} MiB，未载入该 JSON"}
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {"read_error": "顶层不是 JSON 对象"}
    except (OSError, ValueError) as error:
        return {"read_error": str(error)}


def select(value, names):
    if not isinstance(value, dict):
        return {"read_error": "预期 JSON 对象"}
    return {name: value[name] for name in names if name in value}


def event_record(event):
    result = dict(event)
    requests = result.get("requests")
    if isinstance(requests, list) and len(requests) > 8:
        result["requests"] = requests[:8]
        result["requests_omitted"] = len(requests) - 8
        result["scheduled_token_counts"] = dict(
            Counter(str(r.get("scheduled")) for r in requests if isinstance(r, dict))
        )
    return result


def scan_worker(path):
    counts = Counter()
    tail = deque(maxlen=TAIL_EVENTS)
    first_error = first_mixed = last_step = install = None
    errors = Counter()
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            counts["lines"] += 1
            if not line.endswith("\n"):
                counts["incomplete_lines"] += 1
                continue
            try:
                event = json.loads(line)
                if not isinstance(event, dict) or not all(
                    isinstance(event.get(key), str) for key in ("phase", "event")
                ):
                    raise ValueError("invalid event")
            except ValueError:
                counts["invalid_lines"] += 1
                continue
            row = {"line": number, **event_record(event)}
            tail.append(row)
            phase, state = event["phase"], event["event"]
            if phase == "install":
                install = row
            if state == "error":
                counts["errors"] += 1
                errors[phase] += 1
                if first_error is None:
                    first_error = row
            if phase == "execute_model" and state == "begin":
                counts["steps_started"] += 1
                last_step = row
                if event.get("mixed_1_8191") is True:
                    counts["mixed_steps"] += 1
                    if first_mixed is None:
                        first_mixed = row
            if phase == "execute_model" and state == "end":
                counts["steps_returned"] += 1
    return {
        "counts": dict(counts),
        "last_event": tail[-1] if tail else None,
        "error_phases": dict(errors),
        "install": install,
        "first_mixed": first_mixed,
        "first_error": first_error,
        "last_step": last_step,
        "tail": list(tail),
    }


def log_excerpt(path, *, head_lines=0, tail_lines=12, context_before=6, context_after=65):
    """Retain early error context and the tail without loading an entire log."""
    if not path.is_file():
        return f"缺失：{path.name}"
    before = deque(maxlen=context_before)
    tail = deque(maxlen=tail_lines)
    selected = {}
    until = 0
    windows = 0
    total = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            total = number
            text = clipped(line.rstrip(), LINE_LIMIT)
            row = (number, text)
            tail.append(row)
            lower = line.lower()
            is_error = any(marker in lower for marker in ERROR_MARKERS)
            if is_error and number > until and windows < 3:
                windows += 1
                selected.update(before)
                until = number + context_after
            if number <= head_lines or number <= until:
                selected[number] = text
            before.append(row)
    selected.update(tail)
    lines = [f"共 {total} 行；摘录 {len(selected)} 行。"]
    previous = 0
    for number, line in sorted(selected.items()):
        if number > previous + 1:
            lines.append(f"... 省略 L{previous + 1}–L{number - 1} ...")
        lines.append(f"L{number}: {line}")
        previous = number
    return "\n".join(lines)


def fault_excerpt(path):
    """Keep the current thread ahead of idle threads and section truncation."""
    if not path.is_file():
        return f"缺失：{path.name}"
    selected = []
    matches = 0
    remaining = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            stripped = line.strip()
            if stripped.startswith("Current thread "):
                matches += 1
                remaining = FAULT_THREAD_LINES if matches <= FAULT_THREAD_LIMIT else 0
            elif not stripped or stripped.startswith("Thread "):
                remaining = 0
            if remaining:
                selected.append(f"L{number}: {clipped(line.rstrip(), LINE_LIMIT)}")
                remaining -= 1
                if not remaining:
                    selected.append("[当前线程栈达到行数上限；完整内容保留在源文件中]")
    if matches:
        focus = f"源文件中找到 {matches} 个 Current thread 栈，优先摘录前 {FAULT_THREAD_LIMIT} 个。\n" + clipped(
            "\n".join(selected), FAULT_THREAD_BYTES
        )
    else:
        focus = "源文件未找到 Current thread 栈；以下等待线程不能代替崩溃线程，原生调用链需结合 core。"
    return focus + "\n\n错误及文件头尾：\n" + log_excerpt(path, head_lines=65, tail_lines=15)


def runtime_evidence(root):
    groups = {}
    paths = sorted((root / "workers").glob("*.runtime.json"))
    for path in paths[:FILE_LIMIT]:
        record = read_json(path)
        modules = record.get("modules", {})
        if not isinstance(modules, dict):
            modules = {}
            record["read_error"] = "modules 不是对象"
        selected = select(record, ("read_error", "versions", "environment", "cann"))
        selected["modules"] = {
            name: location
            for name, location in modules.items()
            if name in MODULE_NAMES or (name.startswith("triton.") and name.endswith(".driver"))
        }
        key = json.dumps(selected, ensure_ascii=False, sort_keys=True)
        groups.setdefault(key, []).append(path.name)
    lines = [f"找到 {len(paths)} 份运行记录；最多读取 {FILE_LIMIT} 份，相同内容合并。"]
    for key, sources in groups.items():
        lines.append("> 来源：" + ", ".join(sources) + "\n\n" + block(json.loads(key), 6 * 1024))
    if not paths:
        lines.append("缺失 Worker 运行版本记录。")
    return "\n\n".join(lines)


def client_evidence(root):
    paths = sorted(path for path in root.rglob("summary.json") if "workers" not in path.relative_to(root).parts)
    parts = [f"找到 {len(paths)} 个客户端汇总，最多展示 {FILE_LIMIT} 个。"]
    for path in paths[:FILE_LIMIT]:
        summary = read_json(path)
        record = select(
            summary,
            (
                "read_error",
                "status",
                "scenario",
                "error",
                "started_ns",
                "performance_valid",
                "mixed_observed_on_all_ranks",
                "complete",
                "completed_points",
                "failed_points",
                "expected_points",
                "failure",
            ),
        )
        rank_traces = summary.get("rank_traces", {})
        if not isinstance(rank_traces, dict):
            rank_traces = {}
            record["read_error"] = "rank_traces 不是对象"
        record["rank_coverage"] = {
            name: select(row, ("mixed_steps", "prefill_steps", "decode_steps")) for name, row in rank_traces.items()
        }
        points = summary.get("points", summary.get("runs", summary.get("requests", [])))
        if not isinstance(points, list):
            points = []
            record["read_error"] = "测试点列表格式错误"
        record["points"] = [
            select(
                point,
                (
                    "case",
                    "warmup",
                    "status",
                    "input_tokens",
                    "output_tokens",
                    "num_prompts",
                    "concurrency",
                    "repeat",
                    "completed",
                    "failed",
                    "failure",
                    "output_throughput",
                    "mean_ttft_ms",
                    "mean_tpot_ms",
                    "cached_tokens",
                    "error",
                ),
            )
            for point in points[:64]
        ]
        record["points_omitted"] = max(0, len(points) - 64)
        parts.append(f"> 来源：{path.relative_to(root)}\n\n" + block(record))
        for point in points:
            if not isinstance(point, dict):
                continue
            if point.get("status") not in ("failed", "running"):
                continue
            # Use local paths only, even when a report was copied from another host.
            case = point.get("case", "")
            if case and Path(case).name == case:
                directory = case
                if type(point.get("concurrency")) is int and type(point.get("repeat")) is int:
                    directory = f"{case}_c{point['concurrency']}_r{point['repeat']}"
                log = path.parent / directory / "bench.log"
                parts.append(f"> {log.relative_to(root)}\n\n" + block(log_excerpt(log), 5 * 1024))
                for extra in ("validation.log", "warm-rank0.log"):
                    extra_path = log.with_name(extra)
                    if extra_path.is_file():
                        parts.append(f"> {extra_path.relative_to(root)}\n\n" + block(log_excerpt(extra_path), 3 * 1024))
                result_path = log.with_name("result.json")
                if result_path.is_file():
                    result = read_json(result_path)
                    details = select(
                        result,
                        (
                            "read_error",
                            "completed",
                            "failed",
                            "total_input_tokens",
                            "total_output_tokens",
                            "mean_ttft_ms",
                            "mean_tpot_ms",
                        ),
                    )
                    errors = result.get("errors", [])
                    if isinstance(errors, list):
                        unique = dict.fromkeys(error for error in errors if isinstance(error, str) and error)
                        details["first_errors"] = [clipped(error, 1600) for error in list(unique)[:3]]
                    parts.append(f"> {result_path.relative_to(root)}\n\n" + block(details, 6 * 1024))
            break
    if not paths:
        parts.append("缺失客户端 summary.json；不能据此判断请求是否完成。")
    return "\n\n".join(parts)


def mapped_libraries(root):
    parts = []
    paths = sorted((root / "workers").glob("rank*-pid*.*.maps"))
    latest = {}
    priority = {"init": 0, "before_requests": 1, "first_mixed": 2, "exception": 3}
    for path in paths:
        name, stage, _ = path.name.split(".", 2)
        if name not in latest or priority.get(stage, -1) > priority.get(latest[name][0], -1):
            latest[name] = (stage, path)
    for _, path in list(latest.values())[:8]:
        entries = {}
        with path.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                fields = line.split(maxsplit=5)
                if len(fields) == 6 and "x" in fields[1] and any(s in fields[5].lower() for s in LIBRARY_MARKERS):
                    entries.setdefault(fields[5].strip(), line.strip())
        parts.append(
            f"> {path.name}：相关可执行映射 {len(entries)} 项\n\n" + block("\n".join(list(entries.values())[:40]))
        )
    return "\n\n".join(parts) or "缺失动态库映射。"


def communication_evidence(path):
    if not path.is_file():
        return "缺失 serve.log。"
    first = []
    last = deque(maxlen=24)
    count = 0
    with path.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            if "ASCEND_HCCL_PG " not in line:
                continue
            count += 1
            entry = f"L{number}: {line.rstrip()}"
            if len(first) < 24:
                first.append(entry)
            else:
                last.append(entry)
    omitted = count - len(first) - len(last)
    middle = [f"...省略 {omitted} 条进程组记录..."] if omitted else []
    return block("\n".join(first + middle + list(last)), 24 * 1024) if count else "未找到进程组创建/复用记录。"


def render_run(root):
    record = read_json(root / "service-runtime.json")
    config = select(
        record,
        (
            "read_error",
            "status",
            "model_path",
            "server_revision",
            "versions",
            "launcher_python",
            "distributed_environment",
            "diagnostics",
            "serving_config",
            "execution",
            "artifacts",
        ),
    )
    parts = [f"## 运行目录：{root}\n", "### 启动配置\n", block(config)]
    if (root / "summary.json").is_file() and not (root / "serve.log").exists() and not (root / "workers").exists():
        parts.extend(["### 官方吞吐客户端结果\n", client_evidence(root)])
        return "\n\n".join(parts)
    for name in ("commit.txt", "worktree.txt", "core_pattern.txt"):
        path = root / name
        if path.is_file():
            parts.append(f"> {name}\n\n" + block(log_excerpt(path, head_lines=12, tail_lines=0), 2048))
    parts.extend(["### 测试完成情况\n", client_evidence(root), "### Worker 概况\n"])
    paths = sorted((root / "workers").glob("rank*-pid*.jsonl"))
    rows = []
    parts.append(f"找到 {len(paths)} 个 Worker 日志，最多展示 8 个。\n")
    if not paths:
        parts.append("缺失 Worker JSONL，无法判断目标形状及执行阶段。\n")
    for path in paths[:8]:
        evidence = scan_worker(path)
        rows.append((path, evidence))
        counts = evidence["counts"]
        parts.append(
            f"- `{path.name}`：调度开始 {counts.get('steps_started', 0)} 步，"
            f"execute_model 返回 {counts.get('steps_returned', 0)} 步，"
            f"目标形状 {counts.get('mixed_steps', 0)} 步，"
            f"异常事件 {counts.get('errors', 0)} 条；"
            f"坏行 {counts.get('invalid_lines', 0)}，未完整写入行 {counts.get('incomplete_lines', 0)}。"
        )
    parts.append(
        "\n以上覆盖数统计整个服务生命周期；客户端汇总中的覆盖数只统计对应客户端运行。"
        "execute_model 返回不代表采样或 HTTP 请求已经成功。\n"
    )
    parts.extend(["### 服务端首批错误与末尾日志\n", block(log_excerpt(root / "serve.log"), 24 * 1024)])
    parts.extend(["### 启动时的通信分组\n", communication_evidence(root / "serve.log")])
    for path, evidence in rows:
        parts.extend([f"### {path.name}\n", block(evidence, 16 * 1024)])
    parts.append("### 致命信号与线程栈\n")
    faults = sorted((root / "workers").glob("*.faults.log"))
    parts.append(f"找到 {len(faults)} 个栈文件，最多展示 8 个。\n")
    for path in faults[:8]:
        parts.append(f"> {path.name}\n\n" + block(fault_excerpt(path), 8 * 1024))
    if not faults:
        parts.append("缺失 faults.log。\n")
    parts.extend(["### 运行版本与模块路径\n", runtime_evidence(root), "### 动态库映射\n", mapped_libraries(root)])
    return "\n\n".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dirs", type=Path, nargs="+", help="server, official benchmark or diagnostic run directories"
    )
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--max-kib", type=int, default=256, help="maximum Markdown size, default 256 KiB")
    args = parser.parse_args(argv)
    if args.max_kib < 16:
        parser.error("--max-kib must be at least 16")
    roots = list(dict.fromkeys(path.resolve() for path in args.run_dirs))
    if any(not path.is_dir() for path in roots):
        parser.error("Every run_dir must be an existing directory")
    if args.output.suffix.lower() != ".md":
        parser.error("Output must be a .md file")
    output = args.output.resolve()
    if output.exists():
        parser.error("Output already exists; choose a new filename to preserve existing files")
    header = "# VQ2A8 崩溃诊断摘要\n\n仅整理已有结果，未重新运行测试。"
    header += "日志保留源文件行号；缺失、截断或损坏的数据会明确标注。"
    header += "最后出现的阶段是故障暴露位置，不能单独证明根因。\n\n"
    budget = args.max_kib * 1024
    per_run = (budget - len(header.encode("utf-8"))) // len(roots)
    if per_run < 4096:
        parser.error("Too many runs for this size limit; increase --max-kib")
    sections = [bounded_markdown(render_run(root), per_run - 2) for root in roots]
    report = header + "\n\n".join(sections)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(report)
    print(f"已生成：{output} ({output.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
