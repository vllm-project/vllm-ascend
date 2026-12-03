# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run fresh TP4 servers with Triton and PyTorch block-table gather."""

import argparse
import json
import os
import resource
import shlex
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from tools import summarize_vq2a8_heap as heap_summary
from tools.tests.vq2a8_benchmark_common import write_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "/mnt/share/g00872988/DeepSeek-V4-Flash-0731-32x32-noperm-hot5050125-identity-v3-20261113-scale13zero"
POLL_SECONDS = 1
STOP_TIMEOUT = 30
REPORT_KIB = 256


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument(
        "--moe-comm-method",
        choices=("allgather", "auto"),
        default="allgather",
        help="use the same MoE communication in both variants; default skips MC2 initialization but keeps EP4",
    )
    parser.add_argument("--variants", nargs="+", choices=("triton", "torch"), default=["triton", "torch"])
    parser.add_argument("--output", type=Path, help="new run directory; default benchmark-results/gather-ab/TIMESTAMP")
    parser.add_argument("--report-dir", type=Path, default=REPO_ROOT / "docs/vq2a8")
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--bench-timeout", type=int, default=3600, help="timeout for each client benchmark point")
    parser.add_argument("--dry-run", action="store_true", help="print commands without starting or stopping processes")
    args = parser.parse_args(argv)
    args.devices = ",".join(item.strip() for item in args.devices.split(","))
    args.model = args.model.expanduser().resolve()
    if len(args.variants) != len(set(args.variants)):
        parser.error("Each variant may appear only once")
    if len(set(args.devices.split(","))) != 4 or any(not item.strip() for item in args.devices.split(",")):
        parser.error("--devices must select four distinct devices")
    if not 1 <= args.port <= 65535 or min(args.startup_timeout, args.bench_timeout) <= 0:
        parser.error("Port or timeout is out of range")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    args.output = (args.output or REPO_ROOT / "benchmark-results/gather-ab" / timestamp).resolve()
    args.report_dir = args.report_dir.resolve()
    return args


def commands(args, backend):
    run = args.output / backend
    server = [
        sys.executable,
        "-u",
        "-m",
        "tools.serve_vq2a8",
        "--model",
        str(args.model),
        "--no-dspark",
        "--parallel-mode",
        "tp-ep",
        "--ep-size",
        "4",
        "--moe-comm-method",
        args.moe_comm_method,
        "--max-model-len",
        "136192",
        "--max-num-batched-tokens",
        "8192",
        "--max-num-seqs",
        "64",
        "--memory-fraction",
        "0.8",
        "--block-size",
        "32",
        "--no-enable-prefix-caching",
        "--enable-log-stats",
        "--enable-prompt-tokens-details",
        "--tokenizer-mode",
        "deepseek_v4",
        "--reasoning-parser",
        "deepseek_v4",
        "--diagnostics-dir",
        str(run / "workers"),
        "--diagnostics-sync",
        "--diagnostics-gather",
        backend,
        "--runtime-record",
        str(run / "service-runtime.json"),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    client = [
        sys.executable,
        "-u",
        "-m",
        "tools.reproduce_vq2a8_heap",
        "--runtime-record",
        str(run / "service-runtime.json"),
        "--output",
        str(run / "direct16k"),
        "--scenario",
        "direct16k",
        "--concurrencies",
        "1",
        "2",
        "--decode-tokens",
        "1024",
        "--require-mixed",
        "--timeout",
        str(args.bench_timeout),
    ]
    return server, client


def server_environment(args):
    return {
        **os.environ,
        "TMPDIR": "/tmp",
        "VLLM_RPC_BASE_PATH": "/tmp",
        "ASCEND_RT_VISIBLE_DEVICES": args.devices,
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_USE_BREAKABLE_CUDAGRAPH": "0",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def wait_ready(process, port, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited {process.returncode} before readiness; see serve.log")
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, OSError):
            pass
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"Server readiness exceeded {timeout}s; see serve.log")


def stop_process_group(process):
    """Stop only the session created by this script, including orphan workers."""
    if process is None:
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=STOP_TIMEOUT)
    # The parent may already have died while its workers remain in the group.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=STOP_TIMEOUT)


def load_result(run, backend):
    client_path = run / "direct16k/summary.json"
    client = json.loads(client_path.read_text()) if client_path.is_file() else {}
    installed = {}
    for path in sorted((run / "workers").glob("rank*-pid*.jsonl")):
        with path.open() as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("phase") == "install":
                    installed[path.name] = event.get("gather_backend", "triton")
                    break
    return {
        "client_status": client.get("status", "missing"),
        "client_error": client.get("error"),
        "mixed_observed_on_all_ranks": client.get("mixed_observed_on_all_ranks", False),
        "points": client.get("points", []),
        "rank_traces": client.get("rank_traces", {}),
        "installed_backends": installed,
        "backend_verified": len(installed) == 4 and all(value == backend for value in installed.values()),
    }


def run_variant(args, row):
    backend = row["backend"]
    run = args.output / backend
    run.mkdir()
    core_pattern = Path("/proc/sys/kernel/core_pattern")
    if core_pattern.is_file():
        (run / "core_pattern.txt").write_bytes(core_pattern.read_bytes())
    server_command, client_command = commands(args, backend)
    (run / "commands.txt").write_text(shlex.join(server_command) + "\n\n" + shlex.join(client_command) + "\n")
    server = client = None
    with (run / "serve.log").open("w") as server_log, (run / "client.log").open("w") as client_log:
        try:
            # Do not accidentally send this experiment to an already running server.
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", args.port))
            row["stage"] = "startup"
            print(f"[{backend}] 启动服务，日志：{run / 'serve.log'}", flush=True)
            server = subprocess.Popen(
                server_command,
                cwd=REPO_ROOT,
                env=server_environment(args),
                stdout=server_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            wait_ready(server, args.port, args.startup_timeout)
            row["stage"] = "benchmark"
            print(f"[{backend}] 服务已就绪，运行 16K，并发 1、2；日志：{run / 'client.log'}", flush=True)
            client = subprocess.Popen(
                client_command,
                cwd=REPO_ROOT,
                stdout=client_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            # Four points: warmup and formal requests for each concurrency.
            row["client_returncode"] = client.wait(timeout=4 * args.bench_timeout + STOP_TIMEOUT)
            row.update(load_result(run, backend))
            passed = (
                row["client_returncode"] == 0
                and row["client_status"] == "passed"
                and row["mixed_observed_on_all_ranks"]
                and row["backend_verified"]
            )
            row["status"] = "passed" if passed else "failed"
        except KeyboardInterrupt:
            row["status"] = "interrupted"
        except Exception as error:
            row.update(status="failed", error=f"{type(error).__name__}: {error}")
        finally:
            try:
                stop_process_group(client)
            finally:
                stop_process_group(server)
                row["server_returncode_after_cleanup"] = None if server is None else server.returncode
    report = args.report_dir / f"vq2a8-heap-{args.output.name}-{backend}.md"
    heap_summary.main([str(run), "-o", str(report)])
    row["report"] = str(report)
    print(f"[{backend}] {row['status']}，摘要：{report}", flush=True)
    if row["status"] == "interrupted":
        raise KeyboardInterrupt


def interpretation(rows):
    by_backend = {row["backend"]: row for row in rows}
    if set(by_backend) != {"triton", "torch"} or any(row.get("stage") != "benchmark" for row in rows):
        return "两组尚未都完成请求实验，不能比较 gather 实现。"
    if not all(row.get("backend_verified") and row.get("mixed_observed_on_all_ranks") for row in rows):
        return "至少一组缺少四个 rank 的实现确认或目标混合形状覆盖，不能比较目标场景。"
    states = tuple(by_backend[name]["status"] for name in ("triton", "torch"))
    if states == ("failed", "passed"):
        return (
            "本次原实现失败、PyTorch 实现通过，支持原 gather 路径参与触发；"
            "仍需区分输入指针、kernel、启动层和历史内存损坏。"
        )
    if states == ("passed", "passed"):
        return "本次两组均通过，未复现故障，不能据此认定原问题已修复。"
    if states == ("failed", "failed"):
        return "本次两组均失败，应比较首个错误和停止阶段；替换 gather 尚未消除故障。"
    if states == ("passed", "failed"):
        return "本次原实现通过、PyTorch 实现失败，先分析参考实现的设备兼容性、语义及失败阶段。"
    return "对照尚未完成。"


def publish(args, state):
    write_json(args.output / "summary.json", state)
    lines = [
        "# VQ2A8 gather 对照实验",
        "",
        "两组均为 TP4+EP4、16K 输入、1024 输出、并发 1/2、8192 token 预算、阶段同步。每档请求数为并发×4，运行一次。",
        f"两组 MoE 通信均为 `{args.moe_comm_method}`。AllGather 模式绕过 MC2 初始化，仍使用 EP4 和 HCCL 通信。",
        "改变 MoE 通信方式也会改变执行时序；本轮结果应在相同通信方式的 A/B 之间比较。",
        "诊断数据不用于比较吞吐、TTFT 或 TPOT；服务清理后的退出码不作为独立崩溃证据。",
        "",
        "| 实现 | 状态 | 四个 rank 覆盖目标形状 | 四个 rank 实现确认 |",
        "| --- | --- | --- | --- |",
    ]
    for row in state["runs"]:
        lines.append(
            f"| {row['backend']} | {row['status']} | {row.get('mixed_observed_on_all_ranks', False)} "
            f"| {row.get('backend_verified', False)} |"
        )
    lines.extend(["", interpretation(state["runs"]), "", f"原始结果目录：`{args.output}`", ""])
    if state.get("error"):
        lines.extend([heap_summary.block(state["error"]), ""])
    budget = REPORT_KIB * 1024 // max(1, len(args.variants))
    for row in state["runs"]:
        lines.extend([f"## {row['backend']}", "", f"阶段：{row.get('stage', 'pending')}；状态：{row['status']}。", ""])
        if row.get("error"):
            lines.extend([heap_summary.block(row["error"]), ""])
        if row.get("report"):
            lines.append(heap_summary.bounded_markdown(Path(row["report"]).read_text(), budget))
    report = args.report_dir / f"vq2a8-gather-ab-{args.output.name}.md"
    temporary = report.with_suffix(".md.tmp")
    temporary.write_text(heap_summary.bounded_markdown("\n".join(lines), REPORT_KIB * 1024), encoding="utf-8")
    temporary.replace(report)
    return report


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        for backend in args.variants:
            server, client = commands(args, backend)
            print(f"[{backend}]\n{shlex.join(server)}\n{shlex.join(client)}\n")
        return 0
    args.output.mkdir(parents=True, exist_ok=False)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    _, core_limit = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (core_limit, core_limit))
    state = {
        "status": "running",
        "performance_valid": False,
        "devices": args.devices,
        "moe_comm_method": args.moe_comm_method,
        "runs": [],
    }
    try:
        for backend in args.variants:
            row = {"backend": backend, "status": "running", "stage": "pending"}
            state["runs"].append(row)
            publish(args, state)
            run_variant(args, row)
            publish(args, state)
        state["status"] = "completed"
    except KeyboardInterrupt:
        state["status"] = "interrupted"
    except Exception as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        print(state["error"], file=sys.stderr)
    finally:
        report = publish(args, state)
        print(f"对照汇总：{args.output / 'summary.json'}\n对照报告：{report}", flush=True)
    if state["status"] == "interrupted":
        return 130
    return 0 if state["status"] == "completed" and all(row["status"] == "passed" for row in state["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
