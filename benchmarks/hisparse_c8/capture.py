# SPDX-License-Identifier: Apache-2.0
"""Launch two local TP2 Qwen C8 Decode services and record a full-batch MTP2 window."""

import argparse
import asyncio
import hashlib
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import aiohttp
import regex as re
from starlette.requests import Request
from starlette.responses import JSONResponse

PAGES = {96: 204, 104: 324, 112: 426}
PROMPT = 131072
OUTPUT = 3072
MODEL = "qsa-c8"
CAPTURE = [
    *range(1, 51),
    52,
    56,
    60,
    64,
    68,
    72,
    74,
    76,
    78,
    80,
    81,
    82,
    83,
    84,
    85,
    86,
    88,
    90,
    92,
    96,
    104,
    112,
    120,
    128,
]


class TraceControl:
    """Local-only middleware in the two dedicated benchmark servers."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in ("/qsa-start", "/qsa-flush"):
            return await self.app(scope, receive, send)
        req = Request(scope, receive)
        if req.method != "POST" or not req.client or req.client.host != "127.0.0.1":
            return await JSONResponse({}, status_code=403)(scope, receive, send)
        # Only the launcher writes this file. Neither file names nor RPC names
        # can be supplied in an HTTP request.
        config = json.loads(Path("trace_config.json").read_bytes())
        if scope["path"] == "/qsa-start":
            method = "start_trace"
            args = tuple(config[k] for k in ("directory", "dp", "batch", "cold_pages"))
        else:
            method = "flush_trace"
            args = tuple(json.loads(Path("window.json").read_bytes()))
        result = await req.app.state.engine_client.collective_rpc(method, args=args, timeout=120)
        return await JSONResponse(result)(scope, receive, send)


def command(args, dp):
    transfer = dict(
        kv_connector="HiSparseConnector",
        kv_role="kv_consumer",
        kv_connector_extra_config=dict(
            host_pool_gib=128,
            qsa_resident_max_len=PROMPT + OUTPUT,
            qsa_cold_start=256,
            qsa_cold_pages=PAGES[args.concurrency],
        ),
    )
    graph = dict(cudagraph_mode="FULL_DECODE_ONLY", decode_cudagraph_capture_request_sizes=CAPTURE)
    extra = dict(
        enable_cpu_binding=True,
        enable_shared_expert_dp=True,
        enable_fused_mc2=0,
        enable_flashcomm1=True,
        multistream_overlap_shared_expert=True,
        ascend_compilation_config=dict(
            fuse_norm_quant=False, enable_npugraph_ex=True, enable_static_kernel=False, enable_super_kernel=False
        ),
        scheduler_config=dict(recompute_scheduler_enable=False),
    )
    options = {
        "host": "127.0.0.1",
        "port": args.port + dp,
        "served-model-name": MODEL,
        "kv-cache-dtype": "mxfp8",
        "kv-cache-dtype-skip-layers": 48,
        "mamba-ssm-cache-dtype": "bfloat16",
        "quantization": "ascend",
        "tensor-parallel-size": 2,
        "data-parallel-size": 2,
        "data-parallel-size-local": 1,
        "data-parallel-rank": dp,
        "data-parallel-address": args.address,
        "data-parallel-rpc-port": args.rpc_port,
        "max-model-len": PROMPT + OUTPUT,
        "max-num-seqs": 128,
        "max-num-batched-tokens": 8192,
        "gpu-memory-utilization": 0.90,
        "engram-config": dict(cpu_offload=True, dp_shared_memory=True),
        "compilation-config": graph,
        "additional-config": extra,
        "kv-transfer-config": transfer,
        "speculative-config": dict(method="qwen3_5_mtp", num_speculative_tokens=2),
        "attention-config": dict(hisparse_config=dict(device_buffer_size=6272)),
        "worker-extension-cls": "qsa_trace.TraceWorker",
        "middleware": "capture.TraceControl",
        "tool-call-parser": "qwen3_coder",
        "reasoning-parser": "qwen3",
    }
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        args.model,
        "--no-enable-prefix-caching",
        "--async-scheduling",
        "--enable-expert-parallel",
        "--enable-auto-tool-choice",
    ]
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    for k, v in options.items():
        cmd.extend(["--" + k, json.dumps(v) if isinstance(v, dict) else str(v)])
    return cmd


def launch(args, root, dp, digest, stack):
    folder = root / f"server{dp}"
    folder.mkdir()
    config = dict(
        dp=dp,
        batch=args.concurrency // 2,
        cold_pages=PAGES[args.concurrency],
        directory=str(root),
        prompt_sha256=digest,
    )
    (folder / "trace_config.json").write_text(json.dumps(config))
    cmd = command(args, dp)
    (folder / "argv.json").write_text(json.dumps(cmd, indent=2))
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join(filter(None, (str(Path(__file__).resolve().parent), env.get("PYTHONPATH")))),
        ASCEND_RT_VISIBLE_DEVICES=",".join(args.devices[2 * dp : 2 * dp + 2]),
        VLLM_HOST_IP=args.address,
        HCCL_IF_IP=args.address,
        GLOO_SOCKET_IFNAME=args.interface,
        TP_SOCKET_IFNAME=args.interface,
        HCCL_SOCKET_IFNAME=args.interface,
        VLLM_USE_V2_MODEL_RUNNER="1",
        VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS="3000",
        VLLM_ENGINE_READY_TIMEOUT_S="2400",
        OMP_PROC_BIND="false",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TASK_QUEUE_ENABLE="1",
        NO_PROXY="localhost,127.0.0.1," + args.address,
    )
    env["no_proxy"] = env["NO_PROXY"]
    env.setdefault("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("HCCL_BUFFSIZE", "1024")
    logfile = stack.enter_context((folder / "server.log").open("wb"))
    process = subprocess.Popen(
        cmd, env=env, cwd=folder, stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True
    )
    stack.callback(stop, process)
    return process


def stop(process):
    # Signal only our own process group, including its local TP workers.
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=45)
    except ProcessLookupError:
        process.wait()
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


async def ready(client, url, process):
    end = perf_counter() + 2400
    while process.poll() is None and perf_counter() < end:
        try:
            async with client.get(url + "/health", timeout=5) as r:
                if r.status == 200:
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        await asyncio.sleep(3)
    raise RuntimeError(f"Server did not start at {url}. Check server.log")


def payload(prompt, length):
    if isinstance(prompt, str):
        route = "/v1/chat/completions"
        body = dict(messages=[dict(role="user", content=prompt)])
    else:
        route = "/v1/completions"
        body = dict(prompt=prompt, add_special_tokens=False)
    body.update(
        model=MODEL,
        temperature=0,
        ignore_eos=True,
        max_tokens=length,
        stream=True,
        stream_options=dict(include_usage=True, continuous_usage_stats=True),
    )
    return route, json.dumps(body).encode()


async def generate(client, url, data, events, done):
    route, body = data
    async with client.post(url + route, data=body, headers={"Content-Type": "application/json"}) as r:
        r.raise_for_status()
        async for line in r.content:
            if done.is_set():
                return
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            item = json.loads(line[6:])
            if "error" in item:
                raise RuntimeError(item["error"])
            usage = item.get("usage") or {}
            count = usage.get("completion_tokens", 0)
            if count and (not events or count > events[-1][1]):
                if usage["prompt_tokens"] != PROMPT:
                    raise ValueError(f"Expected {PROMPT} input tokens, got {usage['prompt_tokens']}")
                events.append((perf_counter(), count))
    if not events:
        raise RuntimeError("No streaming token counts")


async def metrics(client, url):
    start = perf_counter()
    async with client.get(url + "/metrics", timeout=10) as response:
        response.raise_for_status()
        text = await response.text()
    values = {"time": (perf_counter() + start) / 2}
    for k, labels, v in re.findall(r"^vllm:(\w+)\{(.*?)\} ([\d.eE+-]+)$", text, re.M):
        if k == "prompt_tokens_by_source_total":
            k += "_" + re.search(r'source="([^"]+)"', labels)[1]
        if k.startswith(
            (
                "num_requests_",
                "num_preemptions",
                "prompt_tokens_by_source",
                "spec_decode_num_",
                "generation_tokens_total",
            )
        ):
            values[k] = values.get(k, 0) + float(v)
    return values


async def control(client, url, action):
    async with client.post(url + "/qsa-" + action, timeout=150) as r:
        r.raise_for_status()
        result = await r.json()
    if len(result) != 2 or {x["rank"] for x in result} != {0, 1}:
        raise RuntimeError("Expected both TP workers")
    return result


async def sample(client, urls):
    return await asyncio.gather(*(metrics(client, u) for u in urls))


async def idle(client, urls):
    for _ in range(120):
        pair = await sample(client, urls)
        if all(m["num_requests_running"] == m["num_requests_waiting"] == 0 for m in pair):
            return pair
        await asyncio.sleep(0.5)
    raise RuntimeError("Waiting for benchmark requests to drain timed out")


async def measure(client, urls, prompt, n):
    done = asyncio.Event()
    warm = payload(prompt, 64)
    await asyncio.gather(*(generate(client, u, warm, [], done) for u in urls))
    await idle(client, urls)
    await asyncio.gather(*(control(client, u, "start") for u in urls))
    base = await sample(client, urls)
    events = [[] for _ in range(n)]
    data = payload(prompt, OUTPUT)
    tasks = [asyncio.create_task(generate(client, urls[i % 2], data, row, done)) for i, row in enumerate(events)]
    begin = None
    samples = []
    deadline = perf_counter() + 2100
    try:
        while perf_counter() < deadline:
            for task in tasks:
                if task.done():
                    task.result()
                    raise RuntimeError("A request ended before the full-batch window completed")
            pair = await sample(client, urls)
            full = all(events)
            for row, old in zip(pair, base):
                if row.get("num_preemptions_total", 0) != old.get("num_preemptions_total", 0):
                    raise RuntimeError("Preemption detected")
                local = "prompt_tokens_by_source_total_local_compute"
                full &= row["num_requests_running"] == n // 2 and row["num_requests_waiting"] == 0
                full &= row.get(local, 0) - old.get(local, 0) == PROMPT * (n // 2)
            if full:
                now = perf_counter()
                begin = begin or now
                samples.append(pair)
                if now - begin >= 9:
                    return begin + 0.38, now - 0.21, events, samples
            elif begin is not None:
                raise RuntimeError("Lost full batch")
            await asyncio.sleep(0.2)
        raise RuntimeError("Full-batch window timed out")
    finally:
        done.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def report(lo, hi, events, samples):
    rates = []
    for row in events:
        window = [(t, n) for t, n in row if lo <= t <= hi]
        if len(window) < 3:
            raise ValueError("Incomplete stream window")
        rates.append(1000 * (window[-1][0] - window[0][0]) / (window[-1][1] - window[0][1]))
    accepted = draft = 0
    tps = 0.0
    for dp in (0, 1):
        records = [pair[dp] for pair in samples if lo <= pair[dp]["time"] <= hi]
        first, last = records[0], records[-1]
        for key in ("running", "waiting"):
            if len({x["num_requests_" + key] for x in records}) != 1:
                raise ValueError("Unstable batch")
        accepted += last["spec_decode_num_accepted_tokens_total"] - first["spec_decode_num_accepted_tokens_total"]
        proposed = last["spec_decode_num_draft_tokens_total"] - first["spec_decode_num_draft_tokens_total"]
        if proposed <= 0 or proposed != 2 * (
            last["spec_decode_num_drafts_total"] - first["spec_decode_num_drafts_total"]
        ):
            raise ValueError("Expected MTP2 counters")
        draft += proposed
        tps += statistics.linear_regression(
            [x["time"] - lo for x in records], [x["generation_tokens_total"] for x in records]
        ).slope
    return dict(
        seconds=hi - lo,
        mean_tpot_ms=statistics.mean(rates),
        output_tokens_per_second=tps,
        accepted=int(accepted),
        draft=int(draft),
        acceptance_pct=100 * accepted / draft,
    )


async def collect(args, root, prompt, digest):
    urls = [f"http://127.0.0.1:{args.port + i}" for i in range(2)]
    with ExitStack() as stack:
        workers = [launch(args, root, i, digest, stack) for i in range(2)]
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0), timeout=aiohttp.ClientTimeout(total=2300)
        ) as client:
            await asyncio.gather(*(ready(client, u, p) for u, p in zip(urls, workers)))
            print("Both services ready. Warming up and waiting for a full batch.", flush=True)
            lo, hi, events, samples = await measure(client, urls, prompt, args.concurrency)
            await idle(client, urls)
            result = report(lo, hi, events, samples)
            for i in range(2):
                (root / f"server{i}" / "window.json").write_text(json.dumps([lo, hi]))
            traces = await asyncio.gather(*(control(client, u, "flush") for u in urls))
            result["workers"] = [v for pair in traces for v in pair]
            result["h2d_mb_per_card_step"] = (
                sum(v["h2d_bytes"] for v in result["workers"]) / 1e6 / sum(v["steps"] for v in result["workers"])
            )
            (root / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
            print({k: v for k, v in result.items() if k != "workers"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Qwen3.8-Flash-Next C8 checkpoint")
    parser.add_argument("--concurrency", type=int, choices=sorted(PAGES), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory on a local filesystem")
    parser.add_argument("--address", required=True, help="Local HCCL and DP communication IPv4 address")
    parser.add_argument("--interface", required=True, help="Network interface for that address")
    parser.add_argument("--devices", nargs=4, default=["4", "5", "6", "7"])
    parser.add_argument("--port", type=int, default=29122)
    parser.add_argument("--rpc-port", type=int, default=13389)
    parser.add_argument(
        "--prompt-file", type=Path, help="JSON string giving exactly 131072 tokens after chat templating"
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print launch commands without starting workers")
    args = parser.parse_args()
    args.model = str(Path(args.model).resolve())
    if len(set(args.devices)) != 4 or not all(d.isdecimal() for d in args.devices):
        parser.error("Expected four distinct device IDs")
    if args.dry_run:
        print(json.dumps([command(args, i) for i in range(2)], indent=2))
        return
    if not (Path(args.model) / "config.json").is_file():
        parser.error("Missing config.json in checkpoint directory")
    if args.prompt_file:
        prompt = json.loads(args.prompt_file.read_bytes())
        if not isinstance(prompt, str):
            parser.error("The prompt file must contain a JSON string")
        digest = hashlib.sha256(prompt.encode()).hexdigest()
    else:
        prompt = [1000 + (i * 101) % 30001 for i in range(PROMPT)]
        digest = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
    for port in (args.port, args.port + 1):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    root = args.output.resolve()
    root.mkdir(mode=0o700, parents=True)
    asyncio.run(collect(args, root, prompt, digest))


if __name__ == "__main__":
    main()
