#!/usr/bin/env python3
"""用最小 AIV Delay 流水对比 eager 与 GraphEx 的双流下发。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument(
        "--execution", choices=("eager", "graphex"), default="graphex"
    )
    parser.add_argument(
        "--graphex-stream-api",
        choices=("native", "torchair"),
        default="native",
        help="GraphEx多流API；native为新版torch.npu Stream/Event路径",
    )
    parser.add_argument(
        "--native-events",
        action="store_true",
        help="native路径显式加入Event；旧torch_npu wheel可能在stream_id类型检查处失败",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--dump-fx", action="store_true")
    parser.add_argument("--with-msprof", action="store_true")
    parser.add_argument(
        "--profile-dir", type=Path, default=None
    )
    parser.add_argument("--msprof-bin", default="msprof")
    return parser.parse_args()


def run_under_msprof(args: argparse.Namespace) -> int:
    profile_dir = (
        args.profile_dir
        or Path(
            f"dual_stream_probe_{args.execution}_"
            f"{args.graphex_stream_api}"
            f"{'_events' if args.native_events else ''}_msprof"
        )
    ).resolve()
    if profile_dir.exists() and any(profile_dir.iterdir()):
        raise ValueError(f"profile-dir必须为空：{profile_dir}")
    profile_dir.mkdir(parents=True, exist_ok=True)
    child = [
        sys.executable, str(Path(__file__).resolve()),
        "--device", args.device,
        "--execution", args.execution,
        "--graphex-stream-api", args.graphex_stream_api,
        *(["--native-events"] if args.native_events else []),
        "--warmup", str(args.warmup),
        "--iterations", str(args.iterations),
        *(["--dump-fx"] if args.dump_fx else []),
    ]
    command = [
        args.msprof_bin,
        f"--application={shlex.join(child)}",
        f"--output={profile_dir}",
        "--task-time=on",
        "--export=on",
    ]
    print(f"REPRODUCE_COMMAND: {shlex.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        return completed.returncode

    sys.path.insert(0, str(ROOT / "test"))
    from analyze_remote_offload_msprof import invocations, read_tasks

    delays = invocations(read_tasks(profile_dir), ("a5aivdelay",))
    required = args.iterations * 4
    if len(delays) < required:
        raise RuntimeError(
            f"A5AivDelay调用数不足：actual={len(delays)} required={required}"
        )
    measured = delays[-required:]
    streams = Counter(task.stream_id for task in measured if task.stream_id)
    expected_counts = sorted((args.iterations, args.iterations * 3))
    passed = len(streams) == 2 and sorted(streams.values()) == expected_counts
    print(
        "GRAPH_DUAL_STREAM_MSPROF "
        f"execution={args.execution} stream_api={args.graphex_stream_api} "
        f"streams={dict(streams)} "
        f"expected_counts={expected_counts} "
        f"status={'pass' if passed else 'fail'}",
        flush=True,
    )
    return 0 if passed else 1


def run_probe(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT / "torch_extension"))
    import torch
    import torch_npu
    import kvcache_scatter_copy_custom_ops  # noqa: F401

    if args.warmup < 0 or args.iterations <= 0:
        raise ValueError("要求 warmup>=0 且 iterations>0")
    device = torch.device(args.device)
    torch_npu.npu.set_device(device)

    tickets = [
        torch.zeros((1,), dtype=torch.int64, device=device) for _ in range(4)
    ]
    if args.execution == "eager":
        compute_stream = torch.npu.current_stream(device)
        io_stream = torch.npu.Stream(device=device)
        events = []
        for _ in range(args.warmup + args.iterations):
            torch.ops.custom.aiv_delay.default(tickets[0], 100)
            fork = torch.npu.Event()
            fork.record()
            with torch.npu.stream(io_stream):
                io_stream.wait_event(fork)
                torch.ops.custom.aiv_delay.default(tickets[1], 700)
                done = torch.npu.Event()
                done.record()
            torch.ops.custom.aiv_delay.default(tickets[2], 400)
            compute_stream.wait_event(done)
            torch.ops.custom.aiv_delay.default(tickets[3], 100)
            events.extend((fork, done))
    elif args.graphex_stream_api == "native":
        class Probe(torch.nn.Module):
            def forward(self, compute0, io, compute1, compute2):
                io_stream = torch.npu.Stream()
                torch.ops.custom.aiv_delay.default(compute0, 100)
                if args.native_events:
                    fork = torch.npu.Event()
                    fork.record()
                with torch.npu.stream(io_stream):
                    if args.native_events:
                        fork.wait(io_stream)
                    torch.ops.custom.aiv_delay.default(io, 700)
                    if args.native_events:
                        done = torch.npu.Event()
                        done.record()
                torch.ops.custom.aiv_delay.default(compute1, 400)
                if args.native_events:
                    done.wait(torch.npu.current_stream())
                torch.ops.custom.aiv_delay.default(compute2, 100)
                return ()

    else:
        import torchair
        from torchair.scope import npu_stream_switch

        class Probe(torch.nn.Module):
            def forward(self, compute0, io, compute1, compute2):
                torch.ops.custom.aiv_delay.default(compute0, 100)
                fork = torchair.ops.record()
                with npu_stream_switch(
                    "dual_stream_probe_io", stream_priority=0
                ):
                    torchair.ops.wait([fork])
                    torch.ops.custom.aiv_delay.default(io, 700)
                    done = torchair.ops.record()
                torch.ops.custom.aiv_delay.default(compute1, 400)
                torchair.ops.wait([done])
                torch.ops.custom.aiv_delay.default(compute2, 100)
                return ()

    if args.execution == "graphex":
        print(
            "GRAPH_DUAL_STREAM_API "
            f"stream_api={args.graphex_stream_api} "
            f"native_events={int(args.native_events)} "
            "expected_scope_namespace="
            f"{'npugraph_ex' if args.graphex_stream_api == 'native' else 'air'}",
            flush=True,
        )
        backend = "npugraph_ex"
        if args.dump_fx:
            from torch._dynamo.backends.registry import lookup_backend

            delegate = lookup_backend("npugraph_ex")

            def dump_and_compile(graph_module, example_inputs):
                targets = Counter(
                    str(node.target) for node in graph_module.graph.nodes
                    if node.op == "call_function"
                )
                print(
                    "GRAPH_DUAL_STREAM_FX "
                    f"stream_api={args.graphex_stream_api} "
                    f"targets={dict(targets)}",
                    flush=True,
                )
                print(graph_module.code, flush=True)
                return delegate(graph_module, example_inputs)

            backend = dump_and_compile

        compiled = torch.compile(Probe(), backend=backend, fullgraph=True)
        for _ in range(args.warmup + args.iterations):
            compiled(*tickets)
    torch_npu.npu.synchronize()
    print(
        "GRAPH_DUAL_STREAM_PROBE_OK "
        f"execution={args.execution} stream_api="
        f"{args.graphex_stream_api if args.execution == 'graphex' else 'native'} "
        f"native_events={int(args.native_events)} "
        "graph_instances="
        f"{int(args.execution == 'graphex')} named_io_scopes="
        f"{int(args.execution == 'graphex')} "
        "delays_per_replay=4 expected_compute_delays=3 expected_io_delays=1",
        flush=True,
    )
    return 0


def main() -> int:
    args = parse_args()
    return run_under_msprof(args) if args.with_msprof else run_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
