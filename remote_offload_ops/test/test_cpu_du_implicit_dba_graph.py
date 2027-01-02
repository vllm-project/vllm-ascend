#!/usr/bin/env python3
"""验证 GraphEx 固定地址 CPU DU runtime 的 parity/layer generation 协议。"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch_npu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "torch_extension"))
from kvcache_scatter_copy_custom_ops import SwappedCpuDuImplicitDbaRuntime  # noqa: E402

B, Q, K, C, N, U, H = 32, 4, 2048, 8192, 10000, 8192, 16384
LAYERS, STEPS = 2, 3
TIMEOUT_S = float(os.environ.get("CPU_DU_GRAPH_TIMEOUT_S", "30"))


def swapped(shape, dtype, device):
    return torch_npu.empty_with_swapped_memory(shape, dtype=dtype, device=device)


def main() -> None:
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)
    routes = torch.stack([
        torch.cat((
            torch.arange(K - miss, dtype=torch.int32),
            torch.arange(C, C + miss, dtype=torch.int32),
        ))
        for miss in (0, 100, 200, 300)
    ]).repeat(B, 1).view(B * Q, 1, K)
    prefix = (2, LAYERS)
    topk = swapped((*prefix, B * Q, 1, K), torch.int32, device)
    source = swapped((*prefix, B * Q, K), torch.int32, device)
    attention = swapped((*prefix, B * Q, 1, 2308), torch.int32, device)
    query_misses = swapped((*prefix, B * Q), torch.int32, device)
    hcomm_source = swapped((*prefix, B, 1, H), torch.int32, device)
    hcomm_dst = swapped(hcomm_source.shape, torch.int32, device)
    hcomm_count = swapped((*prefix, B), torch.int32, device)
    union = [swapped((*prefix, B, U), torch.int32, device) for _ in range(6)]
    hit_count = swapped((*prefix, B), torch.int32, device)
    generation = swapped((*prefix, 2), torch.int64, device)
    ready = swapped((*prefix, 2), torch.int64, device)
    generation.zero_()
    ready.zero_()
    state = torch.full((STEPS, LAYERS, B, N), -1, dtype=torch.int32)
    state[..., :C] = torch.arange(C, dtype=torch.int32)
    runtime = SwappedCpuDuImplicitDbaRuntime(
        first_cpu=-1, state_commit_mode=1
    )
    runtime.register_graph_pipeline(
        topk, state, torch.full((B,), C, dtype=torch.int32),
        torch.full((B,), N, dtype=torch.int32), source, attention,
        query_misses, hcomm_source, hcomm_dst, hcomm_count,
        *union, hit_count, generation, ready, STEPS,
    )
    torch_npu.npu.synchronize()
    runtime.start()
    schedule = torch.arange(
        1, STEPS * LAYERS * 2 + 1, dtype=torch.int64
    ).view(STEPS, LAYERS, 2)
    try:
        for step in range(STEPS):
            parity = step & 1
            topk[parity].fill_(-1)
            topk[parity].copy_(routes.expand(LAYERS, -1, -1, -1).to(device))
            generation[parity].copy_(schedule[step])
            torch_npu.npu.synchronize()
            deadline = time.monotonic() + TIMEOUT_S
            while True:
                snapshot = runtime.debug_graph_state()
                if torch.equal(
                    snapshot["ready_generations"][parity], schedule[step]
                ):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"CPU DU graph step={step} timeout; "
                        f"generation={snapshot['generations'].tolist()} "
                        f"ready={snapshot['ready_generations'].tolist()} "
                        f"completed={snapshot['group_completed'].tolist()} "
                        "stages=[generation_seen,topk_ready,metadata_done,"
                        f"publish_done]:{snapshot['worker_stages'].tolist()}"
                    )
            print(
                f"CPU_DU_GRAPH_PROGRESS step={step} "
                f"ready={schedule[step].tolist()}",
                flush=True,
            )
        runtime.wait_all()
    except BaseException:
        runtime.cancel()
        runtime.wait_all()
        raise
    torch_npu.npu.synchronize()
    for parity in range(2):
        last = max(step for step in range(STEPS) if (step & 1) == parity)
        if not torch.equal(ready[parity].cpu(), schedule[last]):
            raise AssertionError("ready generation 没有发布当前 parity 的最后一轮")
    if not bool((hcomm_count.cpu() == 300).all()):
        raise AssertionError("Graph CPU DU union miss 数错误")
    request_profile, group_profile = runtime.profile_records()
    if request_profile.shape != (STEPS, LAYERS, B, 16):
        raise AssertionError("Graph CPU DU request profile shape 错误")
    if group_profile.shape != (STEPS, LAYERS, 2):
        raise AssertionError("Graph CPU DU group profile shape 错误")
    if bool((request_profile[..., 15] < request_profile[..., 14]).any()):
        raise AssertionError("Graph CPU DU mapped flush时间戳不是单调递增")
    print("CPU_DU_IMPLICIT_DBA_GRAPH_TEST passed=1 failed=0", flush=True)


if __name__ == "__main__":
    main()
