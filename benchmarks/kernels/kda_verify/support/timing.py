# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture and time paired NPU graph replays."""

import torch


def capture(fn, repeat):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        for _ in range(repeat):
            out = fn()
    return g, out


def paired(graphs, repeat, *, samples=20, warmup=15):
    # Preallocate events, warm replay, alternate execution order.
    events = [
        (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(samples * len(graphs))
    ]
    for _ in range(warmup):
        for g in graphs:
            g.replay()
    torch.npu.synchronize()
    results = [[] for _ in graphs]
    for t in range(samples):
        for offset in range(len(graphs)):
            i = (t + (offset if t % 2 == 0 else -offset)) % len(graphs)
            s, e = events[t * len(graphs) + i]
            s.record()
            graphs[i].replay()
            e.record()
            e.synchronize()
            results[i].append(s.elapsed_time(e) * 1000 / repeat)
    return results
