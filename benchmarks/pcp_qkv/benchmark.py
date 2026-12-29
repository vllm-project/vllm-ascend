# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run from the checkout on one trusted A3 host.

torchrun --standalone --nproc-per-node=2 -m benchmarks.pcp_qkv.benchmark --tokens 16384
torchrun --standalone --nproc-per-node=4 -m benchmarks.pcp_qkv.benchmark --tokens 8192
"""

import argparse
import os
import socket
import statistics
import time
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing.reductions as reductions
import torch_npu
from torch_npu.multiprocessing.reductions import rebuild_npu_tensor

from .kernel import _prepare
from .layout import BLOCK, DIM, KV_HEADS, PAGE_BYTES, PAYLOAD, Q_HEADS, SCALE_BYTES, TILE, Layout, split_programs

# Use padded physical pages to expose code that assumes a compact page stride.
PITCH = PAGE_BYTES + 512
CANARY = 53


def _collect(obj):
    result = [None] * dist.get_world_size()
    dist.all_gather_object(result, obj)
    return result


def _fence():
    # The CPU group has no ordering relationship with the NPU streams.
    torch.npu.synchronize()
    dist.barrier()


@contextmanager
def _map_replicas(cache):
    """Exchange one torch_npu reduction per importer. Use only with trusted peers."""
    rank = dist.get_rank()
    world = dist.get_world_size()
    handles = {}
    for writer in range(world):
        if writer != rank:
            rebuild, fields = reductions.reduce_tensor(cache)
            if rebuild is not rebuild_npu_tensor or len(fields) != 15:
                raise RuntimeError("Unsupported torch_npu IPC reduction")
            handles[writer] = fields
    exports = _collect(handles)
    replicas = [cache]
    try:
        for distance in range(1, world):
            owner = (rank + distance) % world
            fields = list(exports[owner][rank])
            # The reducer normally opens storage on the original device.
            # Here the *writer* needs a mapping on its own NPU.
            fields[6] = cache.device.index
            replicas.append(rebuild_npu_tensor(*fields))
        addresses = [t.data_ptr() for t in replicas]
        if len(set(addresses)) != world or any(
            t.device != cache.device or t.shape != cache.shape or t.dtype != cache.dtype or not t.is_contiguous()
            for t in replicas
        ):
            raise RuntimeError("Invalid peer cache mapping")
        yield torch.tensor(addresses, device=cache.device, dtype=torch.int64)
    finally:
        _fence()
        replicas.clear()
        dist.barrier()  # Keep the exported cache alive until every writer has unmapped it.


def _reference(q, k, v, v_scale, layout):
    """Reconstruct logical token order on CPU without using the kernel's tile plan."""
    q8, qs = torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
    k8, ks = torch_npu.npu_dynamic_quant(k, dst_type=torch.int8)
    v8 = torch_npu.npu_quantize(v, v_scale, None, torch.int8, axis=1, div_mode=True)
    packet = torch.cat((k8.cpu().flatten(1), v8.cpu().flatten(1), ks.cpu().contiguous().view(torch.int8)), dim=1)
    inputs = [torch.empty_like(packet) for _ in range(layout.ranks)]
    dist.all_gather(inputs, packet)
    front, back = torch.stack(inputs).chunk(2, dim=1)
    ordered = torch.cat((front, back.flip(0)), dim=0).reshape(layout.pages, BLOCK, -1)
    keys, values, scales = ordered.split((KV_HEADS * DIM, KV_HEADS * DIM, KV_HEADS * 4), dim=-1)

    def nz(rows):
        return rows.reshape(layout.pages, BLOCK, KV_HEADS, DIM // 32, 32).permute(0, 2, 3, 1, 4).flatten(1)

    scale_bytes = scales.reshape(layout.pages, BLOCK, KV_HEADS, 4).transpose(1, 2).flatten(1)
    expected = torch.full((layout.pages + 2, PITCH), CANARY, dtype=torch.int8)
    expected[layout.page_table(dist.get_rank()), :PAGE_BYTES] = torch.cat((nz(keys), scale_bytes, nz(values)), dim=1)
    return q8.cpu(), qs.cpu().T.contiguous(), expected


def _check(outputs, expected):
    # Compare every payload byte, including both guard pages and page padding.
    actual_q, actual_s, actual_cache = (x.cpu() for x in outputs)
    ref_q, ref_s, ref_cache = expected
    end = PAYLOAD + SCALE_BYTES
    error = None
    try:
        torch.testing.assert_close(actual_q, ref_q, rtol=0, atol=0)
        torch.testing.assert_close(actual_s, ref_s, rtol=1e-6, atol=0)
        torch.testing.assert_close(actual_cache[:, :PAYLOAD], ref_cache[:, :PAYLOAD], rtol=0, atol=0)
        torch.testing.assert_close(actual_cache[:, end:], ref_cache[:, end:], rtol=0, atol=0)
        torch.testing.assert_close(actual_cache[[0, -1]], ref_cache[[0, -1]], rtol=0, atol=0)
        torch.testing.assert_close(
            actual_cache[1:-1, PAYLOAD:end].view(torch.float32),
            ref_cache[1:-1, PAYLOAD:end].view(torch.float32),
            rtol=1e-6,
            atol=0,
        )
    except AssertionError as exc:
        error = str(exc)
    errors = _collect(error)
    if any(errors):
        raise AssertionError(f"PCP output mismatch by rank: {errors}")


def _measure(launch, repeats, reset):
    start = torch.npu.Event(enable_timing=True)
    stop = torch.npu.Event(enable_timing=True)
    samples = []
    for sample in range(repeats):
        if sample == repeats - 1:
            # The final check must not accept stale results from a previous sample.
            reset()
        _fence()
        before = time.perf_counter_ns()
        start.record()
        launch()
        stop.record()
        stop.synchronize()
        dist.barrier()  # A replica is consumable only after all writers have completed.
        wall_us = (time.perf_counter_ns() - before) / 1000
        samples.append((start.elapsed_time(stop) * 1000, wall_us))
    ranks = _collect(samples)
    return tuple(statistics.median(max(r[i][metric] for r in ranks) for i in range(repeats)) for metric in (0, 1))


def run(layout, q_programs, repeats):
    rank = dist.get_rank()
    device = torch.device("npu", torch.npu.current_device())
    cores = torch.npu.get_device_properties(device).vector_core_num
    split = split_programs(cores, cores // 2 if q_programs is None else q_programs)
    if len(set(_collect((socket.gethostname(), layout, split, repeats)))) != 1:
        raise ValueError("Expected identical parameters and devices on a single host")

    rng = torch.Generator().manual_seed(3700 + rank)

    def data(heads):
        return torch.randn(layout.local, heads, DIM, generator=rng, dtype=torch.bfloat16).to(device)

    q, k, v = data(Q_HEADS), data(KV_HEADS), data(KV_HEADS)
    v_scale = torch.tensor([0.015625, 0.03125], device=device, dtype=torch.float32)
    expected = _reference(q, k, v, v_scale, layout)
    q8 = torch.empty_like(q, dtype=torch.int8)
    qs = torch.empty((Q_HEADS, layout.local), device=device, dtype=torch.float32)
    cache = torch.empty((layout.pages + 2, PITCH), dtype=torch.int8, device=device)
    slots = torch.tensor(layout.destinations(rank), device=device, dtype=torch.int32)
    with _map_replicas(cache) as addresses:

        def launch(nq, nkv):
            _prepare[(nq + nkv,)](
                q,
                k,
                v,
                v_scale,
                q8,
                qs,
                addresses,
                slots,
                layout.local,
                nq,
                nkv,
                layout.ranks,
                Q_HEADS,
                KV_HEADS,
                DIM,
                TILE,
                BLOCK,
                PITCH,
            )

        def serial():
            launch(0, cores)
            launch(cores, 0)

        def serial_split():
            launch(0, split[1])
            launch(split[0], 0)

        def concurrent():
            launch(*split)

        def reset():
            q8.fill_(-128)
            qs.fill_(float("nan"))
            cache.fill_(CANARY)

        for mode in (serial, serial_split, concurrent):
            reset()
            _fence()
            mode()  # JIT and first execution outside timing.
            _fence()
            _check((q8, qs, cache), expected)
            device_us, wall_us = _measure(mode, repeats, reset)
            _check((q8, qs, cache), expected)
            if rank == 0:
                print(
                    f"{layout} {mode.__name__} split={split} max_rank_median_us={device_us:.2f} fenced_us={wall_us:.2f}"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=8192, help="Global tokens across the PCP group")
    parser.add_argument("--q-programs", type=int, help="Number of Q programs in the fused grid (default: half)")
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    layout = Layout(int(os.environ["WORLD_SIZE"]), args.tokens)
    if int(os.environ["LOCAL_WORLD_SIZE"]) != layout.ranks or args.repeats < 1:
        parser.error("Use a single node and a positive repeat count")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(minutes=5))
    try:
        run(layout, args.q_programs, args.repeats)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
