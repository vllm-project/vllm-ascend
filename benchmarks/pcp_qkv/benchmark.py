# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run from the checkout on one trusted A3 host.

torchrun --standalone --nproc-per-node=2 -m benchmarks.pcp_qkv.benchmark --breakdown
torchrun --standalone --nproc-per-node=4 -m benchmarks.pcp_qkv.benchmark --tokens 8192
"""

import argparse
import os
import socket
import statistics
import time
from contextlib import contextmanager
from datetime import timedelta
from functools import partial

import torch
import torch.distributed as dist
import torch.multiprocessing.reductions as reductions
import torch_npu
from torch_npu.multiprocessing.reductions import rebuild_npu_tensor

from vllm_ascend.ops.triton.qfa_pcp_prepare import prepare_qfa_pcp

from .layout import BLOCK, DIM, KV_HEADS, PAGE_BYTES, PAYLOAD, Q_HEADS, SCALE_BYTES, Layout, cases, split_programs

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


def _reference(q, k, v, v_scale, layout, pitch, breakdown):
    """Independently reconstruct each receiver from the logical front/back shards."""
    rank = dist.get_rank()
    q8, qs = torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
    k8, ks = torch_npu.npu_dynamic_quant(k, dst_type=torch.int8)
    v8 = torch_npu.npu_quantize(v, v_scale, None, torch.int8, axis=1, div_mode=True)
    packet = torch.cat((k8.cpu().flatten(1), v8.cpu().flatten(1), ks.cpu().contiguous().view(torch.int8)), dim=1)
    inputs = [torch.empty_like(packet) for _ in range(layout.ranks)]
    dist.all_gather(inputs, packet)
    blank = torch.full((layout.pages + 2, pitch), CANARY, dtype=torch.int8)

    def nz(rows):
        return rows.reshape(layout.pages, BLOCK, KV_HEADS, DIM // 32, 32).permute(0, 2, 3, 1, 4).flatten(1)

    def replica(receiver, sender=None):
        # A physical page can contain rows from two senders. Fill absent rows
        # before reordering so that even a partial overwrite is detected.
        shards = torch.stack(inputs)
        if sender is not None:
            shards[1 - sender].fill_(CANARY)
        front, back = shards.chunk(2, dim=1)
        ordered = torch.cat((front, back.flip(0)), dim=0).reshape(layout.pages, BLOCK, -1)
        keys, values, scales = ordered.split((KV_HEADS * DIM, KV_HEADS * DIM, KV_HEADS * 4), dim=-1)
        scale_bytes = scales.reshape(layout.pages, BLOCK, KV_HEADS, 4).transpose(1, 2).flatten(1)
        expected = blank.clone()
        expected[layout.page_table(receiver), :PAGE_BYTES] = torch.cat((nz(keys), scale_bytes, nz(values)), dim=1)
        return expected

    caches = {"ipc": (replica(rank), blank)}
    if breakdown:
        local = replica(rank, rank)
        caches.update(
            none=(blank, blank),
            local=(local, blank),
            peer=(replica(rank, 1 - rank), blank),
            local_pair=(local, replica(1 - rank, rank)),
        )
    return q8.cpu(), qs.cpu().T.contiguous(), caches


def _check_cache(actual, expected):
    end = PAYLOAD + SCALE_BYTES
    torch.testing.assert_close(actual[:, :PAYLOAD], expected[:, :PAYLOAD], rtol=0, atol=0)
    torch.testing.assert_close(actual[:, end:], expected[:, end:], rtol=0, atol=0)
    scales = actual[:, PAYLOAD:end].view(torch.float32)
    reference = expected[:, PAYLOAD:end].view(torch.float32)
    # Guard pages and untouched rows must retain the exact sentinel bytes.
    # The scale fields of adjacent pages are separated by the V and K payloads.
    untouched = (expected[:, PAYLOAD:end].unflatten(1, (-1, 4)) == CANARY).all(dim=-1)
    torch.testing.assert_close(scales[untouched], reference[untouched], rtol=0, atol=0)
    torch.testing.assert_close(scales, reference, rtol=1e-6, atol=0)


def _check(case, outputs, buffers, expected):
    q8, qs = outputs
    ref_q, ref_s, caches = expected
    error = None
    try:
        if case.writes_q:
            torch.testing.assert_close(q8.cpu(), ref_q, rtol=0, atol=0)
            torch.testing.assert_close(qs.cpu(), ref_s, rtol=1e-6, atol=0)
        else:
            assert (q8.cpu() == -128).all() and qs.cpu().isnan().all(), "KV-only launch modified Q"
        for cache, reference in zip(buffers, caches[case.target]):
            _check_cache(cache.cpu(), reference)
    except AssertionError as exc:
        error = str(exc)
    errors = _collect(error)
    if any(errors):
        raise AssertionError(f"{case.name} output mismatch by rank: {errors}")


def _measure(launch, repeats, reset):
    start = torch.npu.Event(enable_timing=True)
    stop = torch.npu.Event(enable_timing=True)
    samples = []
    for sample in range(repeats):
        if sample == repeats - 1:
            reset()
        _fence()
        before = time.perf_counter_ns()
        start.record()
        outputs = launch()
        stop.record()
        stop.synchronize()
        dist.barrier()  # Keep the peer's stores ordered before validation or reuse.
        wall_us = (time.perf_counter_ns() - before) / 1000
        samples.append((start.elapsed_time(stop) * 1000, wall_us))
    ranks = _collect(samples)
    device = sorted(max(r[i][0] for r in ranks) for i in range(repeats))
    wall = [max(r[i][1] for r in ranks) for i in range(repeats)]
    rank_medians = [round(statistics.median(d for d, _ in r), 2) for r in ranks]
    return outputs, statistics.median(device), device[(9 * repeats - 1) // 10], statistics.median(wall), rank_medians


def _destinations(cache, scratch, addresses, slots, rank):
    """Use the same second receiver's slots for local-pair and IPC double writes."""
    targets = {"ipc": (addresses, slots, rank), "none": (addresses, slots, rank)}
    if scratch is not None:
        peer = 1 - rank
        local_pair = torch.tensor([cache.data_ptr(), scratch.data_ptr()], device=cache.device, dtype=torch.int64)
        targets.update(
            local=(addresses[:1], slots[rank : rank + 1], 0),
            peer=(addresses[1:], slots[peer : peer + 1], 0),
            local_pair=(local_pair, slots, rank),
        )
    return targets


def run(layout, q_programs, repeats, breakdown=False, warmup=3):
    """Measure synchronized PCP workers, including native Q allocations but excluding setup, checks and JIT."""
    rank = dist.get_rank()
    device = torch.device("npu", torch.npu.current_device())
    cores = torch.npu.get_device_properties(device).vector_core_num
    split = split_programs(cores, cores // 2 if q_programs is None else q_programs)
    if len(set(_collect((socket.gethostname(), layout, cores, split, repeats, breakdown, warmup)))) != 1:
        raise ValueError("Expected identical parameters and devices on a single host")
    if breakdown and layout.ranks != 2:
        raise ValueError("The single-peer breakdown requires PCP2")
    rng = torch.Generator().manual_seed(3700 + rank)

    def data(heads):
        return torch.randn(layout.local, heads, DIM, generator=rng, dtype=torch.bfloat16).to(device)

    q, k, v = data(Q_HEADS), data(KV_HEADS), data(KV_HEADS)
    v_scale = torch.tensor([0.015625, 0.03125], device=device, dtype=torch.float32)
    pitch = PAGE_BYTES if breakdown else PITCH
    expected = _reference(q, k, v, v_scale, layout, pitch, breakdown)
    q8 = torch.empty_like(q, dtype=torch.int8)
    qs = torch.empty((Q_HEADS, layout.local), device=device, dtype=torch.float32)
    cache = torch.empty((layout.pages + 2, pitch), dtype=torch.int8, device=device)
    scratch = torch.empty_like(cache) if breakdown else None
    buffers = (cache, scratch) if scratch is not None else (cache,)
    # Match the serving [receiver, sender, token] view with a noncompact receiver stride.
    table = torch.empty((layout.ranks, layout.ranks, layout.local), dtype=torch.int32)
    for sender in range(layout.ranks):
        table[:, sender, :] = torch.tensor(layout.slot_rows(sender), dtype=torch.int32)
    slots = table.to(device)[:, rank, :]
    if rank == 0:
        print(
            f"{layout} local={layout.local} Q={tuple(q.shape)} KV={tuple(k.shape)} block={BLOCK} pitch={pitch} "
            f"slot_stride={slots.stride()} cores={cores} split={split} warmup={warmup} repeats={repeats}",
            flush=True,
        )

    def reset():
        for buf in buffers:
            buf.fill_(CANARY)
        q8.fill_(-128)
        qs.fill_(float("nan"))

    with _map_replicas(cache) as addresses:
        targets = _destinations(cache, scratch, addresses, slots, rank)

        def launch(case):
            ptrs, dest_slots, sender_rank = targets[case.target]
            for programs in case.launches:
                prepare_qfa_pcp(
                    q,
                    k,
                    v,
                    v_scale,
                    ptrs,
                    dest_slots,
                    sender_rank,
                    layout.pages + 2,
                    BLOCK,
                    pitch,
                    programs=programs,
                    out=None if case.native_q else (q8, qs),
                )
            if case.native_q:
                native, scale = torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
                return native, scale.t().contiguous()
            return q8, qs

        for case in cases(cores, split, breakdown):
            if rank == 0:
                print(f"warming {case.name}", flush=True)
            runner = partial(launch, case)
            reset()
            _fence()
            for _ in range(warmup):
                outputs = runner()
                _fence()
            _check(case, outputs, buffers, expected)
            outputs, median, p90, wall, per_rank = _measure(runner, repeats, reset)
            _check(case, outputs, buffers, expected)
            if rank == 0:
                print(
                    f"{layout} {case.name} launches={case.launches} native_q={case.native_q} "
                    f"max_rank_median_us={median:.2f} "
                    f"fenced_us={wall:.2f} p90_us={p90:.2f} rank_medians_us={per_rank} check=PASS",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, help="Global tokens (default 15232 for --breakdown, 8192 otherwise)")
    parser.add_argument("--breakdown", action="store_true", help="Isolate Q, local writes and IPC on PCP2")
    parser.add_argument("--q-programs", type=int, help="Number of Q programs in the fused grid (default: half)")
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    tokens = args.tokens if args.tokens is not None else (15232 if args.breakdown else 8192)
    layout = Layout(int(os.environ["WORLD_SIZE"]), tokens)
    if int(os.environ["LOCAL_WORLD_SIZE"]) != layout.ranks or min(args.repeats, args.warmup) < 1:
        parser.error("Use a single node and positive warmup and repeat counts")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(minutes=5))
    try:
        run(layout, args.q_programs, args.repeats, args.breakdown, args.warmup)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
