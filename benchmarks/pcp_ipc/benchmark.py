# SPDX-License-Identifier: Apache-2.0
"""A3 PCP4 microbenchmark. Run on four idle, mutually accessible NPU devices.

    torchrun --standalone --nproc-per-node=4 benchmarks/pcp_ipc/benchmark.py

Uses private torch_npu storage APIs and a trusted single-host store. Each
rank owns two BF16 KV heads of width 256 and a separate 32-head query.
Only aligned, equally partitioned prefills with unique valid slots are
generated. There is no replicated prefix. This measures the fused KV
exchange and PA_NZ write plus separate Q quantization, excluding setup,
JIT, validation, attention and serving. A timeout invalidates the trial.
"""

import os
import statistics
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu
from arena import TorchArena
from vllm.triton_utils import tl, triton

WORLD = 4
HEADS = 2
DIM = 256
BLOCK = 128


@triton.jit
def _round_byte(x):
    # Unit-spaced FP32 values around 1.5 * 2**23 implement ties-to-even.
    # Narrow only integral values in [-128, 127], all exact in FP16.
    rounded = ((x + 12582912.0) - 12582912.0).to(tl.float16)
    return tl.extra.cann.extension.cast(rounded, tl.int8, overflow_mode="saturate")


@triton.jit
def _ready(p, pid):
    flag = p.to(tl.pointer_type(tl.int32))
    return tl.min(tl.load(flag + pid * 16 + tl.arange(0, 8), volatile=True), 0)


@triton.jit
def _publish(p, pid, seq):
    flag = p.to(tl.pointer_type(tl.int32))
    tl.debug_barrier()
    tl.store(flag + pid * 16 + tl.arange(0, 8), tl.full((8,), 1, tl.int32) * seq)
    tl.debug_barrier()


@triton.jit
def _wait(p, pid, seq, error):
    left = 2000000
    while (_ready(p, pid) < seq) & (left > 0):
        left -= 1
    if left == 0:
        tl.store(error + pid, seq)
    tl.debug_barrier()
    return left


@triton.jit(do_not_specialize=["N", "seq", "rank"])
def _pipe(
    K,
    V,
    VS,
    slots,
    peers,
    KZ,
    VZ,
    KD,
    error,
    N,
    seq,
    rank,
    BS: tl.constexpr,
    FS: tl.constexpr,
    PS: tl.constexpr,
    DS: tl.constexpr,
    DH: tl.constexpr,
    KT: tl.constexpr,
    VT: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    T: tl.constexpr,
):
    pid = tl.program_id(0)
    count = tl.num_programs(0)
    me = tl.load(peers + rank)
    out = me.to(tl.pointer_type(tl.int8)) + 4096
    scales = me.to(tl.pointer_type(tl.float32)) + 1024
    row = tl.arange(0, T * H)
    col = tl.arange(0, D)
    off = row[:, None] * D + col[None, :]
    chunks = (N // T + count - 1 - pid) // count
    # One tile ahead: publish i while peers consume i-1. No cross-core wait.
    for stage in range(0, chunks + 1):
        if stage < chunks:
            t0 = (stage * count + pid) * T
            ko = (t0 + row // H) * KT + (row % H) * D
            vo = (t0 + row // H) * VT + (row % H) * D
            k = tl.load(K + ko[:, None] + col[None, :]).to(tl.float32)
            v = tl.load(V + vo[:, None] + col[None, :]).to(tl.float32)
            vs = tl.load(VS + row % H)
            peak = tl.max(tl.abs(k), axis=1)
            ki = _round_byte(k * tl.div_rn(127.0, tl.maximum(peak, 1.0e-30))[:, None])
            vi = _round_byte(tl.minimum(tl.maximum(tl.div_rn(v, vs[:, None]), -128.0), 127.0))
            tl.store(out + t0 * H * D + off, ki)
            tl.store(out + (N + t0) * H * D + off, vi)
            tl.store(scales + N * H * (D // 2) + t0 * H + row, peak * (1.0 / 127.0))
            _publish(me, pid, seq + stage)
        if stage > 0:
            t1 = ((stage - 1) * count + pid) * T
            for j in range(4):
                src = (rank + j) % 4
                addr = tl.load(peers + src)
                ready = _wait(addr, pid, seq + stage - 1, error)
                # Never consume an unpublished packet. The caller rejects the
                # whole trial if any participant records an error.
                if ready > 0:
                    packet = addr.to(tl.pointer_type(tl.int8)) + 4096
                    ds = addr.to(tl.pointer_type(tl.float32)) + 1024
                    # Coalesce remote DMA into contiguous tile reads in UB.
                    flat = tl.arange(0, T * H * D)
                    xbig = tl.load(packet + t1 * H * D + flat)
                    ybig = tl.load(packet + (N + t1) * H * D + flat)
                    zbig = tl.load(ds + N * H * (D // 2) + t1 * H + row)
                    # Verify the whole tile before selecting a rectangular PA_NZ store.
                    slot0 = tl.load(slots + src * N + t1).to(tl.int64)
                    pg = slot0 // B
                    ix0 = slot0 - pg * B
                    strip = tl.arange(0, T)
                    actual = tl.load(slots + src * N + t1 + strip)
                    if (ix0 + T <= B) & (tl.max(tl.abs(actual - strip - slot0.to(tl.int32)), axis=0) == 0):
                        ff = tl.arange(0, H * D // 32)
                        bx = tl.arange(0, T * 32)
                        dst0 = pg * BS + ix0 * PS + ff[:, None].to(tl.int64) * FS + bx[None, :]
                        xx = tl.permute(tl.reshape(xbig, (T, H * D // 32, 32)), (1, 0, 2))
                        yy = tl.permute(tl.reshape(ybig, (T, H * D // 32, 32)), (1, 0, 2))
                        zz = tl.trans(tl.reshape(zbig, (T, H)))
                        tl.store(KZ + dst0, tl.reshape(xx, (H * D // 32, T * 32)))
                        tl.store(VZ + dst0, tl.reshape(yy, (H * D // 32, T * 32)))
                        tl.store(KD + pg * DS + tl.arange(0, H)[:, None] * DH + ix0 + strip[None, :], zz)
                    else:
                        for u in range(T):
                            pos = t1 + u
                            slot = tl.load(slots + src * N + pos).to(tl.int64)
                            page = slot // B
                            ix = slot - page * B
                            f = tl.arange(0, H * D // 32)
                            lane = tl.arange(0, 32)
                            head = tl.arange(0, H)
                            dst = page * BS + ix * PS + f[:, None].to(tl.int64) * FS + lane[None, :]
                            x = tl.reshape(
                                tl.extra.cann.extension.extract_slice(xbig, [u * H * D], [H * D], [1]),
                                (H * D // 32, 32),
                            )
                            y = tl.reshape(
                                tl.extra.cann.extension.extract_slice(ybig, [u * H * D], [H * D], [1]),
                                (H * D // 32, 32),
                            )
                            z = tl.extra.cann.extension.extract_slice(zbig, [u * H], [H], [1])
                            tl.store(KZ + dst, x)
                            tl.store(VZ + dst, y)
                            tl.store(KD + page * DS + head * DH + ix, z)
    # No sender may recycle its slot until all consumers have drained it.
    _publish(me, pid, seq + chunks)
    for peer in range(4):
        _wait(tl.load(peers + peer), pid, seq + chunks, error)


def _slots(total):
    # Pair the first chunk with the last, then shuffle physical pages.
    chunks = torch.arange(total).view(2 * WORLD, -1)
    logical = torch.cat([chunks[[r, 2 * WORLD - r - 1]].flatten() for r in range(WORLD)])
    pages = torch.randperm(total // BLOCK, generator=torch.Generator().manual_seed(1977)) + 1
    return pages[logical // BLOCK] * BLOCK + logical % BLOCK


def _cache(total, device):
    # A page contains K, FP32 K scales and V. Leave a guard page at each end.
    pages = total // BLOCK + 2
    rows = BLOCK * HEADS
    raw = torch.full((pages, rows * (2 * DIM + 4)), 13, device=device, dtype=torch.int8)
    k, scales, v = raw.split([rows * DIM, rows * 4, rows * DIM], dim=1)
    shape = (pages, HEADS, DIM // 32, BLOCK, 32)
    return raw, (k.view(shape), scales.view(torch.float32).view(pages, HEADS, BLOCK, 1), v.view(shape))


def _reference(k, v, vs, slots):
    # Independent native quantization, HCCL transport and host-side layout.
    keys, scales = torch_npu.npu_dynamic_quant(k, dst_type=torch.int8)
    values = torch_npu.npu_quantize(v, vs, None, torch.int8, axis=1, div_mode=True)
    send = torch.cat([keys.flatten(), values.flatten(), scales.contiguous().view(torch.int8).flatten()])
    parts = [torch.empty_like(send) for _ in range(WORLD)]
    dist.all_gather(parts, send)
    recv = torch.stack([part.cpu() for part in parts])
    ki, vi, sc = recv.split([keys.numel(), values.numel(), 4 * scales.numel()], dim=1)
    raw, (kz, kd, vz) = _cache(slots.numel(), "cpu")
    page, pos = slots // BLOCK, slots % BLOCK
    for dst, src in ((kz, ki), (vz, vi)):
        dst.permute(0, 3, 1, 2, 4)[page, pos] = src.reshape(-1, HEADS, DIM // 32, 32)
    kd.permute(0, 2, 1, 3)[page, pos] = sc.contiguous().view(torch.float32).reshape(-1, HEADS, 1)
    return raw


def _trial(total):
    rank = dist.get_rank()
    n = total // WORLD
    gen = torch.Generator().manual_seed(1901 + rank)
    k, v = [torch.randn((n, HEADS, DIM), generator=gen, dtype=torch.bfloat16).npu() for _ in range(2)]
    q = torch.randn((n, 32, DIM), generator=gen, dtype=torch.bfloat16).npu()
    vs = torch.linspace(0.022, 0.036, HEADS).npu()
    indices = _slots(total)
    slots = indices.int().npu()
    raw, (kz, kd, vz) = _cache(total, "npu")
    expected = _reference(k, v, vs, indices)
    q_ref, scale_ref = torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
    error = torch.zeros(40, dtype=torch.int32, device="npu")
    arena = TorchArena(dist.group.WORLD, 4096 + n * HEADS * (2 * DIM + 4), total)
    seq = 4096

    def run(addresses):
        nonlocal seq
        # Reserve disjoint epochs for the finite sequence of launches.
        seq += 1024
        _pipe[(min(n // 8, 40),)](
            k,
            v,
            vs,
            slots,
            addresses,
            kz,
            vz,
            kd,
            error,
            n,
            seq,
            rank,
            kz.stride(0),
            kz.stride(2),
            kz.stride(3),
            kd.stride(0),
            kd.stride(1),
            k.stride(0),
            v.stride(0),
            HEADS,
            DIM,
            BLOCK,
            8,
        )
        quant, scale = torch_npu.npu_dynamic_quant(q, dst_type=torch.int8)
        return quant, scale.T.contiguous()

    def check(result):
        quant, scale = result
        failed = (
            error.cpu().any().item()
            or not torch.equal(raw.cpu(), expected)
            or not torch.equal(quant.cpu(), q_ref.cpu())
            or not torch.equal(scale.cpu(), scale_ref.T.contiguous().cpu())
        )
        status = torch.tensor([int(failed)], device="npu", dtype=torch.int32)
        dist.all_reduce(status)
        if status.cpu().item():
            raise RuntimeError(f"IPC timeout or output mismatch at {total} tokens")

    try:
        peers = torch.tensor(arena.peers, dtype=torch.int64, device="npu")
        # Compile with loopback pointers so compilation skew cannot stall a peer.
        run(peers[rank : rank + 1].repeat(WORLD))
        torch.npu.synchronize()
        dist.barrier()
        check(run(peers))
        times = []
        for _ in range(24):
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            dist.barrier()
            torch.npu.synchronize()
            start.record()
            for _ in range(12):
                result = run(peers)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1000 / 12)
        check(result)
        peak = torch.tensor(times, dtype=torch.float32, device="npu")
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(
                f"{total} tokens, median max-rank latency {statistics.median(peak.cpu().tolist()):.2f} us", flush=True
            )
    finally:
        arena.close()


def main():
    if int(os.environ["WORLD_SIZE"]) != WORLD or int(os.environ["LOCAL_WORLD_SIZE"]) != WORLD:
        raise ValueError("Run on one host with four local ranks")
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl", timeout=timedelta(seconds=120))
    try:
        for total in (1024, 2048, 4096, 8192, 16384, 32768):
            _trial(total)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
