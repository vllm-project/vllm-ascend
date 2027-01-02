# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Compare full-row Qwen4Exp HC candidates with the existing ND runtime.

Run bash benchmarks/run_hc_mid.sh dispatch to compare Combine + CANN with
the current ND dispatcher, including warmup and capture checks. P forces the
prefill implementation, B owns the whole rank, N tiles the rank, and K splits
the reduction. Every arm includes Combine, normalization, Down and gated Up.
"""

import argparse
import csv
import gc
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from vllm import envs
from vllm.triton_utils import tl, triton

from tests.e2e.pull_request.ops.singlecard_ops.triton.dcp_test_utils import assert_dcp_close
from vllm_ascend.device.device_config import check_ascend_device_type
from vllm_ascend.ops.triton.qwen4_exp import hc
from vllm_ascend.ops.triton.qwen4_exp import hc_decode as dec
from vllm_ascend.ops.triton.qwen4_exp import hc_prefill as pre
from vllm_ascend.ops.triton.triton_utils import get_aicore_num, get_vectorcore_num, init_device_properties_triton
from vllm_ascend.utils import is_internal_npu_format


@triton.jit(do_not_specialize=["rows"])
def mid_down(
    Z,
    W,
    A,
    G,
    Tmp,
    rows,
    K: tl.constexpr,
    R: tl.constexpr,
    INJ: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    S: tl.constexpr,
    PITCH: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    pid = tl.program_id(1)
    # Only the first rank tile produces the four live injection columns.
    # For whole-rank Down this condition folds away at compile time.
    owns_gate = True if BN >= R else pid == 0
    s = tl.program_id(2)
    n = pid * BN + tl.arange(0, BN)
    j = tl.arange(0, 16)
    d = tl.zeros((BM, BN), tl.float32)
    g = tl.zeros((BM, 16), tl.float32)
    for off in range(0, K // S, BK):
        k = s * (K // S) + off + tl.arange(0, BK)
        x = tl.load(Z + m[:, None] * K + k[None, :], mask=m[:, None] < rows, other=0.0)
        w = tl.load(W + n[:, None] * K + k[None, :], mask=n[:, None] < R, other=0.0)
        d = tl.dot(x, tl.trans(w), d)
        if INJ:
            if owns_gate:
                wg = tl.load(W + (R + j[:, None] % 4) * K + k[None, :])
                g = tl.dot(x, tl.trans(wg), g)
    valid = (m[:, None] < rows) & (n[None, :] < R)
    live = (m[:, None] < rows) & (j[None, :] < 4)
    if S == 1:
        v = d.to(tl.bfloat16).to(tl.float32) * 0.25
        tl.store(A + m[:, None] * R + n[None, :], v * tl.sigmoid(v), mask=valid)
        if INJ:
            if owns_gate:
                a = g.to(tl.bfloat16).to(tl.float32) * 0.25
                tl.store(G + m[:, None] * 4 + j[None, :], 2.0 * tl.sigmoid(a), mask=live)
    else:
        base = (s * rows + m[:, None]) * PITCH
        tl.store(Tmp + base + n[None, :], d, mask=valid)
        if INJ:
            if owns_gate:
                tl.store(Tmp + base + R + j[None, :], g, mask=live)


@triton.jit(do_not_specialize=["rows"])
def mid_up(
    A, U, Z, Y, rows, H: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, BLOCK_UP_N: tl.constexpr, BR: tl.constexpr
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BLOCK_UP_N + tl.arange(0, BLOCK_UP_N)
    active = m[:, None] < rows
    y = tl.zeros((BM, BLOCK_UP_N), tl.float32)
    for stream in tl.static_range(4):
        col = stream * H + n
        acc = tl.zeros((BM, BLOCK_UP_N), tl.float32)
        for start in range(0, R, BR):
            k = start + tl.arange(0, BR)
            a = tl.load(A + m[:, None] * R + k[None, :], mask=active, other=0.0)
            u = tl.load(U + col[:, None] * R + k[None, :])
            acc = tl.dot(a, tl.trans(u), acc)
        z = tl.load(Z + m[:, None] * (4 * H) + col[None, :], mask=active, other=0.0)
        y += z.to(tl.float32) * tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32))
    tl.store(Y + m[:, None] * H + n[None, :], y * 0.25, mask=active)


EPS = 1e-6
WARMUP_STEPS = 3
BM, BK, BLOCK_UP_N = 64, 128, 128
sync = torch.npu.synchronize


def build(name, args):
    x, block, inj, gamma, down, up = args
    m, k = x.shape
    h, r = block.shape[1], up.shape[1]
    gate = down.shape[0] > r
    if name == "A":
        return lambda: hc._hc_combine_mix(*args, EPS)
    if name == "CANN":
        # Explicit fallback avoids comparing Prefill against itself after dispatch changes.
        def fallback():
            combined = hc._hc_combine_final(x, block, inj, 4)
            y, g = hc._cann_textgr_mix(combined, gamma, down.detach(), up.detach(), 4, r, EPS, gate)
            return combined, y, g if g is not None else x.new_empty((m, 0))

        return fallback
    # P bypasses only the row threshold. CLI and data generation ensure dense
    # full rows, valid gate packing and a supported device.
    if name == "P":
        if not hc._can_prepare_hc_mix(*args) or not pre._fits_int32_rows(triton.cdiv(m, 64) * 64, k):
            raise ValueError("P needs prefill-compatible dimensions and gate padding")
        return lambda: pre._launch_mix(*args, EPS)
    bn, s = {"B": (256, 1), "N128": (128, 1), "N64": (64, 1), "K2": (256, 2), "K4": (256, 4)}[name]
    if r != 256 and name in ("B", "K2", "K4"):
        raise ValueError("Use N128,N64 for R=320")
    cols, pitch = r + 4 * int(gate), r + 16 * int(gate)
    br = min(256, r & -r)
    if k % (BK * s) or r % br or h % BLOCK_UP_N:
        raise ValueError("Unsupported tile geometry")
    mt = triton.cdiv(m, BM)

    def run():
        combined, z = hc._hc_combine_final_norm(x, block, inj, gamma, EPS, 4)
        a = x.new_empty((m, r))
        y = block.new_empty((m, h))
        g = inj.new_empty((m, cols - r))
        tmp = x.new_empty((s, m, pitch), dtype=torch.float32) if s > 1 else None
        mid_down[(mt, triton.cdiv(r, bn), s)](
            z, down, a, g if gate else None, tmp, m, k, r, gate, BM, bn, BK, s, pitch, enable_fp_fusion=False
        )
        if s > 1:
            dec._reduce_activate_kernel[(m,)](
                tmp,
                a,
                g if gate else None,
                m,
                r,
                cols,
                pitch,
                4,
                s,
                triton.next_power_of_2(cols),
                enable_fp_fusion=False,
            )
        mid_up[(mt, h // BLOCK_UP_N)](a, up, z, y, m, h, r, BM, BLOCK_UP_N, br, enable_fp_fusion=False)
        return combined, y, g

    return run


def reference(x, b, inj, gamma, d, u):
    m, h = b.shape
    r = u.shape[1]
    res = (x.float().view(m, 4, h) + b.float()[:, None] * inj.float()[:, :, None]).bfloat16()
    z = res.float()
    z = (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + EPS)).flatten(1)
    z = (z * (1 + gamma)).bfloat16()
    a = F.silu(F.linear(z, d[:r]).float() / 4).bfloat16()
    y = (z.float() * F.linear(a, u).float().sigmoid()).view(m, 4, h).mean(1).bfloat16()
    g = (2 * (F.linear(z, d[r : r + 4]).float() / 4).sigmoid()).bfloat16() if d.size(0) > r else inj[:, :0]
    return res.flatten(1), y, g


def check(got, ref):
    for i, (v, w) in enumerate(zip(got, ref, strict=True)):
        assert v.shape == w.shape and v.dtype == w.dtype, (i, v.shape, w.shape, v.dtype, w.dtype)
        if i == 0:
            assert torch.equal(v.view(torch.int16), w.view(torch.int16)), "residual differs"
        elif v.numel():
            assert_dcp_close(v, w)


def record(fn, mode):
    for _ in range(WARMUP_STEPS):
        fn()
    sync()
    if mode == "eager":
        return fn
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        out = fn()
    sync()

    def replay():
        graph.replay()
        return out

    return replay


def record_dispatch(fn, mode):
    # Instrument only warmup and capture. A route change would invalidate the comparison.
    with (
        patch.object(pre, "_launch_mix", wraps=pre._launch_mix) as prefill,
        patch.object(dec, "_run_decode", wraps=dec._run_decode) as decode,
        patch.object(hc, "_cann_textgr_mix", wraps=hc._cann_textgr_mix) as cann,
    ):
        measured = record(fn, mode)
        counts = {"prefill": prefill.call_count, "decode": decode.call_count, "combine+cann": cann.call_count}
        assert sorted(counts.values()) == [0, 0, WARMUP_STEPS + int(mode == "graph")], counts
        return measured, next(key for key, count in counts.items() if count)


def timed(fns, iters):
    sync()
    start = time.perf_counter_ns()
    for _ in range(iters):
        for fn in fns:
            fn()
    sync()
    return (time.perf_counter_ns() - start) / (1000 * iters * len(fns))


def compare(opt, m, name, mode, writer, fp, cubes, vectors):
    torch.manual_seed(opt.seed + m)
    h, r = opt.hidden, {2048: 256, 2560: 320}[opt.hidden]
    k = 4 * h

    def rand(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    def sample():
        return rand(m, k), rand(m, h), torch.rand(m, 4, device="npu", dtype=torch.bfloat16) * 2

    static = sample()
    other = sample()
    first = tuple(v.clone() for v in static)
    entries, aa, bb = [], [], []
    routes = set()
    for _ in range(opt.banks):
        d = rand(r + (0 if opt.final else (4 if opt.raw else 16)), k) * 0.01
        if not opt.final and not opt.raw:
            d[r + 4 :].fill_(float("nan"))
        args = (*static, torch.randn(k, device="npu") * 0.1, d, rand(k, r) * 0.04)
        if not all(t.is_contiguous() and t.storage_offset() == 0 and not is_internal_npu_format(t) for t in args):
            raise RuntimeError("Expected dense ND tensors")
        current = build("A", args)
        if name == "AUTO":
            aa.append(record(build("CANN", args), mode))
            measured, route = record_dispatch(current, mode)
            bb.append(measured)
            base, candidate, b = "combine+cann", "auto/" + route, current
        else:
            measured, base = record_dispatch(current, mode)
            aa.append(measured)
            candidate, b = name, build(name, args)
            bb.append(record(b, mode))
        routes.add((base, candidate))
        entries.append((args, b))
    assert len(routes) == 1, routes
    base, candidate = routes.pop()
    # Replay the same addresses with changed inputs before taking any timings.
    for data in (first, other, first):
        for dst, src in zip(static, data, strict=True):
            dst.copy_(src)
        for (args, direct), a, b in zip(entries, aa, bb, strict=True):
            gold, va, vb = reference(*args), a(), b()
            sync()
            check(va, gold)
            check(vb, gold)
            if mode == "graph":
                for v, w in zip(vb, direct(), strict=True):
                    assert v.shape == w.shape and v.dtype == w.dtype
                    if v.numel():
                        assert torch.equal(v.view(torch.int16), w.view(torch.int16)), "candidate eager/replay differ"
            del gold, va, vb
    for group in (aa, bb):
        timed(group, 3)
    case = [m, h, r, opt.final, opt.raw, mode, opt.banks, cubes, vectors, base, candidate]
    ratios = []
    for i in range(opt.rounds):
        order = "AB" if i % 2 == 0 else "BA"
        us = {key: timed(aa if key == "A" else bb, opt.iters) for key in order}
        gain = 100 * (1 - us["B"] / us["A"])
        ratios.append(gain)
        writer.writerow([*case, i, order, us["A"], us["B"], gain])
        fp.flush()
    print(
        f"PASS M={m} {mode} {base} vs {candidate} median_gain={statistics.median(ratios):.2f}% "
        f"wins={sum(x > 0 for x in ratios)}/{len(ratios)}",
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default="33,65,512,1024,2048,3071")
    parser.add_argument("--hidden", type=int, choices=(2048, 2560), default=2048)
    parser.add_argument("--arms", default="B,N128")
    parser.add_argument("--mode", choices=("eager", "graph", "both"), default="both")
    parser.add_argument("--out", required=True)
    parser.add_argument("--banks", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=25)
    parser.add_argument("--seed", type=int, default=21794)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--raw", action="store_true")
    opt = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O so accuracy checks are active")
    rows = [int(m) for m in opt.rows.split(",")]
    names = opt.arms.split(",")
    minimum = 1 if names == ["AUTO"] else 33
    if not all(minimum <= m <= 4096 for m in rows) or min(opt.rounds, opt.iters, opt.banks) <= 0:
        parser.error(f"Use {minimum}..4096 rows and positive repetition counts")
    if opt.raw and opt.final:
        parser.error("No gate in final mixer")
    if names != ["AUTO"] and not set(names) <= {"P", "B", "N128", "N64", "K2", "K4"}:
        parser.error("Unknown candidate. A is included automatically")
    if (opt.hidden == 2560 or opt.raw) and "P" in names:
        parser.error("P requires H=2048 and padded or final Down")
    if opt.hidden == 2560 and not set(names) <= {"N128", "N64", "AUTO"}:
        parser.error("R=320 requires AUTO or N128/N64")
    if Path(hc.__file__).resolve() != (Path.cwd() / "vllm_ascend/ops/triton/qwen4_exp/hc.py").resolve():
        raise RuntimeError("Wrong checkout or PYTHONPATH")
    import cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual  # noqa: F401

    torch.npu.set_device(0)
    check_ascend_device_type()
    init_device_properties_triton()
    if not hc._hc_prefill_supported() or envs.VLLM_BATCH_INVARIANT:
        raise RuntimeError("Expected A3/A5 with Triton and batch-invariant mode off")
    cubes, vectors = get_aicore_num(), get_vectorcore_num()
    print("HC", hc.__file__, "device", torch.npu.get_device_name(0), "prefill", pre.TUNING)
    print("cube", cubes, "vector", vectors, "torch", torch.__version__, "triton", triton.__version__, opt)
    with open(opt.out, "x", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        header = "M H R final raw mode banks cube vector stock candidate pair order stock_us candidate_us gain_pct"
        writer.writerow(header.split())
        for m in rows:
            for name in names:
                for mode in ["eager", "graph"] if opt.mode == "both" else [opt.mode]:
                    print("RUN", m, name, mode, flush=True)
                    compare(opt, m, name, mode, writer, fp, cubes, vectors)
                    sync()
                    gc.collect()
                    torch.npu.empty_cache()


if __name__ == "__main__":
    main()
