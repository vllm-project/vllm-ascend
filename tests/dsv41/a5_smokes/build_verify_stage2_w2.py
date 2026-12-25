# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline Wave S2/S3 gate. Launch with the custom CANN vendor paths and one visible A5."""

import argparse
import json
import os
import traceback
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu
import vllm_ascend.vllm_ascend_C  # noqa: F401
from build_verify_stage2_cbd import parameter_graph_check, time_us

from vllm_ascend.ops.cannbot_dsl import hc_post_norm, kv_norm_rope, outputs, pack_hc_controls
from vllm_ascend.ops.cannbot_dsl.accuracy import check, poison
from vllm_ascend.ops.cannbot_dsl.loader import HC_OP, KV_OP, artifact_path, build, lookup
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import quantize_mxfp4_indexer
from vllm_ascend.ops.triton.spec_decode.tree import topk_lse_v2 as split
from vllm_ascend.ops.triton.spec_decode.tree.a5_joint_topk import _private_workspace, merge_a5_tree_indexer_topk

H = 5120
TOPK = "VLLM_ASCEND_TREE_FUSED_TOPK_LSE"
PRIVATE = "VLLM_ASCEND_TREE_HEAD_TILED_PRIVATE"


def bench(name, stock, fused, opts, flag=None):
    if flag:
        os.environ[flag] = "0"
    baseline = time_us(stock, opts.iters, opts.replays)
    if flag:
        os.environ[flag] = "1"
    optimized = time_us(fused, opts.iters, opts.replays)
    print(
        f"NPUGraph {name} stock={baseline:.3f}us fused={optimized:.3f}us speedup={baseline / optimized:.3f}x",
        flush=True,
    )


def exact(actual, expected, label):
    if len(actual) != len(expected):
        raise AssertionError(label)
    for idx, (a, b) in enumerate(zip(actual, expected)):
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise AssertionError(f"{label} output={idx} mismatch count={int((a != b).sum())}")


def verify_replay(call, expected, label):
    """Exercise the same stream-keyed capture scratch that is used in decoding."""
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        call()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = call()
    for _ in range(2):
        poison(actual)
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            graph.replay()
        torch.npu.current_stream().wait_stream(stream)
        exact(actual, expected, label)


def hc_inputs(n, seed, masked, eps):
    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=gen)

    x = rand(n, H)
    mask = torch.ones(n, dtype=torch.uint8)
    if masked:
        mask[::3] = 0
        x[::3] = float("nan")
    args = (
        x.bfloat16(),
        rand(n, 4, H).bfloat16(),
        rand(n, 4).sigmoid(),
        rand(n, 4).sigmoid() * 2,
        rand(n, 4, 4).softmax(-1),
        mask,
        rand(H).bfloat16(),
    )
    return (*(t.npu() for t in args), eps)


def verify_hc(opts, fn):
    gen = torch.Generator().manual_seed(163)
    projection = (torch.randn((24, 4 * H), generator=gen) * 0.01).npu()
    hc_scale = torch.rand(3, generator=gen).npu()
    hc_base = torch.randn(24, generator=gen).npu()

    def mixes(r, pre):
        return torch.ops._C_ascend.npu_hc_pre_v3(
            r,
            projection,
            hc_scale,
            hc_base,
            pre,
            hc_mult=4,
            hc_sinkhorn_iters=opts.sinkhorn,
            norm_eps=opts.eps,
            hc_eps=opts.hc_eps,
        )

    def stock(args, masked, s1=None):
        x, r, pre, post, comb, mask, weight, eps = args
        if masked:
            x = x.masked_fill(mask[:, None] == 0, 0)
        updated = torch.ops._C_ascend.npu_hc_post(x[None], r[None], post[None], comb[None])[0]
        collapsed = mixes(updated, pre)[0]
        if s1 is not None:
            out = outputs("rmsnorm_mxquant", collapsed, H)
            s1(collapsed, weight, eps, *out)
            return updated, *out
        y = torch_npu.npu_rms_norm(collapsed, weight, eps)[0]
        q, scale = torch_npu.npu_dynamic_mx_quant(y, dst_type=torch.float8_e4m3fn, scale_alg=0)
        return updated, y, q, scale

    def launch(args, out, masked=True):
        x, r, pre, post, comb, mask, weight, eps = args
        controls = pack_hc_controls(pre, post, mask if masked else None)
        fn(x, r, *controls, comb, weight, eps, *out)

    def validate(args, out, masked, tag):
        ref = stock(args, masked)
        check("hc_post", out[:1], ref[:1], tag)
        check("rmsnorm_mxquant", out[1:], ref[1:], tag)

    # arch35 accumulates 0,3,1,2,x. In FP32, 1.5 * f32(2/3) - 1
    # gives 2**-25 with FMA and zero with separately rounded Mul and Add.
    # Both survive BF16 conversion. Require the device's exact HC behavior.
    probe = hc_inputs(1, 13, False, opts.eps)
    x, residual, _, post, comb, _, _, _ = probe
    x.zero_()
    post.zero_()
    residual.zero_()
    residual[:, 0].fill_(1.0)
    residual[:, 3].fill_(1.5)
    comb.zero_()
    comb[:, 0].fill_(-1.0)
    comb[:, 3].fill_(2.0 / 3.0)
    out = outputs(HC_OP, x, H)
    poison(out)
    launch(probe, out)
    ref = torch.ops._C_ascend.npu_hc_post(x[None], residual[None], post[None], comb[None])[0]
    check("hc_post", out[:1], (ref,), "MulAddDst cancellation")

    for n in (16, 7, 43, 1, 32, 64):
        for masked in (False, True):
            args = hc_inputs(n, 200 + n, masked, opts.eps)
            out = outputs(HC_OP, args[0], H)
            poison(out)
            launch(args, out, masked)
            validate(args, out, masked, f"T={n} masked={masked}")

    args = hc_inputs(16, 0, False, opts.eps)
    out = outputs(HC_OP, args[0], H)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        launch(args, out)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        launch(args, out)
    for seed, masked in ((37, False), (83, True)):
        for dst, src in zip(args[:-1], hc_inputs(16, seed, masked, opts.eps)[:-1]):
            dst.copy_(src)
        previous = None
        for replay in range(2):
            poison(out)
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                graph.replay()
            torch.npu.current_stream().wait_stream(stream)
            validate(args, out, masked, f"graph seed={seed} replay={replay}")
            bits = tuple(v.view(torch.uint8) for v in out)
            if previous is not None:
                exact(bits, previous, "HC replay")
            previous = tuple(b.clone() for b in bits)

    def fused(data, masked):
        result = outputs(HC_OP, data[0], H)
        launch(data, result, masked)
        # Include the mandatory Cube + Sinkhorn launch on both sides.
        mixes(result[0], data[2])

    s1 = lookup("rmsnorm_mxquant", H)
    if s1 is None:
        raise RuntimeError("Build the S1 RMSNorm H=5120 DSO before benchmarking HC")
    for n in (16, 64):
        for masked in (False, True):
            data = hc_inputs(n, 5, masked, opts.eps)
            label = f"HC incl. HcPre + controls T={n} masked={masked}"
            candidate = partial(fused, data, masked)
            bench(label + " vs stock_full", partial(stock, data, masked), candidate, opts)
            bench(label + " vs HC + S1 RMSNorm", partial(stock, data, masked, s1), candidate, opts)


def build_and_check_hc(opts):
    fn = build(HC_OP, H, partial(verify_hc, opts))
    x, residual, pre, post, comb, mask, weight, eps = hc_inputs(16, 83, True, opts.eps)
    mixes = SimpleNamespace(pre=pre, post=post, comb=comb)
    active = mask.bool()
    expected = outputs(HC_OP, x, H)
    fn(x, residual, *pack_hc_controls(pre, post, mask), comb, weight, eps, *expected)

    def run(parameter):
        norm = SimpleNamespace(weight=parameter, variance_epsilon=eps)
        return hc_post_norm(x, residual, mixes, norm, active)

    actual = parameter_graph_check(weight, run)
    exact(
        tuple(v.view(torch.uint8) for v in actual), tuple(v.view(torch.uint8) for v in expected), "HC Parameter graph"
    )


def kv_inputs(n, seed):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 512, generator=gen).bfloat16()
    weight = torch.randn(512, generator=gen).bfloat16()
    angle = torch.randn(n, 32, generator=gen).repeat_interleave(2, dim=-1)
    return tuple(a.npu() for a in (x, weight, angle.cos(), angle.sin()))


def stock_kv(inputs, eps):
    x, weight, cos, sin = inputs
    y = torch_npu.npu_rms_norm(x, weight, eps)[0]
    torch.ops._C_ascend.inplace_partial_rotary_mul(
        y[:, None, None, :],
        cos[:, None, None, :],
        sin[:, None, None, :],
        rotary_mode="interleave",
        partial_slice=[448, 512],
    )
    return (y,)


def verify_kv(opts, fn):
    for n in (16, 7, 43, 1, 32, 64):
        args = kv_inputs(n, 100 + n)
        out = (torch.empty_like(args[0]),)
        poison(out)
        fn(*args, opts.eps, *out)
        check(KV_OP, out, stock_kv(args, opts.eps), f"T={n}")

        verify_kv_replay(opts, fn, n)

    for n in (16, 64):
        args = kv_inputs(n, 5)
        bench(
            f"KV norm + partial RoPE T={n}",
            partial(stock_kv, args, opts.eps),
            lambda args=args: fn(*args, opts.eps, torch.empty_like(args[0])),
            opts,
        )


def verify_kv_replay(opts, fn, n):
    args = kv_inputs(n, 0)
    out = (torch.empty_like(args[0]),)
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        fn(*args, opts.eps, *out)
    for seed in (37, 83):
        for dst, src in zip(args, kv_inputs(n, seed)):
            dst.copy_(src)
        expected = stock_kv(args, opts.eps)
        previous = None
        for replay in range(2):
            poison(out)
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                graph.replay()
            torch.npu.current_stream().wait_stream(stream)
            check(KV_OP, out, expected, f"graph T={n} seed={seed} replay={replay}")
            bits = out[0].view(torch.uint8)
            if previous is not None:
                exact((bits,), (previous,), "KV deterministic replay")
            previous = bits.clone()


def build_and_check_kv(opts):
    print(artifact_path(KV_OP, 512), flush=True)
    build(KV_OP, 512, partial(verify_kv, opts))
    args = kv_inputs(16, 37)
    x, weight, cos, sin = args

    def run(parameter):
        norm = SimpleNamespace(weight=parameter, variance_epsilon=opts.eps)
        y = kv_norm_rope(x, norm, cos[:, None, None, :], sin[:, None, None, :])
        return None if y is None else (y,)

    actual = parameter_graph_check(weight, run)
    check(KV_OP, actual, stock_kv(args, opts.eps), "KV Parameter graph")


def verify_dummy_topk():
    v = 129280
    for requests in (2, 1):
        for parents in (1, 8):
            x = torch.empty((requests, parents, v), dtype=torch.bfloat16, device="npu")
            call = partial(split._fused_candidates, x, 8, False)
            for mode in ("nan", "negative_inf", "one_nan"):
                if mode == "one_nan":
                    x.zero_()
                    x[..., 0] = float("nan")
                else:
                    x.fill_(float("nan") if mode == "nan" else -torch.inf)
                label = f"DSpark dummy requests={requests} parents={parents} {mode}"
                scores, ids, _, lse = call()
                expected = torch.arange(8, device=x.device, dtype=torch.int64) + int(mode == "one_nan")
                exact((ids,), (expected.expand_as(ids),), label)
                if not (torch.isfinite(scores).all() and torch.isfinite(lse).all()):
                    raise AssertionError(label)
                # Force the fused path on the recording stream, with the
                # same keep_origin_chain=False setting as DSpark.
                verify_replay(lambda call=call: call()[:2], (scores, ids), label)
                print("PASS", label, flush=True)


def verify_topk(opts):
    verify_dummy_topk()
    for m in (1, 2, 8, 16, 32, 33, 64, 88, 96):
        x = torch.randn((1, m, 129280), generator=torch.Generator().manual_seed(m)).bfloat16().npu()
        call = partial(split.select_candidates_topk_lse_v2, x, 8, keep_origin_chain=True)
        for tied in (None, False, True):
            # Include winners from multiple splits and from the final masked tile.
            indices = torch.linspace(0, x.shape[-1] - 1, 12).long()
            if tied is not None:
                x[..., indices.npu()] = (torch.ones(12) * 16 if tied else torch.arange(16, 28)).bfloat16().npu()
            os.environ[TOPK] = "0"
            scores, ids, origin = call()
            expected_lse = split.fast_logsumexp_triton(x)
            os.environ[TOPK] = "1"
            result = split._fused_candidates(x, 8, True)
            if m > 32:
                assert result is None, "large batch must stay on stock TopK"
                exact(call(), (scores, ids, origin), f"stock fallback M={m} tied={tied}")
                verify_replay(call, (scores, ids, origin), f"fallback graph M={m} tied={tied}")
                print(f"PASS stock fallback M={m} tied={tied}", flush=True)
                continue
            if result is None:
                raise AssertionError("split kernel was bypassed")
            # torch.topk does not guarantee stable IDs for equal values. Check
            # stock winner values and enforce lower IDs independently on every row.
            host = x.cpu().float()
            stable = host.argsort(dim=-1, descending=True, stable=True)[..., :8].contiguous()
            stock = ids.cpu()
            exact((host.gather(-1, stock),), (host.gather(-1, stable),), "stock topk values")
            if not torch.equal(stock, stable):
                print(f"stock tie order differs M={m} tied={tied} count={int((stock != stable).sum())}", flush=True)
            ids = stable.npu()
            origin = torch.zeros_like(origin)
            exact(result, (scores, ids, origin, expected_lse), f"topk m={m} tied={tied}")
            verify_replay(call, (scores, ids, origin), f"topk graph M={m} tied={tied}")
            if tied:
                exact((result[1],), (indices[:8].npu().expand_as(ids),), "lower-id ties")
            print(f"PASS topk M={m} tied={tied} IDs, scores, LSE and origin", flush=True)
        if m <= 32:
            bench(f"Split-V M={m}", call, call, opts, TOPK)


def verify_private(opts):
    for heads in (32, 64):
        verify_private_heads(opts, heads)


def verify_private_heads(opts, heads):
    n = 16
    torch.manual_seed(83)
    q, qs = quantize_mxfp4_indexer(torch.randn(n, heads, 128, dtype=torch.bfloat16, device="npu"))
    k, ks = quantize_mxfp4_indexer(torch.randn(1, 128, 1, 128, dtype=torch.bfloat16, device="npu"))
    w = torch.randn(n, heads, device="npu") / heads

    def i32(data):
        return torch.tensor(data, dtype=torch.int32, device="npu")

    alloc = SimpleNamespace(req_pages=i32([0]), req_lane_offsets=i32([0]), storage_block_size=128)
    ids = torch.arange(512, dtype=torch.int32, device="npu").expand(n, 1, 512).contiguous()
    values = torch.randn(n, 1, 512, device="npu")
    for max_q in (8, 9, 16):
        plan = dict(
            n=n,
            max_q=max_q,
            req_valid=i32([1] * 15 + [0]).bool(),
            start=i32([1025] * n),
            req_ids=i32([0] * n),
            query_start_loc=i32([0, n]),
            depths=i32([i % max_q for i in range(n)]),
            ancestors=i32([[i - i % max_q + j for j in range(max_q)] for i in range(n)]),
        )
        for ratio in (1, 2):
            call = partial(merge_a5_tree_indexer_topk, plan, ratio, 9, alloc, ids, values, q, qs, w, k, ks)
            results = []
            for flag in ("0", "1"):
                os.environ[PRIVATE] = flag
                tiles, *_ = _private_workspace(q.device, n, max_q, heads, 4 if max_q <= 8 else 2, flag == "1")
                assert tiles == (4 if flag == "1" else 1)
                scores = torch.full((n, max_q), -torch.inf, device="npu")
                selected, lengths = call(debug_scores=scores)
                results.append((selected, lengths, scores))
            exact(*results, f"private heads={heads} max_q={max_q} ratio={ratio}")
            verify_replay(call, results[0][:2], f"private graph max_q={max_q} ratio={ratio}")
            if not torch.isfinite(results[1][2]).any():
                raise AssertionError("no private scores")
            print(f"PASS private heads={heads} max_q={max_q} ratio={ratio} scores, IDs and lengths", flush=True)
            bench(f"private n=16 heads={heads} max_q={max_q} ratio={ratio}", call, call, opts, PRIVATE)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--replays", type=int, default=20)
    opts = parser.parse_args()
    if opts.iters < 1 or opts.replays < 1:
        parser.error("iters and replays must be positive")
    config = json.loads(opts.config.read_text()) if opts.config else {}
    config = config.get("text_config", config)
    opts.eps = float(config.get("rms_norm_eps", 1e-6))
    opts.sinkhorn = int(config.get("hc_sinkhorn_iters", 20))
    opts.hc_eps = float(config.get("hc_eps", 1e-6))
    torch.npu.set_device(0)
    # Exercise the opt-in HC wrapper in this standalone process only.
    os.environ["VLLM_ASCEND_CBD_HC_POST_NORM"] = "1"
    print("Wave S3.1", torch.npu.get_device_name(0), artifact_path(HC_OP, H), flush=True)
    failed = []
    for label, run in (
        ("HC", partial(build_and_check_hc, opts)),
        ("KV norm + partial RoPE", partial(build_and_check_kv, opts)),
        ("Split-V", partial(verify_topk, opts)),
        ("private", partial(verify_private, opts)),
    ):
        try:
            run()
            print("PASS", label, flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(label)
    if failed:
        raise SystemExit(f"FAILED {failed}")


if __name__ == "__main__":
    main()
