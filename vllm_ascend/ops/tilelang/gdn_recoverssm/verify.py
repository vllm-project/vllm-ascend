# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: disable-error-code="valid-type"
"""Fused BF16 and general SIMT GDN verification."""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language.kernel import get_thread_binding


@lru_cache(maxsize=512)
def _layout_from_metadata(shape, strides, dtype):
    if any(s < 0 for s in strides):
        raise ValueError("negative strides are unsupported")
    span = 0 if 0 in shape else 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    return span, strides, str(dtype).removeprefix("torch.")


def layout(t):
    # Cache immutable metadata only. Base address and storage offset remain per-call.
    return _layout_from_metadata(t.shape, t.stride(), t.dtype)


def prepare(
    A_log,
    a,
    b,
    dt_bias,
    q,
    k,
    v,
    checkpoint_state,
    replay_cache,
    query_start_loc,
    state_indices,
    spec_query_len,
    scale=None,
    softplus_beta=1.0,
    softplus_threshold=20.0,
    use_qk_l2norm_in_kernel=True,
    out=None,
    tile_v=8,
    block_cap=64,
    shaped_qk=False,
):
    if q.ndim != 4 or q.shape[0] != 1 or q.shape[-1] != 128 or k.shape != q.shape:
        raise ValueError("Q/K must have shape [1,T,HK,128]")
    if v.ndim != 4 or v.shape[:2] != q.shape[:2] or v.shape[-1] != 128:
        raise ValueError("V must have shape [1,T,HV,128]")
    _, tokens, hk, _ = q.shape
    hv = v.shape[2]
    pages = checkpoint_state.shape[0]
    if not (hk and hv and hv % hk == 0 and hv // hk <= 16 and 1 <= spec_query_len <= 32):
        raise ValueError("invalid GQA ratio or speculative window")
    if checkpoint_state.shape != (pages, hv, 128, 128) or replay_cache.shape != (
        pages,
        hv,
        spec_query_len,
        257,
    ):
        raise ValueError("invalid checkpoint or replay shape")
    if query_start_loc.shape != (state_indices.numel() + 1,) or state_indices.ndim != 1:
        raise ValueError("expected one page ID per request and B+1 offsets")
    if tokens > state_indices.numel() * spec_query_len or tile_v not in (4, 8, 16) or block_cap < 0:
        raise ValueError("invalid window capacity or tile_v")
    if a.shape not in ((tokens, hv), (1, tokens, hv)) or b.shape not in ((tokens, hv), (1, tokens, hv)):
        raise ValueError("invalid gate shape")
    if A_log.shape != (hv,) or dt_bias.shape != (hv,):
        raise ValueError("invalid gate parameter shape")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, a, b)):
        raise TypeError("BF16 Q/K/V and gate activations required")
    if (
        checkpoint_state.dtype not in (torch.bfloat16, torch.float32)
        or replay_cache.dtype != torch.float32
        or any(t.dtype not in (torch.bfloat16, torch.float32) for t in (A_log, dt_bias))
    ):
        raise TypeError("invalid checkpoint, replay or gate parameter dtype")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (query_start_loc, state_indices)):
        raise TypeError("metadata must use INT32 or INT64")
    scale = 128**-0.5 if scale is None else float(scale)
    if softplus_beta <= 0 or not all(map(math.isfinite, (softplus_beta, softplus_threshold, scale))):
        raise ValueError("invalid softplus or scale")
    if out is None:
        # Captured allocations can include inactive token rows. The kernel
        # writes active spans only, so define padding in newly allocated output.
        out = torch.zeros_like(v, memory_format=torch.contiguous_format)
    if out.shape != v.shape or out.dtype != v.dtype:
        raise ValueError("invalid output buffer")
    args = (
        A_log,
        a.view(tokens, hv),
        b.view(tokens, hv),
        dt_bias,
        q[0],
        k[0],
        v[0],
        checkpoint_state,
        replay_cache,
        query_start_loc,
        state_indices,
        out[0],
    )
    if any(t.device != q.device for t in args):
        raise ValueError("all inputs must share a device")
    desc = tuple(layout(t) for t in args)
    config = (
        desc,
        state_indices.numel(),
        hk,
        hv,
        pages,
        spec_query_len,
        tile_v,
        block_cap,
        bool(use_qk_l2norm_in_kernel),
        scale,
        float(softplus_beta),
        float(softplus_threshold),
    )
    flat = tuple(
        t if ((shaped_qk and i in (4, 5)) or (t.ndim == 1 and s[1] == (1,))) else t.as_strided((s[0],), (1,))
        for i, (t, s) in enumerate(zip(args, desc))
    )
    return out, config, flat


def make_kernel(
    layouts,
    rows,
    hk,
    hv,
    pages,
    window,
    tile_v,
    block_cap,
    normalize,
    scale,
    sp_beta,
    threshold,
):
    # The launcher passes flat, offset-preserving views. Pitches are in elements.
    sizes, strides, dtypes = zip(*layouts)
    al, ga, gb, bias, qs, ks, vs, ss, rs, starts, indices, os = strides
    lanes = 32
    value_tiles = 128 // tile_v

    tasks = rows * hv * value_tiles
    blocks = min(block_cap, tasks) if block_cap else tasks

    @T.macro
    def warp_sum(x):
        # Five butterfly stages broadcast the sum to every lane of one value row.
        for j in T.unroll(5):
            x[0] = x[0] + T.call_extern("float32", "__shfl_xor", x[0], 1 << j, 32)

    @T.prim_func
    def verify(
        A: T.Tensor((sizes[0],), dtypes[0]),
        G: T.Tensor((sizes[1],), dtypes[1]),
        B: T.Tensor((sizes[2],), dtypes[2]),
        Bias: T.Tensor((sizes[3],), dtypes[3]),
        Q: T.Tensor((sizes[4],), dtypes[4]),
        K: T.Tensor((sizes[5],), dtypes[5]),
        V: T.Tensor((sizes[6],), dtypes[6]),
        S: T.Tensor((sizes[7],), dtypes[7]),
        R: T.Tensor((sizes[8],), dtypes[8]),
        Off: T.Tensor((sizes[9],), dtypes[9]),
        Id: T.Tensor((sizes[10],), dtypes[10]),
        Out: T.Tensor((sizes[11],), dtypes[11]),
    ):
        with T.Kernel(blocks) as core:  # noqa: SIM117 - preserve nested TileLang IR scopes
            with T.SimtVF(threads=lanes * tile_v):
                for wave in T.serial((tasks - 1 - core) // blocks + 1):
                    block = wave * blocks + core
                    tid = get_thread_binding(0)
                    lane = tid % lanes
                    h = block // value_tiles % hv
                    row = block // (value_tiles * hv)
                    vr = block % value_tiles * tile_v + tid // lanes
                    kh = h // (hv // hk)
                    page = T.cast(Id[row * indices[0]], "int64")
                    begin = T.cast(Off[row * starts[0]], "int64")
                    end = T.cast(Off[(row + 1) * starts[0]], "int64")
                    state = T.alloc_local((4,), "float32")
                    key = T.alloc_local((4,), "float32")
                    query = T.alloc_local((4,), "float32")
                    kn = T.alloc_local((1,), "float32")
                    qn = T.alloc_local((1,), "float32")
                    dot = T.alloc_local((1,), "float32")
                    if page > 0 and page < pages and begin < end:
                        for j in T.unroll(4):
                            state[j] = T.cast(
                                S[page * ss[0] + h * ss[1] + vr * ss[2] + (lane + j * 32) * ss[3]], "float32"
                            )
                        for pos in T.serial(end - begin):
                            t = begin + pos
                            kn[0] = 0.0
                            qn[0] = 0.0
                            for j in T.unroll(4):
                                col = lane + j * 32
                                key[j] = T.cast(K[t * ks[0] + kh * ks[1] + col * ks[2]], "float32")
                                query[j] = T.cast(Q[t * qs[0] + kh * qs[1] + col * qs[2]], "float32")
                                if normalize:
                                    kn[0] += key[j] * key[j]
                                    qn[0] += query[j] * query[j]
                            if normalize:
                                warp_sum(kn)
                                warp_sum(qn)
                                kn[0] = T.rsqrt(kn[0] + 1e-6)
                                qn[0] = T.rsqrt(qn[0] + 1e-6)
                            x = T.cast(G[t * ga[0] + h * ga[1]], "float32") + T.cast(Bias[h * bias[0]], "float32")
                            z = x * sp_beta
                            # max(z,0) + log(1+exp(-abs(z))) is overflow safe.
                            sp = T.if_then_else(z > threshold, x, (T.max(z, 0.0) + T.log1p(T.exp(-T.abs(z)))) / sp_beta)
                            decay = T.exp(-T.exp(T.cast(A[h * al[0]], "float32")) * sp)
                            gate = T.cast(B[t * gb[0] + h * gb[1]], "float32")
                            beta = 1.0 / (1.0 + T.exp(-gate))
                            dot[0] = 0.0
                            for j in T.unroll(4):
                                if normalize:
                                    key[j] *= kn[0]
                                    query[j] *= qn[0]
                                state[j] *= decay
                                dot[0] += state[j] * key[j]
                            warp_sum(dot)
                            residual = T.cast(V[t * vs[0] + h * vs[1] + vr * vs[2]], "float32") - dot[0]
                            correction = residual * beta
                            record = page * rs[0] + h * rs[1] + pos * rs[2]
                            if lane == 0:
                                R[record + vr * rs[3]] = correction
                            dot[0] = 0.0
                            for j in T.unroll(4):
                                state[j] += correction * key[j]
                                dot[0] += state[j] * query[j]
                                if vr == 0:
                                    R[record + (128 + lane + j * 32) * rs[3]] = key[j]
                            warp_sum(dot)
                            if vr == 0 and lane == 0:
                                R[record + 256 * rs[3]] = decay
                            if lane == 0:
                                Out[t * os[0] + h * os[1] + vr * os[2]] = T.cast(dot[0] * scale, "bfloat16")
                    else:
                        if lane == 0:
                            for pos in T.serial(end - begin):
                                Out[(begin + pos) * os[0] + h * os[1] + vr * os[2]] = T.cast(0.0, "bfloat16")

    return verify


@lru_cache(maxsize=512)
def compiled(*config):
    return tilelang.compile(make_kernel(*config), target="ascend")


@lru_cache(maxsize=512)
def compile_fused(cfg, tokens, blocks):
    desc, rows, hk, hv, pages, L, _, _, norm, scale, sp_beta, threshold = cfg
    al, ga, gb, bias, qs, ks, vs, ss0, rs, off, ids, os = desc
    ss = ss0[1]
    ratio = hv // hk
    height = ratio * 128

    @T.prim_func
    def fused(
        A: T.Tensor((al[0],), al[2]),
        G: T.Tensor((ga[0],), "bfloat16"),
        B: T.Tensor((gb[0],), "bfloat16"),
        Bias: T.Tensor((bias[0],), bias[2]),
        Q: T.StridedTensor((tokens, hk, 128), qs[1], "bfloat16"),
        K: T.StridedTensor((tokens, hk, 128), ks[1], "bfloat16"),
        V: T.Tensor((vs[0],), "bfloat16"),
        S: T.Tensor((((pages - 1) * ss[0] + (hv - 1) * ss[1]) // 128 + 128, 128), "bfloat16"),
        R: T.Tensor((rs[0],), "float32"),
        Off: T.Tensor((off[0],), off[2]),
        PageIds: T.Tensor((ids[0],), ids[2]),
        Out: T.Tensor((os[0],), "bfloat16"),
    ):
        total_tasks = rows * hk
        waves = (total_tasks + blocks - 1) // blocks
        with T.MixedKernel(blocks, sids=2) as (block, sid):
            for wave in T.serial(waves):
                task = wave * blocks + block
                active_task = task < total_tasks
                safe_task = T.min(task, total_tasks - 1)
                row = safe_task // hk
                head = safe_task % hk
                raw_page = T.min(T.max(T.cast(PageIds[row * ids[1][0]], "int32"), 0), pages - 1)
                page = T.if_then_else(active_task, raw_page, 0)
                base = page * (ss[0] // 128) + head * ratio * 128
                lhs = T.alloc_l1((height, 128), "bfloat16")
                rhs = T.alloc_l1((16, 128), "bfloat16")
                small = T.alloc_l0c((16, 16), "float32")
                large = T.alloc_l0c((16, height), "float32")
                yub = T.alloc_shared((8, height), "float32")
                gub = T.alloc_shared((8, 16), "float32")
                decay_ub = T.alloc_shared((ratio * L,), "float32")
                beta_ub = T.alloc_shared((ratio * L,), "float32")
                kn_ub = T.alloc_shared((L,), "float32")
                qn_ub = T.alloc_shared((L,), "float32")
                # Captured buffers and tail blocks beyond total_tasks clamp to
                # read-only page 0 and empty [0, 0) token ranges so cross-core
                # dual_copy remains uniform while tail blocks write no outputs.
                begin = T.if_then_else(active_task, T.cast(Off[row * off[1][0]], "int64"), T.int64(0))
                end = T.if_then_else(active_task, T.cast(Off[(row + 1) * off[1][0]], "int64"), T.int64(0))
                if active_task and begin == row * 4 and row * 4 + 4 <= tokens:
                    for copy in T.unroll(2):
                        T.copy(K[row * 4 : row * 4 + 4, head, 0:128], rhs[copy * 8 : copy * 8 + 4, 0:128])
                        T.copy(Q[row * 4 : row * 4 + 4, head, 0:128], rhs[copy * 8 + 4 : copy * 8 + 8, 0:128])
                elif begin + 4 <= tokens:
                    for copy in T.unroll(2):
                        T.copy(K[begin : begin + 4, head, 0:128], rhs[copy * 8 : copy * 8 + 4, 0:128])
                        T.copy(Q[begin : begin + 4, head, 0:128], rhs[copy * 8 + 4 : copy * 8 + 8, 0:128])
                else:
                    for copy in T.unroll(2):
                        for pos in T.unroll(4):
                            valid_row = T.if_then_else(begin + pos < end, begin + pos, 0)
                            T.copy(K[valid_row, head, 0:128], rhs[copy * 8 + pos, 0:128])
                            T.copy(Q[valid_row, head, 0:128], rhs[copy * 8 + 4 + pos, 0:128])
                T.copy(S[base : base + height, 0:128], lhs)
                T.gemm(rhs, lhs, large, transpose_B=True, clear_accum=True)
                T.dual_copy(large, yub)
                T.gemm(rhs, rhs, small, transpose_B=True, clear_accum=True)
                T.dual_copy(small, gub)

                with T.SimtVF(threads=256):
                    tid = get_thread_binding(0)
                    gate_page = T.if_then_else(active_task, T.cast(PageIds[row * ids[1][0]], "int64"), T.int64(0))
                    # Gate and normalization coefficients are independent of V.
                    # Produce them once in this same VF, then share across all
                    # 64 value rows of a head without another kernel or launch.
                    if tid < ratio * L:
                        gh = head * ratio + tid // L
                        pos = tid % L
                        token = begin + pos
                        gate_decay = T.alloc_var("float32", init=1.0)
                        gate_beta = T.alloc_var("float32", init=0.0)
                        if token < end and gate_page > 0 and gate_page < pages:
                            gx = T.cast(G[token * ga[1][0] + gh * ga[1][1]], "float32") + T.cast(
                                Bias[gh * bias[1][0]], "float32"
                            )
                            gz = gx * sp_beta
                            gsp = T.if_then_else(
                                gz > threshold,
                                gx,
                                (T.max(gz, 0.0) + T.log1p(T.exp(-T.abs(gz)))) / sp_beta,
                            )
                            gate_decay = T.exp(-T.exp(T.cast(A[gh * al[1][0]], "float32")) * gsp)
                            gate_beta = 1.0 / (1.0 + T.exp(-T.cast(B[token * gb[1][0] + gh * gb[1][1]], "float32")))
                        # Exactly one shared-memory write per producer and
                        # buffer; initialize registers rather than writing a
                        # default and overwriting it in a divergent branch.
                        decay_ub[tid] = gate_decay
                        beta_ub[tid] = gate_beta
                    if tid < L:
                        key_norm = T.alloc_var("float32", init=1.0)
                        query_norm = T.alloc_var("float32", init=1.0)
                        if begin + tid < end and gate_page > 0 and gate_page < pages:
                            key_norm = T.rsqrt(gub[tid, tid] + 1e-6) if norm else 1.0
                            query_norm = T.rsqrt(gub[L + tid, L + tid] + 1e-6) if norm else 1.0
                        kn_ub[tid] = key_norm
                        qn_ub[tid] = query_norm
                    # All threads, including padded value lanes, participate.
                    T.evaluate(T.tvm_storage_sync("shared"))
                    if tid < ratio * 64:
                        h = head * ratio + tid // 64
                        v = sid * 64 + tid % 64
                        begin = T.if_then_else(active_task, T.cast(Off[row * off[1][0]], "int64"), T.int64(0))
                        end = T.if_then_else(active_task, T.cast(Off[(row + 1) * off[1][0]], "int64"), T.int64(0))
                        page = T.if_then_else(active_task, T.cast(PageIds[row * ids[1][0]], "int64"), T.int64(0))
                        weights = T.alloc_local((L,), "float32")
                        for z0 in T.unroll(L):
                            weights[z0] = 0.0
                        kn = T.alloc_local((L,), "float32")
                        initial = T.alloc_var("float32", init=1.0)
                        for t in T.unroll(L):
                            if begin + t < end:
                                token = begin + t
                                if page > 0 and page < pages:
                                    d = decay_ub[(h % ratio) * L + t]
                                    beta = beta_ub[(h % ratio) * L + t]
                                    initial = initial * d
                                    kn[t] = kn_ub[t]
                                    qn = qn_ub[t]
                                    prediction = T.alloc_var(
                                        "float32",
                                        init=initial * yub[t, (h % ratio) * 128 + v],
                                    )
                                    output = T.alloc_var(
                                        "float32",
                                        init=initial * yub[L + t, (h % ratio) * 128 + v],
                                    )
                                    for j in T.unroll(t):
                                        weights[j] = weights[j] * d
                                        prediction = prediction + weights[j] * gub[j, t]
                                        output = output + weights[j] * gub[j, L + t]
                                    correction = (
                                        T.cast(V[token * vs[1][0] + h * vs[1][1] + v * vs[1][2]], "float32")
                                        - prediction * kn[t]
                                    ) * beta
                                    weights[t] = correction * kn[t]
                                    output = (output + weights[t] * gub[t, L + t]) * qn * scale
                                    record = page * rs[1][0] + h * rs[1][1] + t * rs[1][2]
                                    R[record + v * rs[1][3]] = correction
                                    R[record + (128 + v) * rs[1][3]] = (
                                        T.cast(
                                            K[token, head, v],
                                            "float32",
                                        )
                                        * kn[t]
                                    )
                                    if v == 0:
                                        R[record + 256 * rs[1][3]] = d
                                    Out[token * os[1][0] + h * os[1][1] + v * os[1][2]] = T.cast(output, "bfloat16")
                                else:
                                    Out[token * os[1][0] + h * os[1][1] + v * os[1][2]] = T.cast(0.0, "bfloat16")

    return tilelang.compile(fused, target="ascend")


def _use_mixed_verify(q, k, checkpoint, spec_query_len):
    return (
        spec_query_len == 4
        and checkpoint.dtype == torch.bfloat16
        and q.ndim == k.ndim == checkpoint.ndim == 4
        and q.shape[2] > 0
        and checkpoint.shape[1] // q.shape[2] <= 4
        and checkpoint.stride()[-2:] == (128, 1)
        and checkpoint.stride(0) % 128 == 0
        and checkpoint.stride(1) == 16384
        and checkpoint.storage_offset() % 16 == 0
        and all(
            t.stride(-1) == 1 and t.storage_offset() % 16 == 0 and t.stride(1) % 16 == 0 and t.stride(2) % 16 == 0
            for t in (q, k)
        )
    )


def verify(A_log, a, b, dt_bias, q, k, v, *, cube_block_cap=32, **kwargs):
    if cube_block_cap < 1:
        raise ValueError("invalid cube_block_cap")
    mixed = _use_mixed_verify(q, k, kwargs["checkpoint_state"], kwargs["spec_query_len"])
    out, config, inputs = prepare(A_log, a, b, dt_bias, q, k, v, shaped_qk=mixed, **kwargs)
    if out.device.type != "npu":
        raise ValueError("TileLang Verify requires Ascend NPU tensors")
    if not out.numel():
        return out
    if mixed:
        tasks = kwargs["state_indices"].numel() * q.shape[2]
        blocks = min(cube_block_cap, tasks)
        compile_fused(config, q.shape[1], blocks)(*inputs[:7], inputs[7].view(-1, 128), *inputs[8:])
    else:
        compiled(*config)(*inputs)
    return out
