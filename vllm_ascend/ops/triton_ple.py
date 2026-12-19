# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend-friendly Qwen PLE short convolution."""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

PLE_BLOCK_C = 512
PLE_NUM_WARPS = 8


@triton.jit
def _store_ple_conv_output(
    acc,
    residual_ptr,
    outer_residual_ptr,
    output_t,
    c_offs,
    c_mask,
    out_ok,
    C: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    # F.conv1d materializes its output dtype before SiLU and residual additions.
    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(out_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
    ple_output = conv_output
    if FUSE_RESIDUAL:
        residual = tl.load(
            residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = (residual + conv_output).to(residual_ptr.dtype.element_ty)
        outer_residual = tl.load(
            outer_residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = outer_residual.to(tl.float32) + ple_output.to(tl.float32)
    tl.store(
        residual_ptr + output_t * C + c_offs,
        ple_output,
        mask=c_mask,
    )


# Dilated short convolution (persistent multi-token loop per AIV core)
@triton.jit(do_not_specialize=["num_tokens", "num_reqs", "bs_iters", "has_token_map", "num_t_tiles"])
def _ple_conv_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    num_tokens,
    num_t_tiles,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    T_TILE: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_c_tiles: tl.constexpr = (C + BLOCK_C - 1) // BLOCK_C
    total_tiles = num_c_tiles * num_t_tiles
    total_real = tl.load(qsl_ptr + num_reqs)

    for tile_id in range(pid, total_tiles, num_progs):
        pid_c = tile_id // num_t_tiles
        t_tile = tile_id - pid_c * num_t_tiles
        t_begin = t_tile * T_TILE
        t_end = tl.minimum(t_begin + T_TILE, num_tokens)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C

        # Load request metadata for the start of this token tile; only re-search
        # if a subsequent token crosses q_end (multi-request packed prefill).
        q_start = tl.full([], 0, tl.int32)
        q_end = tl.full([], 0, tl.int32)
        sid_safe = tl.full([], 0, tl.int64)
        state_ok = tl.full([], False, tl.int1)
        read_state = tl.full([], False, tl.int1)

        # The filter is constant for every request in the tile.
        weights = ()  # type: tuple[tl.tensor, ...]
        for k in tl.static_range(KERNEL_SIZE):
            weights += (tl.load(w_ptr + k * C + c_offs, mask=c_mask, other=0.0).to(tl.float32),)

        for t in range(t_begin, t_end):
            if t >= q_end:
                lo = tl.full([], 1, tl.int32)
                hi = tl.full([], num_reqs + 1, tl.int32)
                for _ in range(bs_iters):
                    mid = (lo + hi) // 2
                    qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
                    pred = qmid <= t
                    lo = tl.where(pred, mid + 1, lo)
                    hi = tl.where(pred, hi, mid)
                cur_r = tl.minimum(lo - 1, num_reqs - 1)
                q_start = tl.load(qsl_ptr + cur_r)
                q_end = tl.load(qsl_ptr + cur_r + 1)
                sid = tl.load(state_idx_ptr + cur_r * state_idx_stride).to(tl.int64)
                state_ok = sid != NULL_STATE_ID
                sid_safe = tl.where(state_ok, sid, 0)
                has_init = tl.load(has_init_ptr + cur_r, mask=state_ok, other=0) != 0
                read_state = state_ok & has_init

            j = (t - q_start).to(tl.int32)
            in_range = t < total_real
            out_ok = in_range & state_ok

            if (not has_token_map) & out_ok & (j >= STATE_LEN):
                # Hot interior fast path: no state boundary, no token remap.
                # Accumulate sequentially so only one tap buffer is live in UB.
                t_i64 = tl.cast(t, tl.int64)
                acc = tl.zeros([BLOCK_C], tl.float32)
                for k in tl.static_range(KERNEL_SIZE):
                    offset = (t_i64 - STATE_LEN + k * DILATION) * C + c_offs
                    acc += weights[k] * tl.load(x_ptr + offset, mask=c_mask, other=0.0).to(tl.float32)
                _store_ple_conv_output(
                    acc, residual_ptr, outer_residual_ptr, t_i64, c_offs, c_mask, out_ok, C, FUSE_RESIDUAL
                )
            else:
                output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)
                base_state = state_ptr + sid_safe * state_bs
                acc = tl.zeros([BLOCK_C], tl.float32)
                for k in tl.static_range(0, KERNEL_SIZE):
                    h = j + DILATION * k
                    from_state = h <= STATE_LEN - 1
                    if from_state:
                        tap = tl.load(
                            base_state + h * state_ws + c_offs * state_cs,
                            mask=c_mask & read_state,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        input_t_raw = q_start + h - STATE_LEN
                        input_t = tl.load(
                            token_idx_ptr + input_t_raw,
                            mask=has_token_map & out_ok,
                            other=input_t_raw,
                        ).to(tl.int64)
                        tap = tl.load(
                            x_ptr + input_t * C + c_offs,
                            mask=c_mask & out_ok,
                            other=0.0,
                        ).to(tl.float32)
                    acc += weights[k] * tap

                _store_ple_conv_output(
                    acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, out_ok, C, FUSE_RESIDUAL
                )


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_decode_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    c_offs = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)
    sid = tl.load(state_idx_ptr + t * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    if HAS_INIT:
        has_init = tl.load(has_init_ptr + t, mask=state_ok, other=0) != 0
    else:
        has_init = state_ok
    read_state = state_ok & has_init
    base_state = state_ptr + sid_safe * state_bs

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = DILATION * k
        if h < STATE_LEN:
            tap = tl.load(
                base_state + h * state_ws + c_offs * state_cs,
                mask=c_mask & read_state,
                other=0.0,
            ).to(tl.float32)
        else:
            tap = tl.load(
                x_ptr + output_t * C + c_offs,
                mask=c_mask & state_ok,
                other=0.0,
            ).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    _store_ple_conv_output(acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, state_ok, C, FUSE_RESIDUAL)

    # Decode has one program per request and channel block, so state writeback
    # can share the convolution launch.
    decode_input = tl.load(
        x_ptr + output_t * C + c_offs,
        mask=c_mask & state_ok,
        other=0.0,
    )
    for i in tl.static_range(0, STATE_LEN):
        if i < STATE_LEN - 1:
            next_state = tl.load(
                base_state + (i + 1) * state_ws + c_offs * state_cs,
                mask=c_mask & state_ok & has_init,
                other=0.0,
            )
        else:
            next_state = decode_input
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            next_state,
            mask=c_mask & state_ok,
        )


# Write back separately so every token reads the old state.
@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    if not state_ok:
        return

    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    if qlen <= 0:
        return

    has_init = tl.load(has_init_ptr + r) != 0
    src_ok = state_ok & has_init

    base_state = state_ptr + sid * state_bs
    for i in tl.static_range(0, STATE_LEN):
        m = qlen + i
        from_state = m <= STATE_LEN - 1
        state_value = tl.load(
            base_state + m * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & src_ok,
            other=0.0,
        )
        input_t = q_start + m - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_value = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & (~from_state),
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            value,
            mask=c_mask,
        )


# Speculative (MTP) short convolution. Unlike decode, each request may span
# multiple speculative tokens, so we (1) binary-search query_start_loc to map a
# token back to its request, (2) roll the state window back to the last accepted
# token via slot_off, and (3) write state back in a separate kernel so every
# token reads the old state (avoids races between programs of the same request).
@triton.jit(do_not_specialize=["num_reqs", "bs_iters", "has_token_map"])
def _ple_conv_spec_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    has_token_map,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
):
    t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    # Locate the request containing this token via binary search over qsl.
    lo = tl.full([], 1, tl.int32)
    hi = tl.full([], num_reqs + 1, tl.int32)
    for _ in range(bs_iters):
        mid = (lo + hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
        pred = qmid <= t
        lo = tl.where(pred, mid + 1, lo)
        hi = tl.where(pred, hi, mid)
    r = tl.minimum(lo - 1, num_reqs - 1)
    q_start = tl.load(qsl_ptr + r)
    j = (t - q_start).to(tl.int32)
    total_real = tl.load(qsl_ptr + num_reqs)
    in_range = t < total_real

    # Roll back draft state to the last accepted token.
    num_acc = tl.load(num_acc_ptr + r)
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    read_state = state_ok
    out_ok = in_range

    base_state = state_ptr + sid_safe * state_bs
    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(
            base_state + (h + slot_off) * state_ws + c_offs * state_cs,
            mask=c_mask & read_state & from_state,
            other=0.0,
        )
        input_t = q_start + h - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & out_ok & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & out_ok & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + k * C + c_offs,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    _store_ple_conv_output(acc, residual_ptr, outer_residual_ptr, output_t, c_offs, c_mask, out_ok, C, FUSE_RESIDUAL)


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_spec_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    if not state_ok:
        return

    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    num_acc = tl.load(num_acc_ptr + r)
    # Use the same rollback window as the output kernel.
    slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(tl.int32)
    shift = 1

    src_ok = state_ok
    base_state = state_ptr + sid * state_bs
    for i in tl.static_range(0, STATE_WIDTH):
        m = shift + i
        from_state = m <= STATE_LEN - 1
        # Short or graph-padded spec chunks preserve the unused state tail.
        do_write = i < STATE_LEN + qlen - 1
        state_value = tl.load(
            base_state + (slot_off + m) * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & src_ok,
            other=0.0,
        )
        input_t = q_start + m - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & (~from_state) & do_write,
            other=input_t,
        ).to(tl.int64)
        input_value = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & (~from_state) & do_write,
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            value,
            mask=c_mask & do_write,
        )


def ple_conv_spec(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Run speculative short conv with channel-contiguous weights and a
    separate (race-free) state writeback."""
    if query_start_loc is None or num_accepted_tokens is None:
        raise ValueError("query_start_loc and num_accepted_tokens are required for spec decode")
    BLOCK_C = PLE_BLOCK_C
    T, C = inputs.shape
    K = conv_weights.shape[1]
    state_len = (K - 1) * dilation
    state_width = state_len + spec_query_len - 1
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[2] != C or conv_state.shape[1] < state_width:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_width}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()
    num_reqs = state_indices.numel()
    binary_search_iters = max(num_reqs, 1).bit_length()

    state_idx_stride = state_indices.stride(0)
    weights_by_tap = conv_weights.transpose(0, 1).contiguous()

    _ple_conv_spec_kernel[(T, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        weights_by_tap,
        residual,
        outer_residual,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        num_reqs,
        binary_search_iters,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=K,
        SPEC_QUERY_LEN=spec_query_len,
        NULL_STATE_ID=NULL_BLOCK_ID,
        FUSE_RESIDUAL=outer_residual is not None,
        num_warps=PLE_NUM_WARPS,
    )
    _ple_conv_spec_writeback_kernel[(num_reqs, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        SPEC_QUERY_LEN=spec_query_len,
        STATE_WIDTH=state_width,
        NULL_STATE_ID=NULL_BLOCK_ID,
        num_warps=PLE_NUM_WARPS,
    )


def ple_conv_prefill(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Update state and write activated convolution into residual.
    A non-None outer_residual enables both fused residual additions.
    """
    BLOCK_C = PLE_BLOCK_C
    T, C = inputs.shape
    K = conv_weights.shape[1]
    state_len = (K - 1) * dilation
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[2] != C or conv_state.shape[1] < state_len:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_len}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()

    if query_start_loc is None or has_initial_states is None:
        raise ValueError("query_start_loc and has_initial_states are required for prefill")
    num_reqs = state_indices.numel()
    binary_search_iters = max(num_reqs, 1).bit_length()

    # Pure-prefill indices can be a strided block-table column view.
    state_idx_stride = state_indices.stride(0)

    # Constexpr flags eliminate accesses to optional None arguments. Without a
    # token map, state_indices is an unused but device-resident placeholder.
    weights_by_tap = conv_weights.transpose(0, 1).contiguous()
    if T > 0:
        init_device_properties_triton()
        t_tile = 256 if T >= 1024 else 32
        num_t_tiles = triton.cdiv(T, t_tile)
        num_c_tiles = triton.cdiv(C, BLOCK_C)
        num_progs = min(get_vectorcore_num(), num_t_tiles * num_c_tiles)
        _ple_conv_kernel[(num_progs,)](
            inputs,
            conv_state,
            weights_by_tap,
            residual,
            outer_residual,
            state_indices,
            query_start_loc,
            has_initial_states,
            token_indices if token_indices is not None else state_indices,
            token_indices is not None,
            T,
            num_t_tiles,
            num_reqs,
            binary_search_iters,
            state_idx_stride,
            state_bs,
            state_ws,
            state_cs,
            C=C,
            BLOCK_C=BLOCK_C,
            T_TILE=t_tile,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=K,
            FUSE_RESIDUAL=outer_residual is not None,
            NULL_STATE_ID=NULL_BLOCK_ID,
            num_warps=PLE_NUM_WARPS,
        )
    _ple_conv_writeback_kernel[(num_reqs, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        state_indices,
        query_start_loc,
        has_initial_states,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        NULL_STATE_ID=NULL_BLOCK_ID,
        num_warps=PLE_NUM_WARPS,
    )


def ple_conv_decode(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Run decode with channel-contiguous weights and fused state writeback."""
    T, C = inputs.shape
    if token_indices is not None:
        T = token_indices.numel()
    kernel_size = conv_weights.shape[1]
    state_len = (kernel_size - 1) * dilation
    if conv_state.shape[2] != C or conv_state.shape[1] < state_len:
        raise ValueError(
            f"conv_state must have shape [slots, window, channels], with channels={C} and window >= {state_len}"
        )
    state_bs, state_ws, state_cs = conv_state.stride()
    weights_by_tap = conv_weights.transpose(0, 1).contiguous()
    _ple_conv_decode_kernel[(T, triton.cdiv(C, PLE_BLOCK_C))](
        inputs,
        conv_state,
        weights_by_tap,
        residual,
        outer_residual,
        state_indices,
        has_initial_states if has_initial_states is not None else state_indices,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        state_indices.stride(0),
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=PLE_BLOCK_C,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=kernel_size,
        HAS_INIT=has_initial_states is not None,
        NULL_STATE_ID=NULL_BLOCK_ID,
        FUSE_RESIDUAL=outer_residual is not None,
        num_warps=PLE_NUM_WARPS,
    )
