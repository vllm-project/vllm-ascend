# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 RecoverSSM dispatch for Verify, Commit, and Compact."""

import logging
from functools import cache, lru_cache, wraps

import torch

_ROWS = (1, 2, 4, 8, 9, 11, 12, 16)
_POSTPROCESS_ROWS = range(1, 17)
_LOG = logging.getLogger(__name__)


@cache
def _is_a3(device):
    return device.type == "npu" and torch.npu.get_device_name(device) == "Ascend910_9382"


@lru_cache(maxsize=64)
def _verify_kernel(
    rows, pages, tokens, state_stride, replay_stride, index_stride, gate_stride, b_token_stride, v_token_stride
):
    if (
        rows in (12, 16)
        and tokens == 4 * rows
        and pages in (2403, 2404)
        and (state_stride, replay_stride) == (458752, 24672)
        and index_stride in (1, 4)
        and (gate_stride, b_token_stride) in ((24, 24), (48, 48))
        and v_token_stride in (3072, 5120)
    ):
        from .window_verify import build_window

        return build_window(
            rows, pages, tokens, state_stride, replay_stride, index_stride, gate_stride, b_token_stride, v_token_stride
        )

    from .verify import build

    packed_replay = rows in (8, 12) and tokens == 4 * rows
    return build(
        128,
        rows=rows,
        pages=pages,
        tokens=tokens,
        state_stride=state_stride,
        replay_stride=replay_stride,
        index_stride=index_stride,
        gate_stride=gate_stride,
        b_token_stride=b_token_stride,
        v_token_stride=v_token_stride,
        rebase_pages=True,
        packed_replay=packed_replay,
    )


def wrap_verify(original):
    @wraps(original)
    def verify(A_log, a, b, dt_bias, q, k, v, **kw):
        h, replay = kw["checkpoint_state"], kw["replay_cache"]
        slots, starts = kw["state_indices"], kw["query_start_loc"]
        out = kw.get("out")
        if not _is_a3(q.device) or q.ndim != 4 or h.ndim != 4:
            return original(A_log, a, b, dt_bias, q, k, v, **kw)

        if kw.get("use_qk_l2norm_in_kernel", True):
            from .model_verify import supports_model_verify, verify_model

            if supports_model_verify(
                A_log,
                a,
                b,
                dt_bias,
                q,
                k,
                v,
                checkpoint_state=h,
                replay_cache=replay,
                query_start_loc=starts,
                state_indices=slots,
                spec_query_len=kw["spec_query_len"],
                scale=kw.get("scale"),
                softplus_beta=kw.get("softplus_beta", 1.0),
                softplus_threshold=kw.get("softplus_threshold", 20.0),
                use_qk_l2norm_in_kernel=True,
                out=out,
            ):
                return verify_model(A_log, a, b, dt_bias, q, k, v, **kw)
            return original(A_log, a, b, dt_bias, q, k, v, **kw)

        tokens, rows, pages = q.shape[1], slots.numel(), h.shape[0]
        if (
            rows not in _ROWS
            or pages < 1
            or slots.ndim != 1
            or slots.stride(0) < 1
            or any(t.device != q.device for t in (A_log, a, b, dt_bias, k, v, h, replay, slots, starts))
            or kw["spec_query_len"] != 4
            or kw.get("scale") not in (None, 128**-0.5)
            or kw.get("softplus_beta", 1.0) != 1
            or kw.get("softplus_threshold", 20.0) != 20
            or not (0 < tokens <= 4 * rows)
            or q.shape != (1, tokens, 8, 128)
            or k.shape != q.shape
            or v.shape != (1, tokens, 24, 128)
            or v.stride()[2:] != (128, 1)
            or h.shape[1:] != (24, 128, 128)
            or h.stride()[1:] != (16384, 128, 1)
            or replay.shape != (pages, 24, 4, 257)
            or replay.stride()[1:] != (1028, 257, 1)
            or h.stride(0) < 24 * 128 * 128
            or replay.stride(0) < 24 * 4 * 257
            or not q.is_contiguous()
            or not k.is_contiguous()
            or A_log.shape != (24,)
            or dt_bias.shape != (24,)
            or not A_log.is_contiguous()
            or not dt_bias.is_contiguous()
            or starts.shape != (rows + 1,)
            or not starts.is_contiguous()
            or starts.dtype != torch.int32
            or slots.dtype != torch.int32
            or A_log.dtype != torch.float32
            or replay.dtype != torch.float32
            or any(t.dtype != torch.bfloat16 for t in (q, k, v, h, a, b, dt_bias))
            or a.shape not in ((tokens, 24), (1, tokens, 24))
            or b.shape != a.shape
            or a.stride(-2) < 24
            or b.stride(-2) < 24
            or v.stride(1) < 24 * 128
            or a.stride(-1) != 1
            or b.stride(-1) != 1
            or (
                out is not None
                and (out.shape != v.shape or not out.is_contiguous() or out.dtype != v.dtype or out.device != v.device)
            )
        ):
            return original(A_log, a, b, dt_bias, q, k, v, **kw)
        a, b = a.view(tokens, 24), b.view(tokens, 24)
        kernel = _verify_kernel(
            rows, pages, tokens, h.stride(0), replay.stride(0), slots.stride(0), a.stride(0), b.stride(0), v.stride(1)
        )
        if out is None:
            out = torch.empty_like(v, memory_format=torch.contiguous_format)
        kernel.adapter._forward_from_prebuild_lib(
            A_log,
            a,
            b,
            dt_bias,
            q,
            k,
            v,
            h,
            replay,
            starts,
            slots,
            out,
            stream=torch.npu.current_stream(v.device).npu_stream,
        )
        return out

    return verify


@lru_cache(maxsize=32)
def _legacy_commit_kernel(layers, rows, stride, align):
    from .commit import build

    return build(layers, rows, 24, 1, steps=4, tile=128, align=align, index_stride=stride, packed=True, wide=True)


@lru_cache(maxsize=2)
def _commit_kernel(align):
    from ._backward_commit import build

    return build(align)


def wrap_commit(original, *, backward=True):
    @wraps(original)
    def commit(
        state,
        replay,
        state_commit_cache_address_stride_table,
        state_indices,
        commit_lens,
        final_state_indices,
        boundary_state_indices,
        boundary_recovery_lens,
        *,
        spec_query_len,
        align_mode,
    ):
        table = state_commit_cache_address_stride_table
        plan = (commit_lens, final_state_indices, boundary_state_indices, boundary_recovery_lens)
        args = (state, replay, table, state_indices, *plan)
        rows = state_indices.numel()
        layers = table.shape[2] if table.ndim == 3 else 0
        matched = (
            (rows in _POSTPROCESS_ROWS and layers == 12)
            or (rows in _ROWS and layers in (10, 13))
            or (rows in (1, 2) and layers in (1, 2))
        )
        if (
            not _is_a3(state.device)
            or state.dtype != torch.bfloat16
            or spec_query_len != 4
            or state.ndim != 4
            or state.shape[0] < 1
            or state.stride(0) < 24 * 128 * 128
            or state.shape[1:] != (24, 128, 128)
            or state.stride()[1:] != (16384, 128, 1)
            or replay.dtype != torch.float32
            or replay.shape != (state.shape[0], 24, 4, 257)
            or replay.stride(0) < 24 * 4 * 257
            or replay.stride()[1:] != (1028, 257, 1)
            or table.ndim != 3
            or table.shape[:2] != (2, 2)
            or rows == 0
            or layers == 0
            or (not backward and (not align_mode or not matched))
            or table.dtype != torch.int64
            or not table.is_contiguous()
            or state_indices.shape != (rows,)
            or state_indices.dtype != torch.int32
            or state_indices.stride(0) < 1
            or any(t.device != state.device for t in args[1:])
            or any(t.ndim != 1 or t.numel() < rows or t.dtype != torch.int32 or not t.is_contiguous() for t in plan)
        ):
            return original(*args, spec_query_len=spec_query_len, align_mode=align_mode)
        s = state_indices
        if backward:
            _commit_kernel(align_mode).adapter._forward_from_prebuild_lib(
                *args, rows, layers, s.stride(0), stream=torch.npu.current_stream(state.device).npu_stream
            )
            return
        raw_s = s.as_strided((1 + (rows - 1) * s.stride(0),), (1,))
        k = _legacy_commit_kernel(layers, rows, s.stride(0), align_mode)
        k(state[0].view(-1), replay[0].view(-1), table.view(-1), raw_s, *(t[:rows] for t in plan))

    return commit


@lru_cache(maxsize=8)
def _compact_kernel(channels, history, align, index_dtype):
    from ._multilayer_compact import build

    return build(channels, history, align, index_dtype)


def wrap_compact(original):
    """Bind the dynamic multilayer A3 Compact operator."""

    @wraps(original)
    def compact(
        ref,
        bases,
        block_strides,
        dim_strides,
        token_strides,
        source,
        counts,
        finals,
        boundaries,
        lengths,
        *,
        conv_history_len,
        align_mode,
        dim_stride,
        null_block_id,
    ):
        tables = (bases, block_strides, dim_strides, token_strides)
        plan = (counts, finals, boundaries, lengths)
        rows, layers = source.numel(), bases.numel()
        contiguous_channel = dim_stride == 1 or (dim_stride is None and layers == 1 and ref.stride(1) == 1)
        supported = (
            _is_a3(ref.device)
            and ref.ndim == 3
            and ref.dtype == torch.bfloat16
            and ref.shape[0] > 0
            and (ref.shape[1], conv_history_len) in ((10240, 9), (5120, 3))
            and ref.shape[2] >= conv_history_len + 3
            and contiguous_channel
            and ref.stride(1) == 1
            and ref.stride(2) >= ref.shape[1]
            and rows > 0
            and layers > 0
            and source.ndim == 1
            and source.stride(0) > 0
            and source.dtype in (torch.int32, torch.int64)
            and all(t.shape == (layers,) and t.dtype == torch.int64 and t.is_contiguous() for t in tables)
            and all(t.ndim == 1 and t.numel() >= rows and t.dtype == torch.int32 and t.is_contiguous() for t in plan)
            and all(t.device == ref.device for t in (*tables, source, *plan))
        )
        if not supported:
            return original(
                ref,
                *tables,
                source,
                *plan,
                conv_history_len=conv_history_len,
                align_mode=align_mode,
                dim_stride=dim_stride,
                null_block_id=null_block_id,
            )
        index_dtype = "int32" if source.dtype == torch.int32 else "int64"
        kernel = _compact_kernel(ref.shape[1], conv_history_len, align_mode, index_dtype)
        kernel.adapter._forward_from_prebuild_lib(
            bases,
            block_strides,
            token_strides,
            source,
            *plan,
            rows,
            layers,
            source.stride(0),
            null_block_id,
            stream=torch.npu.current_stream(ref.device).npu_stream,
        )

    return compact


def compact_conv_state(
    conv_state_ref,
    conv_state_base_addrs,
    conv_state_block_strides,
    conv_state_dim_strides,
    conv_state_token_strides,
    state_indices,
    commit_lens,
    final_state_indices,
    boundary_state_indices,
    boundary_recovery_lens,
    *,
    conv_history_len,
    align_mode,
    dim_stride,
    null_block_id,
):
    """Compact single-layer PLE or multilayer GDN history via the dynamic A3 kernel."""
    from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state as triton_compact

    return wrap_compact(triton_compact)(
        conv_state_ref,
        conv_state_base_addrs,
        conv_state_block_strides,
        conv_state_dim_strides,
        conv_state_token_strides,
        state_indices,
        commit_lens,
        final_state_indices,
        boundary_state_indices,
        boundary_recovery_lens,
        conv_history_len=conv_history_len,
        align_mode=align_mode,
        dim_stride=dim_stride,
        null_block_id=null_block_id,
    )
