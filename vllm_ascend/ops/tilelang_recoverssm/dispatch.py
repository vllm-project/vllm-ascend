# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 RecoverSSM dispatch for Verify, Commit, and Compact."""

from functools import cache, lru_cache, wraps

import torch

from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


@cache
def _is_a3(device: torch.device) -> bool:
    return device.type == "npu" and get_ascend_device_type() == AscendDeviceType.A3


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

    return verify


@lru_cache(maxsize=2)
def _commit_kernel(align: bool):
    from ._backward_commit import build

    return build(align)


def wrap_commit(original, *, backward: bool = True):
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
        if (
            not backward
            or not _is_a3(state.device)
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
            or table.dtype != torch.int64
            or not table.is_contiguous()
            or state_indices.shape != (rows,)
            or state_indices.dtype != torch.int32
            or state_indices.stride(0) < 1
            or any(t.device != state.device for t in args[1:])
            or any(t.ndim != 1 or t.numel() < rows or t.dtype != torch.int32 or not t.is_contiguous() for t in plan)
        ):
            return original(*args, spec_query_len=spec_query_len, align_mode=align_mode)
        _commit_kernel(align_mode).adapter._forward_from_prebuild_lib(
            *args, rows, layers, state_indices.stride(0), stream=torch.npu.current_stream(state.device).npu_stream
        )

    return commit


@lru_cache(maxsize=8)
def _compact_kernel(channels: int, history: int, align: bool, index_dtype: str):
    from ._multilayer_compact import build

    return build(channels, history, align, index_dtype)


def wrap_compact(original):
    """Bind the dynamic multilayer A3 Compact operator."""

    @wraps(original)
    def compact(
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
        tables = (
            conv_state_base_addrs,
            conv_state_block_strides,
            conv_state_dim_strides,
            conv_state_token_strides,
        )
        plan = (commit_lens, final_state_indices, boundary_state_indices, boundary_recovery_lens)
        rows, layers = state_indices.numel(), conv_state_base_addrs.numel()
        contiguous_channel = dim_stride == 1 or (dim_stride is None and layers == 1 and conv_state_ref.stride(1) == 1)
        supported = (
            _is_a3(conv_state_ref.device)
            and conv_state_ref.ndim == 3
            and conv_state_ref.dtype == torch.bfloat16
            and conv_state_ref.shape[0] > 0
            and (conv_state_ref.shape[1], conv_history_len) in ((10240, 9), (5120, 3))
            and conv_state_ref.shape[2] >= conv_history_len + 3
            and contiguous_channel
            and conv_state_ref.stride(1) == 1
            and conv_state_ref.stride(2) >= conv_state_ref.shape[1]
            and rows > 0
            and layers > 0
            and state_indices.ndim == 1
            and state_indices.stride(0) > 0
            and state_indices.dtype in (torch.int32, torch.int64)
            and all(t.shape == (layers,) and t.dtype == torch.int64 and t.is_contiguous() for t in tables)
            and all(t.ndim == 1 and t.numel() >= rows and t.dtype == torch.int32 and t.is_contiguous() for t in plan)
            and all(t.device == conv_state_ref.device for t in (*tables, state_indices, *plan))
        )
        if not supported:
            return original(
                conv_state_ref,
                *tables,
                state_indices,
                *plan,
                conv_history_len=conv_history_len,
                align_mode=align_mode,
                dim_stride=dim_stride,
                null_block_id=null_block_id,
            )
        index_dtype = "int32" if state_indices.dtype == torch.int32 else "int64"
        kernel = _compact_kernel(conv_state_ref.shape[1], conv_history_len, align_mode, index_dtype)
        kernel.adapter._forward_from_prebuild_lib(
            conv_state_base_addrs,
            conv_state_block_strides,
            conv_state_token_strides,
            state_indices,
            *plan,
            rows,
            layers,
            state_indices.stride(0),
            null_block_id,
            stream=torch.npu.current_stream(conv_state_ref.device).npu_stream,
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
