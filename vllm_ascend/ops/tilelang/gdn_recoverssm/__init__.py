# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tensor contracts and optional upstream TileLang dispatch for GDN RecoverSSM."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Literal

import torch

from vllm_ascend.ops.tilelang import HAS_TILELANG

HEAD_DIM = 128
# Both Verify paths write [delta, normalized key, decay] and both Commit paths read it.
REPLAY_KEY_OFFSET = HEAD_DIM
REPLAY_DECAY_OFFSET = REPLAY_KEY_OFFSET + HEAD_DIM
REPLAY_DIM = REPLAY_DECAY_OFFSET + 1

# Commit plan rows 0..2 hold accepted lengths (all, direct, boundary).
# The page fields below are shared by Plan, Compact and both state kernels.
PLAN_FINAL_PAGE = 3
PLAN_BOUNDARY_PAGE = 4
PLAN_BOUNDARY_STEP = 5
PLAN_ROWS = PLAN_BOUNDARY_STEP + 1
# Per layer: state and replay pointers with page strides, or a conv pointer with three strides.
TABLE_ROWS = 4
DMA_SLOTS = 2  # Alternate reads and writebacks without reusing a slot in flight.

DEFAULT_RECURRENT_TILE_V = 8  # Eight 32-lane warps per block for both warmup and runtime.
# Validated operator domain, independent of the four-step Cube specialization.
MAX_GQA_RATIO = 16
MAX_WINDOW = 32
# Fallback launch caps when the caller supplies no device-specific core counts.
DEFAULT_CUBE_BLOCKS = 32
DEFAULT_VECTOR_BLOCKS = 64
StateDtypeName = Literal["bfloat16", "float32"]


def validate_geometry(
    hk: int,
    hv: int,
    key_dim: int,
    value_dim: int,
    window: int,
    state_dtype: str,
) -> None:
    if (key_dim, value_dim) != (HEAD_DIM, HEAD_DIM):
        raise ValueError("TileLang GDN requires K=V=128")
    if hk < 1 or hv < 1 or hv % hk or hv // hk > MAX_GQA_RATIO:
        raise ValueError("TileLang GDN requires integral GQA in [1, 16]")
    if state_dtype not in ("bfloat16", "float32") or not 1 <= window <= MAX_WINDOW:
        raise ValueError("TileLang GDN requires BF16/FP32 state and window in [1, 32]")


@dataclass(frozen=True)
class GDNRecoverSSMContract:
    local_num_k_heads: int
    local_num_v_heads: int
    state_dtype: StateDtypeName
    spec_query_len: int = 4
    head_k_dim: int = HEAD_DIM
    head_v_dim: int = HEAD_DIM
    max_cube_blocks: int = DEFAULT_CUBE_BLOCKS
    max_vector_blocks: int = DEFAULT_VECTOR_BLOCKS


_TokenStrides = tuple[int, int, int]


@dataclass(frozen=True)
class GDNWarmupLayout:
    """One additional graph input layout. Keep the ordinary worker's key count unchanged."""

    offset_dtype: torch.dtype = torch.int32
    accepted_dtype: torch.dtype = torch.int32
    mapping_dtype: torch.dtype = torch.int32
    table_dtype: torch.dtype = torch.int32
    computed_dtype: torch.dtype = torch.int32
    index_stride: int = 1
    qkv_strides: tuple[_TokenStrides, _TokenStrides, _TokenStrides] | None = None


@dataclass(frozen=True)
class GDNRecoverSSMKernelSet:
    contract: GDNRecoverSSMContract
    verify: Callable[..., torch.Tensor]
    prepare_commit: Callable[..., Any]
    commit: Callable[..., None]
    register_warmup: Callable[..., None]


def resolve_tilelang_ops(contract: GDNRecoverSSMContract, *, device_index: int = 0) -> GDNRecoverSSMKernelSet:
    validate_geometry(
        contract.local_num_k_heads,
        contract.local_num_v_heads,
        contract.head_k_dim,
        contract.head_v_dim,
        contract.spec_query_len,
        contract.state_dtype,
    )
    if contract.max_cube_blocks < 1 or contract.max_vector_blocks < 1:
        raise ValueError("TileLang GDN requires positive AIC/AIV block caps")
    if not HAS_TILELANG:
        raise ImportError("TileLang package is not installed")

    from ._jit import dtype_name
    from .commit import (
        GenericCommitKey,
        PlanKey,
        _default_commit_kernels,
        commit,
        commit_keys,
        plan_grid_blocks,
        prepare_commit,
    )
    from .verify import ChunkedVerifyKey, RecurrentVerifyKey, _default_verify_kernels, supports_chunked_verify, verify

    # Warmup and direct execution must use the same JIT instances on this device.
    # Only immutable, model-specific launch parameters are bound to the callables below.
    chunked_kernel, recurrent_kernel = _default_verify_kernels(device_index)
    plan_kernel, state_kernel, compact_kernel, generic_kernel = _default_commit_kernels(device_index)

    verify_kwargs: dict[str, Any] = {
        "chunked_kernel": chunked_kernel,
        "recurrent_kernel": recurrent_kernel,
    }
    commit_kwargs: dict[str, Any] = {
        "plan_jit": plan_kernel,
        "state_jit": state_kernel,
        "compact_jit": compact_kernel,
        "generic_jit": generic_kernel,
    }
    if contract.max_cube_blocks != DEFAULT_CUBE_BLOCKS:
        verify_kwargs["cube_block_cap"] = contract.max_cube_blocks
    if contract.max_vector_blocks != DEFAULT_VECTOR_BLOCKS:
        verify_kwargs["block_cap"] = contract.max_vector_blocks
        commit_kwargs["block_cap"] = contract.max_vector_blocks

    bound_verify: Callable[..., torch.Tensor] = partial(verify, **verify_kwargs)
    worker_commit = partial(commit, **commit_kwargs)

    def register_warmup(
        *,
        a_log_dtype: torch.dtype,
        dt_bias_dtype: torch.dtype,
        checkpoint_stride: tuple[int, int, int, int],
        replay_stride: tuple[int, int, int, int],
        conv_dtype: torch.dtype,
        conv_channels: int,
        conv_history_len: int,
        conv_shared_dim_stride: int | None,
        num_layers: int,
        capacity: int,
        align: bool,
        checkpoint_offset: int = 0,
        block_sizes: Sequence[int] = (),
        index_dtype: torch.dtype = torch.int32,
        layout: GDNWarmupLayout | None = None,
        scale: float | None = None,
        softplus_beta: float = 1.0,
        softplus_threshold: float = 20.0,
        use_qk_l2norm_in_kernel: bool = True,
    ) -> None:
        hk = contract.local_num_k_heads
        hv = contract.local_num_v_heads
        window = contract.spec_query_len
        state_dt = contract.state_dtype
        al_dt = dtype_name(a_log_dtype)
        bias_dt = dtype_name(dt_bias_dtype)
        layout = layout or GDNWarmupLayout()
        metadata = (
            index_dtype,
            layout.offset_dtype,
            layout.accepted_dtype,
            layout.mapping_dtype,
            layout.table_dtype,
            layout.computed_dtype,
        )
        if any(dt not in (torch.int32, torch.int64) for dt in metadata) or layout.index_stride < 1:
            raise ValueError("GDN warmup requires integer metadata and a positive index stride")
        idx_dt, off_dt, accepted_dt, mapping_dt, table_dt, computed_dt = map(dtype_name, metadata)
        index_stride = (layout.index_stride,)
        conv_dt = dtype_name(conv_dtype)
        scale_val = HEAD_DIM**-0.5 if scale is None else float(scale)
        block_cap = contract.max_vector_blocks
        cube_block_cap = contract.max_cube_blocks

        # Verify warmup: cover both strided packed-conv QKV views and contiguous QKV views.
        packed_row_stride = (2 * hk + hv) * HEAD_DIM
        qkv_layouts = (
            (layout.qkv_strides,)
            if layout.qkv_strides is not None
            else (
                ((packed_row_stride, HEAD_DIM, 1), (packed_row_stride, HEAD_DIM, 1), (packed_row_stride, HEAD_DIM, 1)),
                ((hk * HEAD_DIM, HEAD_DIM, 1), (hk * HEAD_DIM, HEAD_DIM, 1), (hv * HEAD_DIM, HEAD_DIM, 1)),
            )
        )
        if supports_chunked_verify(window, state_dt, hv // hk, checkpoint_stride, checkpoint_offset):
            chunked_kernel.register_warmup(
                [
                    ChunkedVerifyKey(
                        al_dt,
                        bias_dt,
                        off_dt,
                        idx_dt,
                        (1,),
                        (hv, 1),
                        (hv, 1),
                        (1,),
                        qs,
                        ks,
                        vs,
                        tuple(checkpoint_stride),
                        tuple(replay_stride),
                        (1,),
                        index_stride,
                        (hv * HEAD_DIM, HEAD_DIM, 1),
                        hk,
                        hv,
                        window,
                        cube_block_cap,
                        bool(use_qk_l2norm_in_kernel),
                        scale_val,
                        float(softplus_beta),
                        float(softplus_threshold),
                    )
                    for qs, ks, vs in qkv_layouts
                ]
            )
        # Even compatible caches can receive offset Q/K views during replay.
        # Warm the recurrent fallback before graph capture as well.
        recurrent_dtypes = (
            al_dt,
            "bfloat16",
            "bfloat16",
            bias_dt,
            "bfloat16",
            "bfloat16",
            "bfloat16",
            state_dt,
            "float32",
            off_dt,
            idx_dt,
            "bfloat16",
        )
        recurrent_kernel.register_warmup(
            [
                RecurrentVerifyKey(
                    recurrent_dtypes,
                    (
                        (1,),
                        (hv, 1),
                        (hv, 1),
                        (1,),
                        qs,
                        ks,
                        vs,
                        tuple(checkpoint_stride),
                        tuple(replay_stride),
                        (1,),
                        index_stride,
                        (hv * HEAD_DIM, HEAD_DIM, 1),
                    ),
                    hk,
                    hv,
                    window,
                    DEFAULT_RECURRENT_TILE_V,
                    block_cap,
                    bool(use_qk_l2norm_in_kernel),
                    scale_val,
                    float(softplus_beta),
                    float(softplus_threshold),
                )
                for qs, ks, vs in qkv_layouts
            ]
        )

        # Plan warmup across unique block sizes and mapping modes.
        # Table width and row stride are runtime T.int32 scalars so sliced
        # block_table views share one compiled Plan kernel without misses.
        grid_blocks = plan_grid_blocks(capacity, block_cap)
        unique_block_sizes = list(dict.fromkeys(block_sizes)) if align else [1]
        plan_kernel.register_warmup(
            [
                PlanKey(
                    (
                        accepted_dt,
                        idx_dt,
                        off_dt,
                        mapping_dt if mapped else idx_dt,
                        table_dt if align else idx_dt,
                        computed_dt if align else idx_dt,
                    ),
                    ((1,), index_stride, (1,), (1,) if mapped else index_stride, (1,) if align else index_stride),
                    1,
                    capacity,
                    window,
                    block_size,
                    mapped,
                    align,
                    grid_blocks,
                )
                for block_size in unique_block_sizes
                for mapped in (False, True)
            ]
        )

        # Commit / Compact warmup.
        ss_inner = (checkpoint_stride[1], checkpoint_stride[2], checkpoint_stride[3])
        rs_inner = (replay_stride[1], replay_stride[2], replay_stride[3])
        compact_key, state_key = commit_keys(
            num_layers=num_layers,
            hv=hv,
            spec_query_len=window,
            channels=conv_channels,
            history_len=conv_history_len,
            capacity=capacity,
            index_stride=index_stride,
            index_dtype=idx_dt,
            state_dtype=state_dt,
            conv_dtype=conv_dt,
            ss=ss_inner,
            rs=rs_inner,
            align=align,
            commit_conv=True,
            block_cap=block_cap,
            conv_dim_stride=conv_shared_dim_stride,
        )
        if isinstance(state_key, GenericCommitKey):
            generic_kernel.register_warmup([replace(state_key, conv=False), state_key])
        else:
            if compact_key is not None:
                compact_kernel.register_warmup([compact_key])
            state_kernel.register_warmup([state_key])

    return GDNRecoverSSMKernelSet(
        contract=contract,
        verify=bound_verify,
        prepare_commit=prepare_commit,
        commit=worker_commit,
        register_warmup=register_warmup,
    )
