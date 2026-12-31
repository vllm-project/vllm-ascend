# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TileLang KDA prefill binding, sequence bounds and cache layout."""

from collections.abc import Callable
from itertools import pairwise
from typing import NamedTuple

import torch
from vllm.logger import logger

from vllm_ascend.ops.tilelang import is_ascend_tilelang_available

KDA_PREFILL_HEAD_DIM = 128


class KdaPrefillOffsets(NamedTuple):
    starts: tuple[int, ...]
    max_length: int


def prepare_kda_prefill_offsets(starts: tuple[int, ...] | None) -> KdaPrefillOffsets | None:
    if starts is None or len(starts) < 2 or starts[0] != 0:
        return None
    longest = 0
    for start, end in pairwise(starts):
        length = end - start
        if length <= 0:
            return None
        longest = max(longest, length)
    return KdaPrefillOffsets(starts, longest)


def has_kda_prefill_vectors(offsets, slots, flags, count, device) -> bool:
    return all(
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype == dtype
        and t.shape == (size,)
        and t.is_contiguous()
        for t, dtype, size in (
            (offsets, torch.int32, count + 1),
            (slots, torch.int32, count),
            (flags, torch.bool, count),
        )
    )


def has_kda_prefill_state_rows(state, heads, head_dim) -> bool:
    return state.shape[1:] == (heads, head_dim, head_dim) and state.stride()[1:] == (head_dim * head_dim, head_dim, 1)


def resolve_kda_prefill_offsets(tokens, heads, head_dim, cu_seqlens_host) -> KdaPrefillOffsets | None:
    """Reuse validated offsets or prepare them for a standalone call."""
    if head_dim != KDA_PREFILL_HEAD_DIM or heads <= 0:
        return None
    offsets = (
        cu_seqlens_host
        if isinstance(cu_seqlens_host, KdaPrefillOffsets)
        else prepare_kda_prefill_offsets(cu_seqlens_host)
    )
    return offsets if offsets is not None and offsets.starts[-1] == tokens else None


class KdaPrefillKernels(NamedTuple):
    """Optional prefill stages for one bound cache. Neither retains cache tensors."""

    conv: Callable | None = None
    recurrence: Callable | None = None

    @classmethod
    def bind(
        cls,
        conv_state: torch.Tensor | None,
        state: torch.Tensor | None,
        *,
        heads: int,
        head_dim: int,
        kernel_size: int,
        dtype: torch.dtype,
    ) -> "KdaPrefillKernels":
        if dtype != torch.bfloat16 or not is_ascend_tilelang_available():
            return cls()

        conv = recurrence = None
        if conv_state is not None and conv_state.dtype == dtype:
            try:
                from vllm_ascend.ops.tilelang.kda.causal_conv1d import register_kda_conv_warmup

                conv = register_kda_conv_warmup(conv_state.device, heads * head_dim, kernel_size)
            except (ImportError, OSError) as exc:
                logger.warning_once("Using CANN for KDA convolution because TileLang could not load (%s).", str(exc))

        if state is not None and has_kda_prefill_state_rows(state, heads, head_dim):
            try:
                from vllm_ascend.ops.tilelang.kda.prefill import register_kda_prefill_warmup

                recurrence = register_kda_prefill_warmup(state.device, heads, head_dim, state.stride(0), state.dtype)
            except (ImportError, OSError) as exc:
                logger.warning_once(
                    "Using CANN for KDA recurrence because Prepare or TileLang could not load (%s).", str(exc)
                )
        return cls(conv, recurrence)

    def for_batch(self, offsets: KdaPrefillOffsets | None, tokens: int) -> "KdaPrefillKernels":
        return self if offsets is not None and offsets.starts[-1] == tokens else KdaPrefillKernels()
