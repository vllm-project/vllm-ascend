# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Thin torch.ops wrapper for the fused GDN decode recurrent operator.

``GdnFusedRecurrentQuant`` (``csrc/attention/gdn_fused_recurrent_quant``,
compiled by ``csrc/build_aclnn.sh`` and registered as
``torch.ops._C_ascend.npu_gdn_fused_recurrent_quant``) runs one decode
recurrent step directly over the int8 state pool and its fp32 scale pool:
dequantization on load, fp32 math, quantization on store, all inside the
kernel. It replaces the ``quant_decode_begin -> stock recurrent kernel ->
quant_decode_commit`` scratch cycle of
:mod:`vllm_ascend.ops.gdn_state_quant` when ``VLLM_ASCEND_GDN_FUSED_RECURRENT``
is enabled.

Layout contract (the kernel addresses the pools densely, same assumption as
the stock recurrent csrc operator):

* ``ssm_pool``   [sBlock, Nv, Dv, Dk] int8, contiguous — updated in place
* ``scale_pool`` [sBlock, Nv, Dv, 1]  fp32, contiguous — updated in place
* q/k/v          [T, N, D]            bf16
* beta           [T, Nv]              bf16 (cast from the gating output
                                       dtype, which follows ``b``)
* g              [T, Nv]              fp32
* actual_seq_lengths  [B + 1]         int32
* indices        [T]                  int32, pool slot per token

The op writes the pools in place, so a layout mismatch would poison the
whole cache silently across decode steps — every precondition below fails
loudly before that can happen.
"""

import torch
from vllm.logger import logger

# Observability: number of actual fused-op dispatches in this process.
# E2E tests use the counter (via gdn_fused_recurrent_dispatch_count) as the
# observable proof that decode batches really go through the fused operator.
# Pure integer increments — no device sync, capture-safe. Process-lifetime
# monotonic counter, only ever read from tests / log lines.
_FUSED_DISPATCH_COUNT = 0
_FUSED_DISPATCH_LOG_EVERY = 2048


def gdn_fused_recurrent_dispatch_count() -> int:
    """Number of fused-op dispatches so far in this process (observability)."""
    return _FUSED_DISPATCH_COUNT


def gdn_fused_recurrent_enabled() -> bool:
    """True when VLLM_ASCEND_GDN_FUSED_RECURRENT is set."""
    from vllm_ascend import envs

    return bool(envs.VLLM_ASCEND_GDN_FUSED_RECURRENT)


def fused_recurrent_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    ssm_pool: torch.Tensor,
    scale_pool: torch.Tensor,
    actual_seq_lengths: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    scale_value: float = 1.0,
) -> torch.Tensor:
    """One fused decode recurrent step over the int8 state pool.

    Drop-in replacement for the ``quant_decode_begin -> stock recurrent
    kernel -> quant_decode_commit`` decode cycle: consumes the
    (ssm_int8, scale) pool views directly, updates them in place, and
    returns the bf16 attention output ``[T, Nv, Dv]``.
    """
    global _FUSED_DISPATCH_COUNT

    if ssm_pool is None or scale_pool is None:
        raise RuntimeError(
            "gdn_fused_recurrent: fused decode requires the (conv, ssm_int8, "
            "scale) pool layout -- enable VLLM_ASCEND_GDN_STATE_QUANT=1 "
            "(got ssm_pool=None or scale_pool=None)."
        )
    if ssm_pool.dtype != torch.int8:
        raise RuntimeError(
            "gdn_fused_recurrent: ssm_pool must be the int8 quantized pool "
            f"(got dtype {ssm_pool.dtype}); enable VLLM_ASCEND_GDN_STATE_QUANT=1."
        )
    if scale_pool.dtype != torch.float32:
        raise RuntimeError(f"gdn_fused_recurrent: scale_pool must be fp32 (got dtype {scale_pool.dtype}).")
    from vllm_ascend import envs

    if envs.VLLM_ASCEND_GDN_STATE_BITS != 8:
        raise RuntimeError(
            "gdn_fused_recurrent: the fused op is built for the 8-bit "
            "quantization range (+-127, qmax=127) but VLLM_ASCEND_GDN_STATE_BITS="
            f"{envs.VLLM_ASCEND_GDN_STATE_BITS}; set it to 8 or disable "
            "VLLM_ASCEND_GDN_FUSED_RECURRENT."
        )
    if not ssm_pool.is_contiguous():
        # The kernel writes the pool in place through dense GM addressing.
        # A padded/strided view would corrupt neighboring pages silently.
        raise RuntimeError(
            "gdn_fused_recurrent: ssm_pool must be contiguous (dense "
            "[sBlock, Nv, Dv, Dk] layout); got a strided view with "
            f"stride={tuple(ssm_pool.stride())}."
        )
    if not scale_pool.is_contiguous():
        raise RuntimeError(
            f"gdn_fused_recurrent: scale_pool must be contiguous; got stride={tuple(scale_pool.stride())}."
        )
    if g is not None and g.dtype != torch.float32:
        g = g.to(torch.float32)
    if beta.dtype != torch.bfloat16:
        # fused_gdn_gating returns beta with the dtype of its ``b`` input;
        # the fused op (like the stock op) consumes bf16 beta.
        beta = beta.to(torch.bfloat16)

    _FUSED_DISPATCH_COUNT += 1
    if _FUSED_DISPATCH_COUNT == 1 or _FUSED_DISPATCH_COUNT % _FUSED_DISPATCH_LOG_EVERY == 0:
        logger.info(
            "[gdn-fused] fused decode dispatch #%d: T=%d sBlock=%d",
            _FUSED_DISPATCH_COUNT,
            query.shape[0],
            ssm_pool.shape[0],
        )
    return torch.ops._C_ascend.npu_gdn_fused_recurrent_quant(
        query,
        key,
        value,
        beta,
        ssm_pool,
        scale_pool,
        actual_seq_lengths,
        ssm_state_indices,
        g,
        None,
        num_accepted_tokens,
        scale_value,
    )
