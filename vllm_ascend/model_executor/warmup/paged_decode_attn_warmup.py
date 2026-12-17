# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm up the Triton paged decode attention kernel before graph capture."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.logger import logger
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.triton.paged_decode_attn import paged_decode_attention

if TYPE_CHECKING:
    from vllm_ascend.worker.worker import NPUWorker

_MAX_HEAD_DIM = 256


def _attention_shape(model_config) -> tuple[int, int, int] | None:
    hf_config = getattr(model_config, "hf_text_config", None) or model_config.hf_config
    num_heads = getattr(hf_config, "num_attention_heads", None)
    if not num_heads:
        return None
    num_kv_heads = getattr(hf_config, "num_key_value_heads", None) or num_heads
    head_dim = getattr(hf_config, "head_dim", None)
    if not head_dim:
        head_dim = getattr(hf_config, "hidden_size", 0) // num_heads
    if not head_dim:
        return None
    return int(num_heads), int(num_kv_heads), int(head_dim)


def _warmup(worker: NPUWorker) -> None:
    model_config = worker.model_config
    dtype = model_config.dtype
    if dtype not in (torch.bfloat16, torch.float16):
        return
    shape = _attention_shape(model_config)
    if shape is None:
        return
    num_heads, num_kv_heads, head_dim = shape
    if num_heads % num_kv_heads != 0:
        return
    if head_dim > _MAX_HEAD_DIM or head_dim & (head_dim - 1):
        return

    block_size = int(getattr(worker.cache_config, "block_size", 0) or 128)
    max_model_len = int(model_config.max_model_len)
    # Same static bound as the live path: the block table width.
    table_width = max(1, (max_model_len + block_size - 1) // block_size)

    device = worker.device
    query = torch.zeros((1, num_heads, head_dim), dtype=dtype, device=device)
    key_cache = torch.zeros((1, block_size, num_kv_heads, head_dim), dtype=dtype, device=device)
    value_cache = torch.zeros_like(key_cache)
    block_table = torch.zeros((1, table_width), dtype=torch.int32, device=device)
    seq_lens = torch.ones((1,), dtype=torch.int32, device=device)
    out = torch.zeros((1, num_heads, head_dim), dtype=dtype, device=device)

    paged_decode_attention(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        out=out,
        scale=head_dim**-0.5,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        max_pages=table_width,
        block_size=block_size,
    )
    logger.info(
        "paged_decode_attn Triton warmup complete (%d pages, %d/%d heads, head_dim=%d).",
        table_width,
        num_heads,
        num_kv_heads,
        head_dim,
    )


@torch.inference_mode()
def paged_decode_attn_warmup(worker: NPUWorker) -> None:
    """JIT the decode kernel for the shape the first decode step will use."""
    if not HAS_TRITON:
        return
    try:
        enabled = get_ascend_config().triton_decode_attn
    except RuntimeError:
        return
    if not enabled:
        return
    try:
        _warmup(worker)
    except Exception:
        # Warmup is a latency optimisation: a shape we cannot reproduce must
        # not stop the engine from starting.
        logger.warning("paged_decode_attn Triton warmup skipped.", exc_info=True)
