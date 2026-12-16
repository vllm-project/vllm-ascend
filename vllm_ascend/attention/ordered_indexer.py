#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Position-ordered mixed-precision indexer helpers for Atlas A5 Echo decode.

Implements the CUTOFF_BIT (bit 30) native-SFA-order preservation contract:
- Pure decode batches run C8 ordered QLI V2 (with return_value=1 + tag_cutoff)
  on FP8_DYNAMIC layers and BF16 ordered (row-dual or cross-core S2) on BF16
  layers.
- Mixed prefill+decode batches run the native indexer and encode the decode
  slice into ascending order with bit 30 marking the second ascending run.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.echo_decode import get_active_echo_decode

CUTOFF_BIT = 1 << 30
ORDERED_INDEXER_TOPK = 2048


try:
    from vllm.triton_utils import HAS_TRITON, tl, triton
except Exception:
    HAS_TRITON = False

if HAS_TRITON:

    @triton.jit
    def _tag_cutoff_kernel(indices_ptr, scores_ptr, out_ptr, K: tl.constexpr):
        row = tl.program_id(0)
        base = row * K
        last_idx = tl.load(indices_ptr + base + (K - 1))
        col = tl.arange(0, K)
        idx = tl.load(indices_ptr + base + col)
        sc = tl.load(scores_ptr + base + col)
        min_sc = tl.min(sc, axis=0)
        mask = (sc == min_sc) & (last_idx >= 0)
        idx = tl.where(mask, idx | 0x40000000, idx)
        tl.store(out_ptr + base + col, idx)


def tag_cutoff(indices: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Tag cutoff-tie tokens with bit 30 so Echo can restore native SFA order.

    Short rows are returned in identity order and their unused score slots are
    unspecified, so all tags are suppressed when the final index is padding.
    """
    if (
        HAS_TRITON
        and indices.device.type != "cpu"
        and indices.is_contiguous()
        and scores.is_contiguous()
        and indices.shape == scores.shape
        and indices.shape[-1] == ORDERED_INDEXER_TOPK
    ):
        out = torch.empty_like(indices)
        rows = indices.numel() // ORDERED_INDEXER_TOPK
        _tag_cutoff_kernel[(rows,)](indices, scores, out, ORDERED_INDEXER_TOPK)
        return out
    equal = scores == scores.amin(-1, keepdim=True)
    tagged = equal & (indices[..., -1:] >= 0)
    return torch.where(tagged, indices.bitwise_or(CUTOFF_BIT), indices)


def encode_native(indices: torch.Tensor) -> torch.Tensor:
    """Encode native unordered top-k indices into ascending order + CUTOFF_BIT.

    Native SFA indexers emit two ascending runs (strictly above cutoff, then
    ties at cutoff). Tagging the second run with CUTOFF_BIT and sorting by
    position preserves the exact native column order across Echo packing.
    """
    drop = (indices[..., 1:] < indices[..., :-1]) & (indices[..., 1:] >= 0)
    tail = torch.cat((torch.zeros_like(indices[..., :1]), drop.int().cumsum(-1, dtype=torch.int32)), -1)
    tagged = torch.where((tail != 0) & (indices >= 0), indices.bitwise_or(CUTOFF_BIT), indices)
    _, order = indices.masked_fill(indices < 0, CUTOFF_BIT).sort(-1)
    return tagged.gather(-1, order)


@lru_cache(maxsize=1)
def _load_ordered_qli_v2_ops():
    root = os.environ.get("KV_ORDERED_QLI_ROOT")
    if root:
        py_dir = str(Path(root) / "python")
        if py_dir not in sys.path:
            sys.path.insert(0, py_dir)
    mod = import_module("cann_ops_transformer_gptv2ordered.ops.attention.quant_lightning_indexer_v2_ordered")
    return mod.quant_lightning_indexer_v2_ordered_metadata, mod.quant_lightning_indexer_v2_ordered


@lru_cache(maxsize=2)
def _ensure_bf16_ordered_ops(use_s2: bool) -> None:
    # torch.ops creates namespaces on demand, even before the library is loaded.
    if use_s2:
        if not (hasattr(torch.ops.bf_ordered_s2, "metadata") and hasattr(torch.ops.bf_ordered_s2, "ordered")):
            so_path = os.environ.get("KV_BF_S2_SO")
            if not so_path:
                raise RuntimeError(
                    "Ordered BF16 S2 indexer requires torch.ops.bf_ordered_s2 or KV_BF_S2_SO to be set."
                )
            torch.ops.load_library(so_path)
    else:
        if not hasattr(torch.ops.bf16_ordered_indexer, "select_dual"):
            so_path = os.environ.get("KV_BF_ORDERED_SO")
            if not so_path:
                raise RuntimeError(
                    "Ordered BF16 indexer requires torch.ops.bf16_ordered_indexer or KV_BF_ORDERED_SO to be set."
                )
            torch.ops.load_library(so_path)


def is_ordered_indexer_enabled() -> bool:
    """Return True when ordered indexer is enabled in SparseKVOffloadConfig."""
    try:
        cfg = get_ascend_config().sparse_kv_offload_config
    except Exception:
        return False
    return bool(getattr(cfg, "enabled", False) and getattr(cfg, "use_ordered_indexer", False))


def should_use_ordered_indexer(topk: int) -> tuple[bool, int, int, bool]:
    """Check whether current runtime config supports ordered indexer dispatch.

    Returns ``(eligible, decode_width, max_model_len, use_bf16_s2)``.
    """
    if topk != ORDERED_INDEXER_TOPK or not is_ordered_indexer_enabled():
        return False, 1, 0, False
    # Eager forward runs outside vLLM's initialization-time config context.
    echo = get_active_echo_decode()
    if echo is None:
        return False, 1, 0, False
    manager = echo.manager
    cfg = manager.sparse_kv_offload_config
    parallel = manager.vllm_config.parallel_config
    if (
        getattr(parallel, "tensor_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
    ):
        return False, 1, 0, False
    max_seq = int(manager.max_model_len)
    if max_seq >= CUTOFF_BIT:
        return False, 1, max_seq, False
    width = manager.decode_width
    env_s2 = os.environ.get("KV_BF_ORDERED_S2")
    if env_s2 is not None:
        use_bf16_s2 = env_s2 == "1"
    else:
        use_bf16_s2 = bool(getattr(cfg, "use_bf16_ordered_s2", True))
    return True, width, max_seq, use_bf16_s2


def select_ordered_indexer(
    q_li: torch.Tensor,
    q_li_scale: torch.Tensor | None,
    q_li_shape_ori: tuple[Any, ...] | None,
    weights: torch.Tensor,
    kv_cache: tuple,
    indexer_k_cache_idx: int,
    indexer_scale_cache_idx: int,
    attn_metadata: Any,
    actual_seq_lengths_query: torch.Tensor,
    actual_seq_lengths_key: torch.Tensor,
    enable_sparse_li_c8: bool,
    *,
    width: int,
    max_model_len: int,
    use_bf16_s2: bool,
    native_fallback: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """Dispatch mixed-precision ordered indexer for A5 Echo decode.

    - Pure prefill: runs ``native_fallback()`` unchanged.
    - Mixed prefill+decode: runs ``native_fallback()`` and applies
      ``encode_native`` to the decode slice.
    - Pure decode: runs C8 ordered QLI V2 + ``tag_cutoff`` on C8 layers, or
      BF16 ordered (S2 or row-dual) on BF16 layers.
    """
    num_decode_tokens = int(getattr(attn_metadata, "num_decode_tokens", 0) or 0)
    num_actual_tokens = int(getattr(attn_metadata, "num_actual_tokens", 0) or 0)

    if num_decode_tokens == 0 or num_decode_tokens < num_actual_tokens:
        indices = native_fallback()
        if num_decode_tokens > 0:
            return torch.cat((encode_native(indices[:num_decode_tokens]), indices[num_decode_tokens:]), dim=0)
        return indices

    num_reqs = actual_seq_lengths_key.numel()
    block_table = attn_metadata.block_table[:num_reqs]

    q_prefix_cache = getattr(attn_metadata, "_ordered_q_prefix_cache", None)
    q_prefix_key = (int(actual_seq_lengths_query.data_ptr()), int(actual_seq_lengths_query.numel()))
    if q_prefix_cache is not None and q_prefix_cache[0] == q_prefix_key:
        cached_q_prefix = q_prefix_cache[1]
    else:
        cached_q_prefix = torch.cat((actual_seq_lengths_query.new_zeros(1), actual_seq_lengths_query))
        attn_metadata._ordered_q_prefix_cache = (q_prefix_key, cached_q_prefix)

    if not enable_sparse_li_c8 or q_li_scale is None:
        query = q_li.view(q_li_shape_ori) if (enable_sparse_li_c8 and q_li_shape_ori is not None) else q_li
        _ensure_bf16_ordered_ops(use_bf16_s2)
        if use_bf16_s2:
            prefix = cached_q_prefix
            op = torch.ops.bf_ordered_s2
            state = op.metadata(prefix, actual_seq_lengths_key, query.size(1), width, max_model_len)
            return op.ordered(
                query,
                kv_cache[indexer_k_cache_idx],
                weights.float(),
                prefix,
                actual_seq_lengths_key,
                block_table,
                state,
                width,
            )
        return torch.ops.bf16_ordered_indexer.select_dual(
            query,
            kv_cache[indexer_k_cache_idx],
            weights,
            actual_seq_lengths_query,
            actual_seq_lengths_key,
            block_table,
        )

    if q_li_shape_ori is None:
        raise RuntimeError("Ordered QLI V2 requires q_li_shape_ori with FP8 key and FP32 scale cache planes")
    query = q_li.view(q_li_shape_ori)
    key = kv_cache[indexer_k_cache_idx]
    if query.dtype != torch.float8_e4m3fn or key.dtype != torch.float8_e4m3fn:
        raise TypeError("Ordered QLI V2 requires FP8 E4M3 query and key")

    metadata_op, compute_op = _load_ordered_qli_v2_ops()
    q_prefix = cached_q_prefix
    lengths = dict(cu_seqlens_q=q_prefix, seqused_k=actual_seq_lengths_key)
    layout = dict(layout_q="TND", layout_k="PA_BBND", mask_mode=3, cmp_ratio=1, max_seqlen_q=width)
    state = metadata_op(
        query.size(1),
        key.size(2),
        query.size(2),
        ORDERED_INDEXER_TOPK,
        1,
        batch_size=num_reqs,
        max_seqlen_k=max_model_len,
        **lengths,
        **layout,
    )
    indices, scores = compute_op(
        query,
        key,
        weights.float().contiguous(),
        q_li_scale.view(q_li_shape_ori[:-1]),
        kv_cache[indexer_scale_cache_idx].squeeze(2),
        ORDERED_INDEXER_TOPK,
        1,
        return_value=1,
        metadata=state,
        block_table=block_table,
        **lengths,
        **layout,
    )
    logger.debug_once("Ordered QLI V2 FP8 + BF16 ordered decode active with CUTOFF_BIT order preservation.")
    return tag_cutoff(indices, scores)
