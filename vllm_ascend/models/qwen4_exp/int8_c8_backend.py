# SPDX-License-Identifier: Apache-2.0
"""A2/A3 INT8 C8 backend entry points and TODO placeholders for Qwen3.8 QSA.

In the unified 3-layer C8 architecture:
- Format contracts (`QSAInt8C8Spec`, `QSAStaticInt8VParameters`,
  `qsa_int8_c8_indexer_cache_views`) and hybrid slab layout (`cache_config.py`)
  are already wired into the common QSA framework and Mooncake P/D transfer.
- Hardware capability flags (`LIGHTNING_INDEXER_V2_PAGED_KEY_OFFSETS` for A2,
  `INT8_QLI_V2_REQUEST_BATCHED_DECODE` for A3) and `GBSAQuantMode.INT8_QK_DYNAMIC_V_STATIC`
  are registered in `hardware_profile.py` / `ops/gbsa.py`.
- The A2/A3-specific Triton kernels and CANN INT8 operator invocations below
  are stubbed with explicit TODOs to be filled in follow-up PRs (referencing
  #22278 and #23497).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from .attention_dispatch import QSARequestPlan

INT8_C8_PROBABILITY_QUANT_SCALE = 127.0


def int8_c8_prefill_kv_length(
    request_plan: QSARequestPlan | None,
    tokens: int,
    lengths_cpu: torch.Tensor | None,
) -> int | None:
    """Return grouped KV upper bound for A2/A3 short prefill chunks, or None."""
    del request_plan, tokens, lengths_cpu
    # TODO(A2/A3): Port short-prefill chunk grouping heuristic (512 <= tokens <= kv <= 10K)
    # from #22278 / #23497 once A2/A3 INT8 GBSA prefill benchmarks are finalized.
    return None


def store_qsa_int8_c8_kv_rows(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Quantize and store dynamic INT8 K (with FP32 scale) and static per-channel INT8 V."""
    del key_cache, value_cache, key_scales, slot_mapping, key, value, v_scale
    # TODO(A2/A3): Fill fused Triton cache-store kernel (`_store_c8_kv_rows` /
    # `_store_c8_rows` in `ops/triton/qwen4_exp/c8.py`, see #22278 & #23497) for
    # strided 128-token INT8 K/V + FP32 K-scale pages.
    raise NotImplementedError("TODO(A2/A3): INT8 C8 KV cache store kernel is pending implementation.")


def store_qsa_int8_c8_indexer_rows(
    compressed_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    normalized_keys: torch.Tensor,
) -> None:
    """Quantize and store compressed indexer keys + FP16 scales into an INT8 page."""
    del compressed_cache, slot_mapping, normalized_keys
    # TODO(A2/A3): Fill INT8 compressed-key quantization + store kernel (and
    # optional fused `_compress_qsa_groups_kernel(FUSE_C8_STORE=True)`, see #23497).
    raise NotImplementedError("TODO(A2/A3): INT8 C8 indexer key store kernel is pending implementation.")


def qsa_int8_c8_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    v_scale: torch.Tensor,
    p_scale: torch.Tensor,
    *,
    key_scales: torch.Tensor,
    prefill_kv_length: int | None = None,
    prepared_metadata: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    max_query_len: int | None = None,
    saved_row_lengths: bool = False,
    used_q: torch.Tensor | None = None,
    has_visible: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute A2/A3 native INT8 GBSA (`GBSAQuantMode.INT8_QK_DYNAMIC_V_STATIC`, mode 7)."""
    del (
        query,
        key_cache,
        value_cache,
        compact_indices,
        block_table,
        token_to_req,
        logical_positions,
        seq_lens,
        output,
        v_scale,
        p_scale,
        key_scales,
        prefill_kv_length,
        prepared_metadata,
        query_start_loc,
        max_query_len,
        saved_row_lengths,
        used_q,
        has_visible,
    )
    # TODO(A2/A3): Fill fused INT8 query quantization (`quantize_qsa_query`) and
    # `generic_block_sparse_attention` dispatch with `quant_mode=7`, `p_quant_scale`,
    # and A2 vs A3 hardware-capability handling (see #22278 & #23497).
    raise NotImplementedError("TODO(A2/A3): Native INT8 C8 GBSA attention backend is pending implementation.")


def prepare_int8_qli_schedule(
    layer: Any,
    metadata: Any,
    *,
    full_graph: bool,
    prepared_this_step: dict[tuple[object, ...], Any],
    persist_metadata: Callable[[tuple[object, ...], torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Pre-build A2/A3 INT8 QuantLightningIndexerV2 metadata outside captured forward."""
    del layer, metadata, full_graph, prepared_this_step, persist_metadata
    # TODO(A3): Pre-generate `torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata`
    # (`quant_mode=2`, 32/64 padded query heads) and persist `qsa_c8_qli_inputs`
    # (`(cu_q, seq_k, res_k)`) via `persist_metadata` when
    # `HardwareCapability.INT8_QLI_V2_REQUEST_BATCHED_DECODE` is supported;
    # A2 falls back to flattened per-row TND metadata (`mask_mode=0`).
    return


__all__ = [
    "INT8_C8_PROBABILITY_QUANT_SCALE",
    "int8_c8_prefill_kv_length",
    "prepare_int8_qli_schedule",
    "qsa_int8_c8_attention",
    "store_qsa_int8_c8_indexer_rows",
    "store_qsa_int8_c8_kv_rows",
]
