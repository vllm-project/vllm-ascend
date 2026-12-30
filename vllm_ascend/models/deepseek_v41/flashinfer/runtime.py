# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check the optional FlashInfer-Ascend ABI before allocating packed KV pages."""

from collections.abc import Callable
from functools import cache
from importlib import import_module
from inspect import signature

from vllm.config import VllmConfig

from ..cache_config import uses_a5_packed_cache

MAX_QUERY_ROWS = 16384


@cache
def load_sparse_mla() -> Callable:
    try:
        op = import_module("flashinfer.deepseek_v4_1").mixed_quant_sparse_flash_mla
        abi = signature(op)
        abi.bind(
            *([None] * 14),
            ori_topk_length=None,
            cmp_ratio=1,
            ori_mask_mode=4,
            cmp_mask_mode=0,
            ori_win_left=127,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            softmax_scale=1.0,
            backend="catlass_dsl",
            return_softmax_lse=False,
        )
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "FLASHINFER_MLA_SPARSE_DSV41 requires a compatible flashinfer-ascend-a5 wheel with "
            "flashinfer.deepseek_v4_1.mixed_quant_sparse_flash_mla and ori_topk_length support"
        ) from exc
    return op


def _max_capture_rows(config: VllmConfig) -> int:
    compilation = config.compilation_config
    if compilation is None or not compilation.cudagraph_mode or config.model_config.enforce_eager:
        return 0
    # The legacy token grid also covers draft and unused prefill buckets.
    # For split grids use the same reachable shapes as the V2 graph manager.
    sizes = getattr(compilation, "decode_cudagraph_capture_request_sizes", None)
    if sizes is None:
        return max(compilation.cudagraph_capture_sizes or (), default=compilation.max_cudagraph_capture_size or 0)

    from vllm.config.compilation import (
        CUDAGraphMode,
        decode_cudagraph_capture_max_tokens,
        decode_cudagraph_capture_shapes,
    )

    mode = compilation.cudagraph_mode
    rows = 0
    # V4.1 reports UNIFORM_BATCH. vLLM later resolves mixed FULL to
    # FULL_AND_PIECEWISE when attention is split and FULL_DECODE_ONLY otherwise.
    if mode.has_piecewise_cudagraphs() or (
        mode == CUDAGraphMode.FULL and compilation.splitting_ops_contain_attention()
    ):
        limit = config.scheduler_config.max_num_seqs * config.model_config.max_model_len
        rows = max((n for n in compilation.prefill_cudagraph_capture_token_sizes or () if n <= limit), default=0)
    if mode.has_full_cudagraphs():
        spec = config.speculative_config
        width = config.uniform_decode_query_len
        query_lens = {}
        if getattr(spec, "enable_adaptive_verification", False):
            rows = max(rows, max(config.get_varlen_decode_cudagraph_token_sizes(width), default=0))
        else:
            query_lens = config.get_decode_cudagraph_query_lens(width)
        # DSpark captures a separate uniform draft grid, including when
        # target verification uses variable query lengths.
        if spec and spec.method == "dspark" and not spec.enforce_eager and not spec.prefill_context_kv_only:
            query_lens[spec.speculator_config.num_query_tokens] = config.scheduler_config.max_num_seqs
        shapes = decode_cudagraph_capture_shapes(sizes, query_lens, decode_cudagraph_capture_max_tokens(compilation))
        rows = max(rows, max((n * q for n, q in shapes), default=0))
    return rows


def validate_flashinfer_config(config: VllmConfig) -> None:
    if not uses_a5_packed_cache():
        raise ValueError("FLASHINFER_MLA_SPARSE_DSV41 requires Ascend 950 packed KV caches")
    parallel = config.parallel_config
    # The CP gather and PP transport paths still assume BF16-scale packed rows.
    if (
        parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
    ):
        raise ValueError("FLASHINFER_MLA_SPARSE_DSV41 currently requires PCP=DCP=PP=1")
    # The Mooncake pull worker checks per-layer block lengths before transfer.
    transfer = config.kv_transfer_config
    if transfer is not None:
        extra = getattr(transfer, "kv_connector_extra_config", None) or {}
        # An external module takes precedence over the registered connector.
        if (
            getattr(transfer, "kv_connector", None) != "MooncakeConnectorV2"
            or getattr(transfer, "kv_connector_module_path", None) is not None
            or extra.get("use_layerwise", False)
        ):
            raise ValueError("FLASHINFER_MLA_SPARSE_DSV41 requires local KV or built-in pull-mode MooncakeConnectorV2")
    rows = _max_capture_rows(config)
    if rows > MAX_QUERY_ROWS:
        raise ValueError(f"FlashInfer sparse MLA supports up to {MAX_QUERY_ROWS} query rows per graph, got {rows}")
    load_sparse_mla()
