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
    load_sparse_mla()
