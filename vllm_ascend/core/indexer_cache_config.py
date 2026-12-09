# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in page-major layout and transfer view for native C8 indexer caches."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from pydantic import StrictBool

from vllm_ascend.config_utils import config
from vllm_ascend.core.selected_kv_config import _extract_layerwise_store_config

INDEXER_PAGE_MAJOR_NAMESPACE_SUFFIX = "@indexer-page-major-v1"


@config
class IndexerCacheConfig:
    page_major: StrictBool = False

    @classmethod
    def from_vllm_config(cls, vllm_config: Any) -> IndexerCacheConfig:
        additional = getattr(vllm_config, "additional_config", None)
        if not isinstance(additional, Mapping):
            return cls()
        raw = additional.get("indexer_cache_config")
        if raw is None:
            return cls()
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError("indexer_cache_config must be a mapping")
        return cls(**raw)

    def validate_deployment(self, vllm_config: Any, ascend_config: Any = None) -> None:
        if not self.page_major:
            return
        g = getattr
        ac = g(vllm_config, "attention_config", None)
        cc = g(vllm_config, "cache_config", None)
        mc = g(vllm_config, "model_config", None)
        pc = g(vllm_config, "parallel_config", None)
        role, ex = _extract_layerwise_store_config(g(vllm_config, "kv_transfer_config", None))
        backend = str(ex.get("backend", "")).strip().lower() if ex is not None else ""
        sb = ex.get("layerwise_num_shared_buffers") if ex is not None else None
        pf = ex.get("layerwise_prefetch_layers") if ex is not None else None
        sb_ok = sb is None or (type(sb) is int and sb >= 1)
        pf_ok = pf is None or (type(pf) is int and pf >= 1)
        role_ok = role == "kv_producer" if sb is not None else role in ("kv_producer", "kv_both", "kv_consumer")
        if not (
            ex is not None
            and backend == "memcache"
            and ex.get("use_layerwise") is True
            and ex.get("load_async", False) is False
            and sb_ok
            and pf_ok
            and role_ok
        ):
            raise ValueError(
                "indexer_cache_config.page_major requires synchronous GVA MemCache layerwise AscendStore "
                "(backend='memcache', use_layerwise=True, load_async=False)"
            )
        local_tp = g(pc, "tensor_parallel_size", 1)
        tp_mismatch = bool(ex.get("tp_mismatch", False)) or any(
            ex.get(k) not in (None, local_tp) for k in ("prefill_tp_size", "decode_tp_size")
        )
        cp_mismatch = any(
            ex.get(k) not in (None, 1)
            for k in ("prefill_dcp_size", "decode_dcp_size", "prefill_pcp_size", "decode_pcp_size")
        )
        if ex.get("save_decode_cache", False) or tp_mismatch or cp_mismatch:
            raise ValueError("indexer_cache_config.page_major does not support decode-cache saves or TP/CP mismatch")
        if not (
            pc is not None
            and g(pc, "pipeline_parallel_size", 0) == 1
            and g(pc, "prefill_context_parallel_size", 0) == 1
            and g(pc, "decode_context_parallel_size", 0) == 1
            and not g(pc, "enable_dbo", False)
        ):
            raise ValueError("indexer_cache_config.page_major requires PP=1, PCP=1, DCP=1, and enable_dbo=False")
        asc_ok = ascend_config is None or (
            not g(ascend_config, "enable_kv_nz", False)
            and g(g(ascend_config, "kvpp_config", None), "size", 1) == 1
            and not g(g(ascend_config, "sparse_kv_offload_config", None), "enabled", False)
            and not g(g(ascend_config, "xlite_graph_config", None), "enabled", False)
        )
        if not (
            asc_ok
            and g(ac, "hisparse_config", None) is None
            and g(vllm_config, "speculative_config", None) is None
            and g(mc, "enforce_eager", False) is True
            and not g(mc, "enable_sleep_mode", False)
        ):
            raise ValueError(
                "indexer_cache_config.page_major requires enforce_eager=True, enable_sleep_mode=False, "
                "and no speculative/KVPP/HiSparse/offload/NZ/Xlite options"
            )
        block_size = g(cc, "block_size", None)
        if block_size is not None and g(cc, "user_specified_block_size", False) and block_size != 128:
            raise ValueError(f"indexer_cache_config.page_major requires block_size=128, got {block_size!r}")
        model_type = g(g(mc, "hf_text_config", None), "model_type", None)
        if model_type != "glm_moe_dsa" or g(ac, "indexer_kv_dtype", None) != "int8":
            raise ValueError("indexer_cache_config.page_major currently requires GLM DSA with indexer_kv_dtype='int8'")
        from vllm.triton_utils import HAS_TRITON

        if not HAS_TRITON:
            raise ValueError("indexer_cache_config.page_major requires Triton for stride-aware cache writes")
        if hasattr(torch, "npu") and torch.npu.is_available() is True:
            from vllm_ascend.device.device_config import get_ascend_device_type
            from vllm_ascend.device.hardware import AscendDeviceType

            if get_ascend_device_type() != AscendDeviceType.A3:
                raise ValueError("indexer_cache_config.page_major currently requires an Atlas A3 build")


def indexer_page_major_enabled(ascend_config: Any = None) -> bool:
    if ascend_config is None:
        from vllm_ascend.ascend_config import get_ascend_config

        try:
            ascend_config = get_ascend_config()
        except RuntimeError:
            return False
    return getattr(getattr(ascend_config, "indexer_cache_config", None), "page_major", False) is True


def indexer_pool_model_name(vllm_config: Any) -> str:
    model = vllm_config.model_config.model
    if IndexerCacheConfig.from_vllm_config(vllm_config).page_major:
        return f"{model.rstrip('/').split('/')[-1]}{INDEXER_PAGE_MAJOR_NAMESPACE_SUFFIX}"
    return model.split("/")[-1]


def validate_page_major_indexer_spec(spec: Any) -> None:
    if (
        getattr(spec, "block_size", None) != 128
        or not getattr(spec, "cache_sparse_li_c8", False)
        or not getattr(spec, "scale_dim", 0)
        or getattr(spec, "dtype", None) != torch.int8
        or getattr(spec, "scale_dtype", None) != torch.float16
    ):
        raise ValueError("Page-major indexer currently requires block_size=128 and INT8/FP16 C8 indexer layers")


def indexer_page_transfer_view(caches: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return a single contiguous byte transfer view over [whole-page K | whole-page Scale]."""
    if len(caches) != 2:
        raise ValueError("Page-major C8 indexer requires K and scale views")
    key, scale = caches
    if (
        key.dtype != torch.int8
        or scale.dtype != torch.float16
        or key.ndim != 4
        or key.shape[2:] != (1, 128)
        or scale.shape != (*key.shape[:2], 1, 1)
        or key.shape[0] <= 0
        or key.shape[1] <= 0
        or key.untyped_storage().data_ptr() != scale.untyped_storage().data_ptr()
    ):
        raise ValueError("Unsupported page-major C8 indexer geometry")
    page_bytes = key[0].numel() + scale[0].numel() * scale.element_size()
    if (
        not key[0].is_contiguous()
        or not scale[0].is_contiguous()
        or key.stride(0) != page_bytes
        or scale.stride(0) * scale.element_size() != page_bytes
        or scale.data_ptr() - key.data_ptr() != key[0].numel()
    ):
        raise ValueError("C8 indexer views must contain adjacent whole-page K and scale sections")
    if key.storage_offset() + key.shape[0] * page_bytes > key.untyped_storage().nbytes():
        raise ValueError("Page-major C8 indexer exceeds its backing storage")
    from vllm_ascend.attention.utils import combine_cache_components

    return combine_cache_components(key, scale).squeeze(2).view(torch.uint8)
