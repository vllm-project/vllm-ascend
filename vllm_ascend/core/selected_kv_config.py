# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration and deployment validation for model-decoupled selected Main-KV prefill."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

from pydantic import StrictBool, StrictFloat, StrictInt, model_validator

from vllm_ascend.config_utils import config

SELECTED_KV_MAX_BATCHED_TOKENS = 65536
SELECTED_KV_MAX_REQUESTS = 256
SELECTED_KV_DEFAULT_MIN_HISTORY_TOKENS = 32768
SELECTED_KV_MAX_HISTORY_TOKENS = 1048576
SELECTED_KV_DEFAULT_MAX_QUERY_RATIO = 0.015
_STORE_CONNECTORS = ("AscendStoreConnector", "MooncakeConnectorStoreV1")


def valid_selected_kv_max_query_ratio(val: Any) -> bool:
    return type(val) in (int, float) and 0 <= val <= 1 and math.isfinite(val)


def valid_selected_kv_min_history_tokens(val: Any) -> bool:
    return type(val) is int and 0 <= val <= SELECTED_KV_MAX_HISTORY_TOKENS


def _extract_layerwise_store_config(kv_transfer_config: Any) -> tuple[str | None, dict[str, Any] | None]:
    if kv_transfer_config is None:
        return None, None
    connector = getattr(kv_transfer_config, "kv_connector", None)
    extra = getattr(kv_transfer_config, "kv_connector_extra_config", None)
    if not isinstance(extra, dict):
        return None, None
    role = getattr(kv_transfer_config, "kv_role", None)
    if connector in _STORE_CONNECTORS:
        return role, extra
    if connector == "MultiConnector":
        children = extra.get("connectors")
        if (
            isinstance(children, (list, tuple))
            and len(children) == 1
            and isinstance(c0 := children[0], dict)
            and c0.get("kv_connector") in _STORE_CONNECTORS
            and isinstance(child_extra := c0.get("kv_connector_extra_config"), dict)
        ):
            return c0.get("kv_role", role), child_extra
    return None, None


@config
@dataclasses.dataclass
class SelectedKVConfig:
    """Configuration for opt-in selected Main-KV prefill on GVA layerwise AscendStore."""

    max_query_ratio: StrictFloat | StrictInt | None = None
    min_history_tokens: StrictInt | None = None
    enabled: StrictBool | None = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_input(cls, v: Any) -> Any:
        return {} if v is None else {"max_query_ratio": v} if type(v) in (int, float) else v

    @model_validator(mode="after")
    def _normalize(self) -> SelectedKVConfig:
        has_mr, has_mh = self.max_query_ratio is not None, self.min_history_tokens is not None
        if has_mr and (not valid_selected_kv_max_query_ratio(self.max_query_ratio) or self.enabled is False):
            raise ValueError("selected_kv_config max_query_ratio must be in [0, 1] without enabled=False")
        if has_mh and (not valid_selected_kv_min_history_tokens(self.min_history_tokens) or self.enabled is False):
            raise ValueError("selected_kv_config min_history_tokens must be in [0, 1048576] without enabled=False")
        if self.enabled is True or has_mr or has_mh:
            self.enabled = True
            mr = SELECTED_KV_DEFAULT_MAX_QUERY_RATIO if self.max_query_ratio is None else self.max_query_ratio
            mh = SELECTED_KV_DEFAULT_MIN_HISTORY_TOKENS if self.min_history_tokens is None else self.min_history_tokens
            self.max_query_ratio, self.min_history_tokens = float(mr), int(mh)
        else:
            self.enabled = False
        return self

    def validate_deployment(self, vllm_config: Any, ascend_config: Any = None) -> None:
        if not self.enabled:
            return
        g = getattr
        ac = g(vllm_config, "attention_config", None)
        cc = g(vllm_config, "cache_config", None)
        mc = g(vllm_config, "model_config", None)
        pc = g(vllm_config, "parallel_config", None)
        sc = g(vllm_config, "scheduler_config", None)
        role, ex = _extract_layerwise_store_config(g(vllm_config, "kv_transfer_config", None))
        backend = str(ex.get("backend", "")).strip().lower() if ex is not None else ""
        sb = ex.get("layerwise_num_shared_buffers") if ex is not None else None
        pf = ex.get("layerwise_prefetch_layers") if ex is not None else None
        sb_ok = sb is None or (type(sb) is int and sb >= 1)
        pf_ok = pf is None or (type(pf) is int and pf >= 1)
        role_ok = role == "kv_producer" if sb is not None else role in ("kv_producer", "kv_both", "kv_consumer")
        st_ok = (
            ex is not None
            and backend == "memcache"
            and ex.get("use_layerwise") is True
            and ex.get("load_async", False) is False
            and sb_ok
            and pf_ok
            and role_ok
        )
        par_ok = (
            pc is not None
            and g(pc, "pipeline_parallel_size", 0) == 1
            and g(pc, "prefill_context_parallel_size", 0) == 1
            and g(pc, "decode_context_parallel_size", 0) == 1
            and not g(pc, "enable_dbo", False)
        )
        qt, ms = g(sc, "max_num_batched_tokens", 0), g(sc, "max_num_seqs", 0)
        sch_ok = (
            type(qt) is int
            and type(ms) is int
            and 0 < qt <= SELECTED_KV_MAX_BATCHED_TOKENS
            and ms > 0
            and min(ms, qt) <= SELECTED_KV_MAX_REQUESTS
        )
        cache_dt = str(g(cc, "cache_dtype", "auto") or "auto").lower()
        dt_ok = cache_dt in ("auto", "bfloat16", "bf16", "float16", "fp16", "int8", "fp8", "fp8_e4m3")
        asc_ok = ascend_config is None or (
            not g(ascend_config, "enable_kv_nz", False)
            and g(g(ascend_config, "kvpp_config", None), "size", 1) == 1
            and not g(g(ascend_config, "sparse_kv_offload_config", None), "enabled", False)
            and not g(g(ascend_config, "xlite_graph_config", None), "enabled", False)
        )
        if not st_ok:
            raise ValueError(
                "selected_kv_config requires synchronous GVA MemCache layerwise AscendStore "
                "(backend='memcache', use_layerwise=True, load_async=False)"
            )
        if not par_ok:
            raise ValueError("selected_kv_config requires PP=1, PCP=1, DCP=1, and enable_dbo=False")
        if not sch_ok:
            raise ValueError(
                f"selected_kv_config requires 0 < max_num_batched_tokens <= {SELECTED_KV_MAX_BATCHED_TOKENS}, "
                f"max_num_seqs > 0, and min(max_num_seqs, max_num_batched_tokens) <= {SELECTED_KV_MAX_REQUESTS}"
            )
        if not dt_ok:
            raise ValueError(f"selected_kv_config does not support cache_dtype={cache_dt!r}")
        if not (
            asc_ok
            and g(ac, "hisparse_config", None) is None
            and g(vllm_config, "speculative_config", None) is None
            and g(mc, "enforce_eager", False) is True
            and not g(mc, "enable_sleep_mode", False)
        ):
            raise ValueError(
                "selected_kv_config requires enforce_eager=True, enable_sleep_mode=False, "
                "and no speculative/KVPP/HiSparse/offload/NZ/Xlite options"
            )
        import torch

        if hasattr(torch, "npu") and torch.npu.is_available() is True:
            from vllm_ascend.device.device_config import get_ascend_device_type
            from vllm_ascend.device.hardware import AscendDeviceType

            if get_ascend_device_type() != AscendDeviceType.A3:
                raise ValueError("selected_kv_config currently requires an Atlas A3 build")


def selected_kv_enabled(ascend_config: Any = None) -> bool:
    return getattr(getattr(ascend_config, "selected_kv_config", None), "enabled", False) is True
