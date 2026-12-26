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

import vllm.v1.engine.core as _engine_core_mod
from vllm.v1.engine.core import EngineCore, EngineCoreProc

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceDPEngineCoreProc, _balance_scheduling_enabled
from vllm_ascend.patch.platform.patch_dyntra_lb_core import DyntraLBDPEngineCoreProc, _get_dyntra_lb_config
from vllm_ascend.patch.platform.patch_dyntra_lb_core import _print_rank_0 as dyntra_print_rank_0

_PATCHED = False

_OriginalRunEngineCore = EngineCoreProc.run_engine_core
_OriginalPreprocessAddRequest = EngineCore.preprocess_add_request


def _validate_connector_inbound_request(connector, request, _visited: set[int] | None = None) -> None:
    """Invoke inbound transfer validation on a connector or its nested composite children."""
    if connector is None:
        return
    visited = _visited if _visited is not None else set()
    if id(connector) in visited:
        return
    visited.add(id(connector))
    validate_inbound = getattr(connector, "validate_inbound_kv_transfer_request", None)
    if callable(validate_inbound):
        validate_inbound(request)
        return
    for child in getattr(connector, "_connectors", None) or ():
        _validate_connector_inbound_request(child, request, visited)


# Future plan / Exit guard: remove this wrapper once upstream
# EngineCore.preprocess_add_request invokes scheduler/connector request
# validation hooks natively on both pinned vLLM baselines.
def _preprocess_add_request_patch(self, request, *args, **kwargs):
    # Execute upstream preprocessing first so mm_receiver_cache stays synchronized
    # with the frontend sender cache even when Ascend request validation rejects it.
    result = _OriginalPreprocessAddRequest(self, request, *args, **kwargs)
    scheduler = getattr(self, "scheduler", None)
    if scheduler is not None:
        validate_request = getattr(scheduler, "validate_add_request", None)
        if callable(validate_request):
            validate_request(request)
        get_kv_connector = getattr(scheduler, "get_kv_connector", None)
        connector = get_kv_connector() if callable(get_kv_connector) else None
        _validate_connector_inbound_request(connector, request)
    return result


def _patch_dp_engine_core_proc(vllm_config, dp_rank: int):
    dyntra_lb_config = _get_dyntra_lb_config(vllm_config)
    if dyntra_lb_config.enabled:
        dyntra_print_rank_0(
            "Enable DyntraLB DP load balancing.",
            dp_rank,
            dyntra_lb_config.enable_diagnostics,
        )
        _engine_core_mod.DPEngineCoreProc = DyntraLBDPEngineCoreProc
    elif _balance_scheduling_enabled(vllm_config):
        _engine_core_mod.DPEngineCoreProc = BalanceDPEngineCoreProc


def _run_engine_core_patch_func(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
    vllm_config = kwargs.get("vllm_config")
    init_ascend_config(vllm_config)

    if getattr(getattr(vllm_config, "parallel_config", None), "enable_fault_tolerance", False):
        from vllm_ascend.patch.platform.patch_engine_core_sentinel import AscendEngineCoreSentinel

        _engine_core_mod.EngineCoreSentinel = AscendEngineCoreSentinel
    _patch_dp_engine_core_proc(vllm_config, dp_rank)

    return _OriginalRunEngineCore(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    # Patch EngineCoreProc.run_engine_core and EngineCore.preprocess_add_request
    # And in _run_engine_core_patch_func:
    # 1. Patch EngineCore.__init__ by _apply_profiling_patches
    # 2. Patch class DPEngineCoreProc by _patch_dp_engine_core_proc
    EngineCoreProc.run_engine_core = staticmethod(_run_engine_core_patch_func)
    EngineCore.preprocess_add_request = _preprocess_add_request_patch


_apply_patch()
