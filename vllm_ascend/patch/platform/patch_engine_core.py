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
from vllm.v1.engine.core import EngineCoreProc

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceDPEngineCoreProc, _balance_scheduling_enabled
from vllm_ascend.patch.platform.patch_dyntra_lb_core import DyntraLBDPEngineCoreProc, _get_dyntra_lb_config
from vllm_ascend.patch.platform.patch_dyntra_lb_core import _print_rank_0 as dyntra_print_rank_0
from vllm_ascend.utils import vllm_version_is

_PATCHED = False

_OriginalRunEngineCore = EngineCoreProc.run_engine_core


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


def _plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
    from vllm.v1.core.kv_cache_planning import plan_kv_cache

    from vllm_ascend.models.qwen4_exp.cache_config import is_qsa_hisparse_enabled
    from vllm_ascend.patch.platform.patch_kv_cache_owner_map import attach_group_owner_stages

    scheduler, workers = plan_kv_cache(vllm_config, layer_configs, available_memory, global_kv_cache_groups)
    scheduler.pp_group_owner_stages = attach_group_owner_stages(workers, vllm_config.parallel_config)
    # Core now builds a separate, tensor-free scheduler config. Only the
    # worker builder sees the transfer role and physical reuse allocation.
    if not is_qsa_hisparse_enabled(vllm_config):
        scheduler.kv_transfer_config = workers[0].kv_transfer_config
        if vllm_config.speculative_config is not None and vllm_config.speculative_config.method == "dspark":
            # The builder annotates ownership before PP projection.
            scheduler.dspark_context_group_ids = workers[0].dspark_context_group_ids
            scheduler.dspark_draft_only_group_ids = workers[0].dspark_draft_only_group_ids
    return scheduler, workers


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    if not vllm_version_is("0.35.0"):
        _engine_core_mod.plan_kv_cache = _plan_kv_cache

    # Patch EngineCoreProc.run_engine_core
    # And in _run_engine_core_patch_func:
    # 1. Patch EngineCore.__init__ by _apply_profiling_patches
    # 2. Patch class DPEngineCoreProc by _patch_dp_engine_core_proc
    EngineCoreProc.run_engine_core = staticmethod(_run_engine_core_patch_func)


_apply_patch()
