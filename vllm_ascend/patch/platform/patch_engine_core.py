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

_PATCHED = False

_OriginalRunEngineCore = EngineCoreProc.run_engine_core
_original_scheduler_config = _engine_core_mod.generate_scheduler_kv_cache_config


def _scheduler_config_with_pp_owners(kv_cache_configs):
    """Keep worker membership lost when Core copies the first worker's config."""
    cfg = _original_scheduler_config(kv_cache_configs)
    if getattr(cfg, "layerwise_cp_identity", None) is not None:
        # Remove this adapter when Core exposes projected ownership to connectors.
        if any(worker.layerwise_cp_identity != cfg.layerwise_cp_identity for worker in kv_cache_configs):
            raise ValueError("Layerwise workers disagree on cache layout")
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import get_sharded_mamba_group_ids

        # PP0 may have no layers for a state group owned by a later stage.
        cfg.layerwise_pcp_sharded_group_ids = {
            group_id for worker in kv_cache_configs for group_id in get_sharded_mamba_group_ids(worker)
        }
        cfg.worker_group_presence = tuple(
            tuple(bool(group.layer_names) for group in worker.kv_cache_groups) for worker in kv_cache_configs
        )
    return cfg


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
    from vllm_ascend.patch.platform.patch_verification_capacity import reserve_verification_capacity

    reserve_verification_capacity(vllm_config)

    return _OriginalRunEngineCore(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    # Patch EngineCoreProc.run_engine_core
    # And in _run_engine_core_patch_func:
    # 1. Patch EngineCore.__init__ by _apply_profiling_patches
    # 2. Patch class DPEngineCoreProc by _patch_dp_engine_core_proc
    EngineCoreProc.run_engine_core = staticmethod(_run_engine_core_patch_func)
    _engine_core_mod.generate_scheduler_kv_cache_config = _scheduler_config_with_pp_owners


_apply_patch()
