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


import vllm_ascend.patch.platform.patch_distributed  # noqa
import vllm_ascend.patch.platform.patch_dp_supervisor  # noqa
import vllm_ascend.patch.platform.patch_kimi_k31_config  # noqa
import vllm_ascend.patch.platform.patch_kv_cache_admission  # noqa
import vllm_ascend.patch.platform.patch_parallel_config  # noqa
import vllm_ascend.patch.platform.patch_qwen4_config  # noqa
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

if get_current_hardware_profile().supports(HardwareCapability.STANDARD_MAMBA_PATCH):
    import vllm_ascend.patch.platform.patch_mamba_block_aligned_split  # noqa
    import vllm_ascend.patch.platform.patch_mamba_config  # noqa
else:
    import vllm_ascend.patch.platform.patch_mamba_config_310  # noqa
import vllm_ascend.patch.platform.patch_torch_utils  # noqa

import vllm_ascend.patch.platform.patch_balance_schedule  # noqa
import vllm_ascend.patch.platform.patch_engine_core  # noqa
import vllm_ascend.patch.platform.patch_kv_cache_owner_map  # noqa
import vllm_ascend.patch.platform.patch_metrics_level  # noqa

import vllm_ascend.patch.platform.patch_speculative_config  # noqa
import vllm_ascend.patch.platform.patch_replayssm_config  # noqa

import vllm_ascend.patch.platform.patch_eplb  # noqa
import vllm_ascend.patch.platform.patch_fused_moe  # noqa

# The Ascend Engram adapter requires `vllm.config.engram` (vLLM main/v0.31.0+).
import vllm_ascend.patch.platform.patch_engram_config  # noqa

import vllm_ascend.patch.platform.patch_example_connector  # noqa

# ** File: platform/patch_kv_cache_owner_map.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.kv_cache_planning.get_kv_cache_configs` (v0.35.0)
#   2. `vllm.v1.engine.core.plan_kv_cache` (main)
#    Why:
#       On v0.35.0 the scheduler keeps one worker's projected config and
#       cannot tell which PP stage owns a group that is empty on that worker.
#       On main, the separate scheduler config lacks the worker builder's
#       transfer and DSpark metadata.
#    How:
#       On v0.35.0 attach group owners to each worker before the scheduler
#       copies one config. On main propagate only transfer and DSpark
#       metadata unless QSA HiSparse is enabled.
#    Related PR (if no, explain why):
#       vLLM #71176 exposes the stage plan to both halves of Mooncake.
#    Future Plan:
#       Drop the owner map when v0.35.0 support ends. Remove the remaining
#       patch once upstream supports attaching scheduler KV cache metadata.
#
# ** File: platform/patch_example_connector.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.distributed.ec_transfer.ec_connector.example_connector.ECExampleConnector.start_load_caches`
#    Why:
#       The upstream method only qualifies the safetensors load device with an
#       index when `current_platform.is_cuda_alike()` returns True. Ascend NPU
#       returns False, so in TP>1 every rank loads the EC cache to the default
#       device (npu:0), causing rank 1 to access cross-device tensors and
#       trigger NPU AI Core errcode=95 (MTE DDR address out of range).
#    How:
#       Monkey-patch `start_load_caches` to extend the device-index
#       qualification to `device == "npu"`. The patch only takes effect on EC
#       consumer nodes; producers and non-EC deployments fall through to the
#       original upstream behavior.
#    Related PR (if no, explain why):
#       No upstream PR currently covers this Ascend-specific behavior.
#    Future Plan:
#       Remove this patch when upstream's `is_cuda_alike()` covers Ascend NPU
#       or when the device-index qualification is applied unconditionally.
#
# ** File: platform/patch_mamba_config.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.model_executor.models.config.HybridAttentionMambaModelConfig.verify_and_update_config`
#    Why:
#       GLM-Next's compressed indexer requires both Ascend C128 block alignment
#       and C16 alignment after applying `index_kpool`. The generic Mamba
#       configuration does not satisfy these requirements.
#    How:
#       Detect sparse index-kpool models, align the attention block size, and
#       pad the Mamba page using the complete recurrent-state size.
#    Related PR (if no, explain why):
#       https://github.com/vllm-project/vllm/pull/53906
#       https://github.com/vllm-project/vllm/pull/55449
#    Future Plan:
#       Remove this patch when vLLM supports backend-specific block and page
#       alignment constraints.
#
# ** File: platform/patch_mamba_block_aligned_split.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.sched.scheduler.Scheduler.__init__`
#      `vllm.v1.core.sched.scheduler.Scheduler._mamba_block_aligned_split`
#    Why:
#       For sparse index-kpool models, upstream splits prefill chunks using the
#       Mamba block size instead of the resolved common cache-group boundary,
#       which can produce incorrect cache-state mappings.
#       Main also ties checkpoint splitting to local APC, so Store with APC off
#       publishes private running states but no reusable public checkpoints.
#    How:
#       Align sparse index-kpool prefill chunks to the scheduler block size while
#       preserving small chunks and the existing PD speculative-window behavior.
#       On main, enable checkpoint splitting for Store-aligned Mamba instances
#       after native initialization without enabling HBM APC or partial hits.
#       Other main instances, including Store with APC on, delegate unchanged.
#    Related PR (if no, explain why):
#       No upstream PR currently covers this Ascend-specific behavior.
#       Related issue: https://github.com/vllm-project/vllm/issues/54392
#    Future Plan:
#       Remove this patch when upstream supports per-group or backend-defined
#       prefill boundaries and external state reuse independently of HBM APC.

# ** File: platform/patch_kv_cache_admission.py **
# Targets SWA and chunked-local admission in SingleTypeKVCacheManager.
# First-time admission shifts the cap past skipped prefix entries. Existing
# requests offset the cap only with non-NULL blocks held exclusively by that
# request; releasing shared blocks does not return capacity to the pool.
# Uncapped allocation and full-attention managers retain upstream behavior.
# Upstream plan: contribute physical-block accounting to vLLM and remove this
# patch once both supported vLLM versions cover first-time and shared-block
# admission accounting.

import vllm_ascend.patch.platform.patch_kv_cache_coordinator  # noqa: F401,E402

import vllm_ascend.patch.platform.patch_mamba_manager  # noqa: F401,E402
