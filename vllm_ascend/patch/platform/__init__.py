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
import vllm_ascend.patch.platform.patch_mega_aot  # noqa
import vllm_ascend.patch.platform.patch_kimi_k31_config  # noqa
import vllm_ascend.patch.platform.patch_kv_cache_admission  # noqa
import vllm_ascend.patch.platform.patch_parallel_config  # noqa
import vllm_ascend.patch.platform.patch_pp_mtp  # noqa
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, HardwareCapability, get_current_hardware_profile
from vllm_ascend.hisparse import supports_hybrid_hisparse_core
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    import vllm_ascend.patch.platform.patch_mamba_block_aligned_split  # noqa

# Install before Core chooses the block count: the default HiSparse path
# budgets the shared arena without the separately appended pooled pages.
profile = get_current_hardware_profile()
if (
    profile.device_adaptor_family is DeviceAdaptorFamily.FP8_OPTIMIZED
    or profile.supports(HardwareCapability.NATIVE_INT8_SPARSE)
) and supports_hybrid_hisparse_core():
    import vllm_ascend.patch.platform.patch_flash_hisparse  # noqa
    import vllm_ascend.patch.platform.patch_mamba_block_aligned_split  # noqa

# HiSparse Decode: admit an import only when the pool can keep it resident,
# size the watermarks of the residency coordinator for long contexts, and
# optionally restore a long import behind the first decode steps.
if supports_hybrid_hisparse_core():
    import vllm_ascend.patch.platform.patch_hisparse_admission_hold  # noqa
    import vllm_ascend.patch.platform.patch_hisparse_watermarks  # noqa
    import vllm_ascend.patch.platform.patch_hisparse_deferred_restore  # noqa
    import vllm_ascend.patch.platform.patch_hisparse_residency_heal  # noqa

if profile.supports(HardwareCapability.STANDARD_MAMBA_PATCH):
    import vllm_ascend.patch.platform.patch_mamba_config  # noqa
else:
    import vllm_ascend.patch.platform.patch_mamba_config_310  # noqa
import vllm_ascend.patch.platform.patch_structured_output  # noqa
import vllm_ascend.patch.platform.patch_torch_accelerator  # noqa
import vllm_ascend.patch.platform.patch_torch_utils  # noqa

import vllm_ascend.patch.platform.patch_balance_schedule  # noqa
import vllm_ascend.patch.platform.patch_engine_core  # noqa
import vllm_ascend.patch.platform.patch_metrics_level  # noqa

import vllm_ascend.patch.platform.patch_speculative_config  # noqa
import vllm_ascend.patch.platform.patch_replayssm_config  # noqa

import vllm_ascend.patch.platform.patch_eplb  # noqa
import vllm_ascend.patch.platform.patch_fused_moe  # noqa

# The Ascend Engram adapter requires `vllm.config.engram` (vLLM main/v0.31.0+).
import vllm_ascend.patch.platform.patch_engram_config  # noqa

import vllm_ascend.patch.platform.patch_example_connector  # noqa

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
#   1. `vllm.v1.core.sched.scheduler.Scheduler._mamba_block_aligned_split`
#    Why:
#       For sparse index-kpool models, upstream splits prefill chunks using the
#       Mamba block size instead of the resolved common cache-group boundary,
#       which can produce incorrect cache-state mappings.
#    How:
#       Align sparse index-kpool prefill chunks to the scheduler block size while
#       preserving small chunks and the existing PD speculative-window behavior.
#    Related PR (if no, explain why):
#       No upstream PR currently covers this Ascend-specific behavior.
#       Related issue: https://github.com/vllm-project/vllm/issues/54392
#    Future Plan:
#       Remove this patch when upstream supports per-group or backend-defined
#       prefill boundaries.

# ** File: platform/patch_kv_cache_admission.py **
# Targets SWA and chunked-local admission in SingleTypeKVCacheManager.
# First-time admission shifts the cap past skipped prefix entries. Existing
# requests offset the cap only with non-NULL blocks held exclusively by that
# request; releasing shared blocks does not return capacity to the pool.
# Uncapped allocation and full-attention managers retain upstream behavior.
# Upstream plan: contribute physical-block accounting to vLLM and remove this
# patch once both supported vLLM versions cover first-time and shared-block
# admission accounting.

# ** File: platform/patch_hisparse_admission_hold.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.core.single_type_kv_cache_manager.HiSparseSourceManager.get_num_blocks_to_allocate`
#    Why:
#       Core admits a HiSparse import when the pool has enough free pages, but
#       pages that live requests released while staying resident also count as
#       free. A long-context import that needs them is admitted, the request
#       decodes from Host rows and the whole batch runs on the slower row-fetch
#       decode graph. The method offers no hook between reading the free-page
#       count and sizing the import.
#    How:
#       The patch installs Core's method with one addition: with
#       `VLLM_ASCEND_HISPARSE_ADMISSION_HOLD=1` (default) the free pages are
#       reduced by the transition watermark and the pages that all live requests
#       still have resident before Core's comparison. Two anchor lines of Core's
#       method are checked and Core is left untouched when they changed. With
#       the variable set to "0" the method behaves like Core's.
#    Related PR (if no, explain why):
#       No upstream PR. The rule depends on the device residency policy of the
#       Ascend HiSparse backend.
#    Future Plan:
#       Propose a residency-aware admission in vLLM core and remove the patch
#       when both supported vLLM versions carry it.

# ** File: platform/patch_hisparse_watermarks.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#   1. `vllm.v1.hisparse.coordinator.HiSparseCoordinator.__init__`
#      (`transition_watermark`)
#   2. `vllm.v1.hisparse.coordinator.HiSparseCoordinator.update_residency`
#   3. `vllm.v1.hisparse.coordinator.HiSparseCoordinator._unpin_clean_pages`
#   4. `vllm.v1.hisparse.coordinator.HiSparseCoordinator._complete_host_writes`
#    Why:
#       Core fixes the share of the pool that stays free for imports at one
#       tenth and releases every clean page of a request that can read from
#       Host rows. With three 1M-token requests in a 25,861-block pool the
#       tenth leaves the third request partly on Host, and the whole batch runs
#       on the slower row-fetch decode graph. Core also returns every page of a
#       completed restore to the free queue although the request still reads
#       it, and the next import takes these blocks from the running batch. Both
#       methods have no parameter for keeping pages pinned while the pool has
#       room.
#    How:
#       The constructor wrapper keeps Core's constructor and then sets the
#       transition watermark to `VLLM_ASCEND_HISPARSE_TRANSITION_WATERMARK`
#       (default 0.03) of the pool, still never below the hot-region cost of one
#       request. `update_residency` and `_unpin_clean_pages` are installed as
#       Core's versions with the pin watermark: while the pool holds
#       `VLLM_ASCEND_HISPARSE_PIN_WATERMARK` (default 0.01, below the transition
#       watermark) of its blocks free,
#       a Host-readable request keeps its pages pinned; below that line it
#       releases pages tail first until the pool reaches it. `_complete_host_writes`
#       is Core's version with the same line: pages that arrived through a
#       restore are not handed back while the pool has room. "0" restores
#       Core's release of every clean page. Anchor lines of the four Core
#       methods are checked, and a method whose Core version changed is left
#       untouched with a warning.
#    Related PR (if no, explain why):
#       No upstream PR. The validated shares depend on the long-context
#       workload and on the decode graphs of the Ascend HiSparse backend.
#    Future Plan:
#       Propose configurable watermarks and a pin watermark in vLLM core and
#       remove the patch when both supported vLLM versions carry them.

# ** File: platform/patch_hisparse_deferred_restore.py **
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# 1. `vllm.v1.hisparse.coordinator.HiSparseCoordinator`
#    (complete_host_import, _promote_imported_pages, _plan_page_transfers,
#    _complete_host_writes), `vllm.v1.hisparse.types.SparseKVPageTransfer`
#    and `vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.`
#    `HiSparseConnectorWorker._restore_pages`
#    Why:
#       Core restores every page of an imported request before its first
#       decode step, and the request waits for the copy of the whole context.
#       The scheduler has no setting for a partial restore, the page transfer
#       has no field for it, and the worker restores on the stream of the
#       step only.
#    How:
#       Off by default (`VLLM_ASCEND_HISPARSE_DEFERRED_RESTORE=0`). With N
#       set, an import of more than N bulk pages keeps the new GPU pages of
#       the bulk unbound, so the request reads these pages from the Host rows
#       while the worker copies them on a side stream after the work already
#       queued; the pages are bound once the regular completion event of the
#       copy is reported. The transfer type of Core gets a `deferred` flag for
#       the command to the worker. With 0 the four methods behave as Core's.
#    Related PR (if no, explain why):
#       No upstream PR. The gain is still being measured on the cluster; the
#       option is experimental and off by default.
#    Future Plan:
#       Propose a deferred restore of the bulk pages in vLLM core once the
#       measurement is complete and remove the patch.

import vllm_ascend.patch.platform.patch_kv_cache_coordinator  # noqa: F401,E402

import vllm_ascend.patch.platform.patch_mamba_manager  # noqa: F401,E402
