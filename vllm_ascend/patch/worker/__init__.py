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
#

from vllm.triton_utils import HAS_TRITON

import vllm_ascend.patch.worker.patch_worker_profiler  # noqa
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# patch_ascend_ops rebinds causal_conv1d to the AscendC wrappers; the NPU
# Triton kernel overrides are installed through the official vLLM Triton
# kernel dispatcher by vllm_ascend/triton_kernel_overrides.py, registered
# by the platform hook. patch_triton shrank to the one swap the dispatcher
# cannot express: the triton.next_power_of_2 host-helper shim, consumed
# at kernel-compile time.
if HAS_TRITON:
    import vllm_ascend.patch.worker.patch_ascend_ops  # noqa
    import vllm_ascend.patch.worker.patch_triton  # noqa

# vLLM's DSA indexer resolves its decode top-k to "per_row" on non-CUDA platforms
# and then calls vllm._custom_ops.top_k_per_row_decode, which only exists in the
# CUDA extension. Rebinding those two names onto torch.ops._C_ascend keeps the
# path working on NPU. Nothing here is Triton, so it is loaded on every device;
# the wrappers resolve torch.ops._C_ascend per call and fall back to vLLM's own
# implementation until that operator is registered.
import vllm_ascend.patch.worker.patch_indexer_topk  # noqa


# Apply before model construction on every device, including 310P.

import vllm_ascend.patch.worker.patch_distributed  # noqa
import vllm_ascend.patch.worker.patch_dummy_weight  # noqa
import vllm_ascend.patch.worker.patch_minimax_m2  # noqa
import vllm_ascend.patch.worker.patch_mamba_utils  # noqa
import vllm_ascend.patch.worker.patch_bind_kv_cache  # noqa
import vllm_ascend.patch.worker.patch_step3p5  # noqa

if get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
    import vllm_ascend.patch.worker.patch_qwen3_5  # noqa
    import vllm_ascend.patch.worker.patch_qwen3_dflash  # noqa
    import vllm_ascend.patch.worker.patch_qwen3vl  # noqa
else:
    import vllm_ascend.patch.worker.patch_idex_310  # noqa
    import vllm_ascend.patch.worker.patch_spec_decode_310  # noqa
# NOTE: the former patch_rejection_sampler.py has been removed together with
# the MRv1-only vllm_ascend.sample package, so there is no rejection sampler
# left to rebind on Ascend.

import vllm_ascend.patch.worker.patch_kimi_k25  # noqa
import vllm_ascend.patch.worker.patch_deepseek_v2  # noqa

import vllm_ascend.patch.worker.patch_fused_moe  # noqa

import vllm_ascend.patch.worker.patch_uva  # noqa
import vllm_ascend.patch.worker.patch_input_batch  # noqa
import vllm_ascend.patch.worker.patch_model_state  # noqa
import vllm_ascend.patch.worker.patch_block_table  # noqa
import vllm_ascend.patch.worker.patch_staged_writes  # noqa
import vllm_ascend.patch.worker.patch_attn_utils  # noqa
import vllm_ascend.patch.worker.patch_model_runner  # noqa

import vllm_ascend.patch.worker.patch_eagle_speculator  # noqa
import vllm_ascend.patch.worker.patch_dflash_speculator  # noqa
import vllm_ascend.patch.worker.patch_dspark  # noqa

# 310P: draft FULL must use AutoRegressiveAclGraphManager310 (no FIA graph_task).
# patch_eagle_speculator above installs the 910 manager; re-override here.
if not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
    from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator as _shared_ar_spec
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as _ar_spec

    from vllm_ascend._310p.worker.v2.spec_decode.aclgraph import (
        AutoRegressiveAclGraphManager310,
    )

    _ar_spec.SpeculatorCudaGraphManager = AutoRegressiveAclGraphManager310
    _shared_ar_spec.SpeculatorCudaGraphManager = AutoRegressiveAclGraphManager310

import vllm_ascend.patch.worker.patch_v2_static_kernel  # noqa

import vllm_ascend.patch.worker.patch_external_weight_filter  # noqa
