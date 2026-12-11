# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

from functools import partial

from vllm.v1.worker.gpu.spec_decode.autoregressive import speculator as ar_speculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar import speculator as target_speculator

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

if get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
    from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.aclgraph import AutoRegressiveAclGraphManager
else:
    from vllm_ascend._310p.worker.v2.spec_decode.aclgraph import (
        AutoRegressiveAclGraphManager310 as AutoRegressiveAclGraphManager,
    )

# The target-dependent speculator creates prefill graphs, the shared AR base creates decode graphs.
# TODO(#25332): Remove is_draft_model_prefill once device-side tiling and
# upstream fused decode capture/replay alignment are complete, and sharded
# draft PCP has been verified.
target_speculator.SpeculatorCudaGraphManager = partial(AutoRegressiveAclGraphManager, is_draft_model_prefill=True)
ar_speculator.SpeculatorCudaGraphManager = partial(AutoRegressiveAclGraphManager, is_draft_model_prefill=False)
