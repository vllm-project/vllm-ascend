# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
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
# AscendMTPSpeculator layers the shared Ascend draft loop
# (AscendTargetDependentARSpeculator) on upstream MTPSpeculator. All MLA-specific
# handling lives in the base, gated by is_mla.
import torch
from vllm.config import VllmConfig
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.models.qwen4_exp.capabilities import use_mtp_local_argmax
from vllm_ascend.utils import lmhead_tp_enable
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator (MLA/QSA draft). All MLA handling is in the base
    (AscendTargetDependentARSpeculator)."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        draft_archs = set(getattr(self.draft_model_config, "architectures", None) or ())
        if (
            not self.use_local_argmax_reduction
            and "Qwen4ExpMTP" in draft_archs
            and use_mtp_local_argmax()
            and not lmhead_tp_enable()
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
            and self.draft_vllm_config.parallel_config.tensor_parallel_size > 1
            and getattr(self.speculative_config, "draft_sample_method", None) != "probabilistic"
            and not self.enable_adaptive_verification
        ):
            self.use_local_argmax_reduction = True
