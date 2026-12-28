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
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.utils import lmhead_tp_enable
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Enable local greedy reduction for compatible Ascend MTP drafts."""

    use_local_argmax_reduction: bool

    def _validate_local_argmax_reduction(self) -> None:
        if self.speculative_config.use_local_argmax_reduction is None:
            if (
                not self.use_local_argmax_reduction
                and getattr(self.model, "prefers_local_argmax_reduction", False)
                and not lmhead_tp_enable()
                and self.vllm_config.parallel_config.prefill_context_parallel_size == 1
                and self.draft_vllm_config.parallel_config.tensor_parallel_size > 1
                and self.speculative_config.draft_sample_method != "probabilistic"
                and not self.enable_adaptive_verification
            ):
                self.use_local_argmax_reduction = True
            else:
                self.use_local_argmax_reduction = bool(self.use_local_argmax_reduction)
        super()._validate_local_argmax_reduction()
