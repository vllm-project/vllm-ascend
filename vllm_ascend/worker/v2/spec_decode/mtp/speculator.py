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
from functools import wraps

import torch
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator (MLA draft). All MLA handling is in the base
    (AscendTargetDependentARSpeculator)"""

    @wraps(AscendTargetDependentARSpeculator.propose)
    @torch.inference_mode()
    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, *args, **kwargs):
        draft = getattr(self.model, "model", None)
        rotation = getattr(draft, "r6_mtp_rotation", None)
        if rotation is not None:
            # Importing the worker patch package installs model patches as a side effect.
            from vllm_ascend.patch.worker.r6_mtp_boundary import restore_r6_target_hidden

            last_hidden_states = restore_r6_target_hidden(last_hidden_states, rotation, draft.r6_mtp_main_gamma)
        return super().propose(input_batch, attn_metadata, slot_mappings, last_hidden_states, *args, **kwargs)
