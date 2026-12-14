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

from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator using the shared autoregressive draft loop."""

    def _build_drafter_attn_metadata(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        for_capture: bool = False,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        # A FULL target can give padding requests non-empty query ranges.
        # Eager DSA slices Q to the real tokens, so reusing those offsets
        # would let SparseAttnSharedKV address rows beyond Q.
        num_reqs = input_batch.num_reqs
        if (
            self.attn_architecture == "DSA"
            and self.can_reuse_target_attn_metadata
            and self.speculative_config.enforce_eager
            and cg_mode == CUDAGraphMode.NONE
            and not for_capture
            and not self._eplb_dummy_run
            and self.pcp_manager is None
            and not self.use_dcp
            and not input_batch.has_prefill
            and 0 < num_reqs < input_batch.num_reqs_after_padding
            and input_batch.query_start_loc_np[-1] > input_batch.num_tokens
        ):
            # prepare_prefill_inputs has already copied the real query offsets
            # to the draft buffers. Match them on the CPU and leave the target
            # metadata and DP forward shape intact.
            draft_metadata = self._build_attn_metadata(
                num_reqs=num_reqs,
                batch_desc=BatchExecutionDescriptor(
                    cg_mode=cg_mode, num_tokens=input_batch.num_tokens, num_reqs=num_reqs
                ),
                query_start_loc_np=input_batch.query_start_loc_np[: num_reqs + 1],
                seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                step=0,
            )
            assert draft_metadata is not None
            return draft_metadata, slot_mappings
        return super()._build_drafter_attn_metadata(input_batch, attn_metadata, slot_mappings, cg_mode, for_capture)
