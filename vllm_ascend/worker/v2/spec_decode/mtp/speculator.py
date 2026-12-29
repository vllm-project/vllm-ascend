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
from collections.abc import Iterator

from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP speculator (MLA draft). All MLA handling is in the base
    (AscendTargetDependentARSpeculator)"""

    def __init__(self, vllm_config, device):
        self._held_token_state = None
        super().__init__(vllm_config, device)
        transfer = vllm_config.kv_transfer_config
        if transfer is not None and transfer.is_kv_producer:
            from vllm_ascend.worker.v2.spec_decode.mtp.held_token import MTPHeldTokenState

            self._held_token_state = MTPHeldTokenState(self.max_num_reqs, self.vocab_size, device)

    def add_request(self, req_index, new_req_data):
        super().add_request(req_index, new_req_data)
        if self._held_token_state is not None:
            self._held_token_state.add_request(req_index, new_req_data)
            if self.pcp_manager is not None and new_req_data.req_id in self._held_token_state.requests:
                raise ValueError("MTP producer held-token continuation currently requires PCP=1")

    def on_requests_finished(self, finished_req_ids):
        if self._held_token_state is not None and isinstance(finished_req_ids, Iterator):
            finished_req_ids = tuple(finished_req_ids)
        super().on_requests_finished(finished_req_ids)
        if self._held_token_state is not None:
            self._held_token_state.finish(finished_req_ids)

    def reset_state(self):
        super().reset_state()
        if self._held_token_state is not None:
            self._held_token_state.reset()

    def on_prefill_begin(self, num_reqs):
        # Upstream has shifted IDs by now; this hook precedes draft projections
        # and runs outside both PIECEWISE and FULL draft graph execution.
        if self._held_token_state is not None and not self._eplb_dummy_run and self.input_batch is not None:
            self._held_token_state.apply(
                self.input_buffers.input_ids,
                self.input_buffers.positions,
                self.last_token_indices,
                self.input_batch,
            )
        super().on_prefill_begin(num_reqs)
