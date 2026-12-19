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
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator

_CUTOFF_BIT = 1 << 30


def _order_compacted_topk(indices: torch.Tensor) -> None:
    """Convert native LI rows in place to OrderedPlan's position and cutoff encoding."""
    # Native LI emits two position-ordered runs, scores above the cutoff
    # followed by ties. Only a descending boundary needs a tag to undo the
    # permutation. Ignore the transition into -1 padding on short rows.
    tail = indices[:, 1:]
    boundary = (tail >= 0) & (tail < indices[:, :-1])
    ties = torch.nn.functional.pad(boundary.cumsum(dim=1, dtype=torch.int32), (1, 0)) != 0
    tagged = torch.where(ties & (indices >= 0), indices | _CUTOFF_BIT, indices)
    # All valid positions fit in 20 bits. FP32 keys are exact and avoid an
    # integer ArgSort fallback on Ascend. Keep padding at the end.
    keys = torch.where(indices >= 0, indices, _CUTOFF_BIT).float()
    indices.copy_(tagged.gather(1, keys.sort(dim=1).indices))


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, MTPSpeculator):
    """Ascend MTP draft loop with optional HiSparse index reuse."""

    _pending_topk_reorder: tuple[torch.Tensor, ...] = ()

    def _build_drafter_attn_metadata(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        for_capture: bool = False,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        metadata, slots = super()._build_drafter_attn_metadata(
            input_batch, attn_metadata, slot_mappings, cg_mode, for_capture
        )
        # Step 0 can reuse the target metadata or rebuild it. Check the
        # actual draft SFA split outside graph replay, before step 1 switches
        # to one decode row per request and loses this information.
        self._pending_topk_reorder = ()
        if self.share_mtp_topk_indices and self.num_speculative_steps > 1 and not for_capture:
            context = self.vllm_config.compilation_config.static_forward_context
            for name in self.draft_attn_layer_names:
                if getattr(metadata.get(name), "num_prefills", 0):
                    impl = getattr(context[name], "impl", None)
                    if getattr(impl, "_ordered_topk_selector", None) is not None:
                        self._pending_topk_reorder += (impl.topk_indices_buffer,)
        return metadata, slots

    def on_prefill_end(self, num_reqs: int) -> None:
        buffers, self._pending_topk_reorder = self._pending_topk_reorder, ()
        # Core compacts by last accepted row, accounting for rejections.
        # Convert only those rows, once, for all subsequent skip_topk steps.
        super().on_prefill_end(num_reqs)
        for buffer in buffers:
            _order_compacted_topk(buffer[:num_reqs])
