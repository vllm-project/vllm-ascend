# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.extract_hidden_states import ExtractHiddenStatesSpeculator

from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager


class AscendExtractHiddenStatesSpeculator(ExtractHiddenStatesSpeculator):
    def _build_drafter_attn_metadata(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        for_capture: bool = False,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        attn_metadata, slot_mappings = super()._build_drafter_attn_metadata(
            input_batch, attn_metadata, slot_mappings, cg_mode, for_capture
        )
        if isinstance(self.pcp_manager, AscendPCPManager):
            global_slots = self.pcp_manager.hidden_state_slots(input_batch)
            if global_slots is not None:
                # PCP has restored the auxiliary states to global token order.
                global_by_layer = build_slot_mappings_by_layer(global_slots, self.kv_cache_config)
                slot_mappings = {
                    **slot_mappings,
                    **{name: global_by_layer[name] for name in self.draft_attn_layer_names},
                }
        return attn_metadata, slot_mappings
