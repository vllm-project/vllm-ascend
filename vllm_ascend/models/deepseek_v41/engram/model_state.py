# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v41/nvidia/model_state.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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

from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.utils import resolve_language_model
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.models.deepseek_v41.decoder_replay_state import DecoderReplayInputs, DecoderReplayState
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.model_states.default import AscendModelState, ReplayAttnMetadata


@triton.jit
def _pad_v2_replayed_slots_kernel(
    slot_mappings_ptr,
    group_stride,
    cacheable_groups_ptr,
    query_start_loc_ptr,
    positions_ptr,
    replay_start_ptr,
    replay_window,
    pad_slot_id,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(replay_start_ptr + req)
    if start <= 0:
        return
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    for tok in range(begin, end, BLOCK):
        offsets = tok + tl.arange(0, BLOCK)
        pos = tl.load(positions_ptr + offsets, mask=offsets < end, other=0)
        replayed = (offsets < end) & (pos >= start) & (pos < start + replay_window)
        for i in tl.static_range(NUM_GROUPS):
            group = tl.load(cacheable_groups_ptr + i)
            tl.store(
                slot_mappings_ptr + group * group_stride + offsets,
                pad_slot_id,
                mask=replayed,
            )


class EngramModelState(AscendModelState):
    """Stage token history for model forward and fetch HIXL rows before replay."""

    def _initialize_decoder_replay(self) -> None:
        # Engram uses the model-specific replay state instead of preparing
        # a second replay batch in AscendModelState.
        self.decoder_replay = None

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.engram_model = resolve_language_model(model).model
        self._replay_start_np: npt.NDArray[np.int32] = np.zeros(self.max_num_reqs, dtype=np.int32)
        # PCP represents each prefill's front/back chunks as separate local
        # requests. Both replay and lookback use that local layout.
        max_num_local_reqs = self.max_num_reqs
        if vllm_config.parallel_config.prefill_context_parallel_size > 1:
            max_num_local_reqs *= 2
        self._replay_start = CpuGpuBuffer(max_num_local_reqs, dtype=torch.int32, device=device, pin_memory=False)
        self._global_replay_start = CpuGpuBuffer(self.max_num_reqs, dtype=torch.int32, device=device, pin_memory=False)
        self._replay_groups: tuple[int, torch.Tensor] | None = None
        layers = getattr(model, "decoder_replay_layers", None)
        self.decoder_replay_state = DecoderReplayState(vllm_config, layers, device) if layers is not None else None
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        self._cg_mode: CUDAGraphMode | None = None
        if depth > 0:
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full((max_num_local_reqs, depth), -1, dtype=torch.int32, device=device)

    def add_request(self, req_index: int, new_req_data) -> None:
        super().add_request(req_index, new_req_data)
        self._replay_start_np[req_index] = int(getattr(new_req_data, "replay_start", 0))
        if self.decoder_replay_state is not None:
            params = new_req_data.sampling_params
            aux_output_config = getattr(getattr(self, "vllm_config", None), "aux_output_config", None)
            self.decoder_replay_state.keeps_rows[req_index] = (
                params is not None
                and (params.prompt_logprobs is not None or params.prompt_logprob_token_ids is not None)
            ) or bool(getattr(aux_output_config, "enable_return_routed_experts", False))
            self.decoder_replay_state.has_mm_req[req_index] = bool(getattr(new_req_data, "mm_features", None))

    def finish_execution(self, *, failed: bool) -> None:
        try:
            if self.decoder_replay_state is not None:
                self.decoder_replay_state.wait_for_metadata()
        finally:
            try:
                if self.engram_model.hixl_engram is not None:
                    self.engram_model.hixl_engram.finish(failed=failed)
                elif failed:
                    # Breakable replay can fail without re-entering model.forward.
                    self.engram_model.join_engram_stream()
            finally:
                super().finish_execution(failed=failed)

    def prepare_attn(
        self,
        input_batch: AscendInputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata=None,
    ) -> dict[str, Any]:
        # HIXL publishes its ready events before the forward context exists.
        self._cg_mode = cudagraph_mode
        if self._replay_groups is None:
            groups = kv_cache_config.kv_cache_groups
            self._replay_groups = (
                max((group.prefix_replay_tokens for group in groups), default=0),
                torch.tensor(
                    [i for i, group in enumerate(groups) if group.prefix_cacheable],
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
        replay_window, cacheable_groups = self._replay_groups
        num_reqs = input_batch.num_reqs
        # Attention metadata uses the padded request shape for FULL graphs. Keep
        # replay_start the same length as query_start_loc/seq_lens so padded rows
        # are explicit zero boundaries instead of indexing past the actual batch.
        metadata_num_reqs = input_batch.num_reqs_after_padding if cudagraph_mode == CUDAGraphMode.FULL else num_reqs
        replay_np = np.where(
            input_batch.is_prefilling_np[:num_reqs],
            self._replay_start_np[input_batch.idx_mapping_np[:num_reqs]],
            0,
        ).astype(np.int32)
        has_replay = bool(replay_np.any())
        needs_decoder_replay_upload = self.decoder_replay_state is not None and (
            self.decoder_replay_state.slots is None or (cudagraph_mode == CUDAGraphMode.NONE and not for_capture)
        )
        replay_start = None
        if has_replay or needs_decoder_replay_upload:
            self._replay_start.np[:metadata_num_reqs].fill(0)
            self._replay_start.np[:num_reqs] = replay_np
            self._replay_start.copy_to_gpu(metadata_num_reqs)
            replay_start = self._replay_start.gpu[:metadata_num_reqs]
        pcp_context = None
        if self.pcp_manager is not None and not input_batch.is_dummy:
            pcp_context = self.pcp_manager.build_attention_context(input_batch, block_tables, slot_mappings)
        if pcp_context is not None:
            assert self.pcp_manager is not None
            global_batch = pcp_context.global_batch
            global_reqs = global_batch.num_reqs
            global_replay_np = np.where(
                global_batch.is_prefilling_np[:global_reqs],
                self._replay_start_np[global_batch.idx_mapping_np[:global_reqs]],
                0,
            ).astype(np.int32)
            self._global_replay_start.np[:global_reqs] = global_replay_np
            self._global_replay_start.copy_to_gpu(global_reqs)
            if replay_window > 0 and global_replay_np.any() and cacheable_groups.numel() > 0:
                _pad_v2_replayed_slots_kernel[(global_reqs,)](
                    pcp_context.global_slot_mappings,
                    pcp_context.global_slot_mappings.stride(0),
                    cacheable_groups,
                    global_batch.query_start_loc,
                    global_batch.positions,
                    self._global_replay_start.gpu,
                    replay_window,
                    PAD_SLOT_ID,
                    NUM_GROUPS=cacheable_groups.numel(),
                    BLOCK=1024,
                )
                self.pcp_manager.refresh_gathered_slot_mappings(slot_mappings)
        elif replay_window > 0 and has_replay and cacheable_groups.numel() > 0:
            assert replay_start is not None
            _pad_v2_replayed_slots_kernel[(num_reqs,)](
                slot_mappings,
                slot_mappings.stride(0),
                cacheable_groups,
                input_batch.query_start_loc,
                input_batch.positions,
                replay_start,
                replay_window,
                PAD_SLOT_ID,
                NUM_GROUPS=cacheable_groups.numel(),
                BLOCK=1024,
            )
        # No prefix-cache replay is active for the ordinary request path. Do
        # not opt every FULL graph step into the bounded-replay band metadata:
        # the optional ori_topk_length input changes the graph attention path
        # even when every boundary is zero. Real replay steps still carry the
        # padded, graph-shaped buffer above.
        if model_specific_attn_metadata is None and has_replay:
            assert replay_start is not None
            model_specific_attn_metadata = ReplayAttnMetadata(replay_start)
        attn_metadata = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        if self.decoder_replay_state is not None:
            encoder_replay_start = replay_start if replay_start is not None else self._replay_start.gpu
            self.decoder_replay_state.prepare(
                DecoderReplayInputs(
                    input_batch,
                    block_tables,
                    slot_mappings,
                    attn_groups,
                    encoder_replay_start,
                    self.pcp_context,
                    metadata_producer_stream=(
                        self.device_metadata.executor.stream if self.device_metadata is not None else None
                    ),
                ),
                cudagraph_mode,
                for_capture=for_capture,
            )
        return attn_metadata

    def select_full_graph(self, graph) -> None:
        hixl = self.engram_model.hixl_engram
        if hixl is not None and hixl.stream is not None:
            hixl.graph_events = graph.capture_resources[hixl]

    def prepare_inputs(self, input_batch: AscendInputBatch, req_states) -> dict[str, Any]:
        inputs = super().prepare_inputs(input_batch, req_states)
        window = self.lookback_token_ids
        if window is None:
            return inputs
        dummy = input_batch.is_dummy or self.kvpp_is_dummy_run or not input_batch.num_tokens
        if dummy:
            window.fill_(-1)
        else:
            from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel

            # Each PCP segment starts at its own absolute position.
            all_token_ids = req_states.all_token_ids.gpu
            depth = window.shape[1]
            _gather_lookback_kernel[(window.shape[0],)](
                window,
                input_batch.idx_mapping,
                input_batch.query_start_loc,
                input_batch.positions,
                all_token_ids,
                all_token_ids.stride(0),
                input_batch.num_reqs,
                DEPTH=depth,
                BLOCK_DEPTH=triton.next_power_of_2(depth),
            )
        if self.engram_model.hixl_engram is not None:
            self.engram_model.hixl_engram.prepare(input_batch, window, self._cg_mode, dummy=dummy)
        else:
            inputs["lookback_token_ids"] = window
            if self.pcp_manager is not None:
                query = self.pcp_manager.input_buffers.query_start_loc
                if input_batch.is_dummy:
                    query[input_batch.query_start_loc.numel() :].fill_(input_batch.num_tokens_after_padding)
                inputs["pcp_query_start_loc"] = query
        return inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.lookback_token_ids is not None:
            self.lookback_token_ids.fill_(-1)
            if self.engram_model.hixl_engram is not None:
                self.engram_model.hixl_engram.mask[:num_tokens].zero_()
            else:
                inputs["lookback_token_ids"] = self.lookback_token_ids
                if self.pcp_manager is not None:
                    inputs["pcp_query_start_loc"] = self.pcp_manager.input_buffers.query_start_loc
        return inputs
