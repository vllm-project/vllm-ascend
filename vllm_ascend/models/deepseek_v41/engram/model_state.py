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

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config.compilation import CUDAGraphMode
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


@dataclass(frozen=True)
class PrefillLookahead:
    key: tuple[str, int, int, int, int]
    token_history: torch.Tensor
    segments: tuple[slice, ...]
    padded_tokens: int


class EngramModelState(AscendModelState):
    """AscendModelState plus the engram lookback window and overlapped lookups.

    The engram n-gram hash needs the ids of the ``depth`` tokens preceding
    each request's chunk start. The runner keeps the full token history on
    device, so the window is gathered there every step. Rank-local SSD
    preparation starts after the runner packs its sampled/draft IDs and PCP
    indices. Collective lookups wait until the forward context is available.
    ``prepare_engram_inputs`` (with this step's ``cg_mode``) publishes
    persistent buffers plus ready events the model waits on (see
    ``DeepseekV41Model``).
    """

    _engram_graph_inputs: dict[str, torch.Tensor] | None = None
    _engram_inputs: dict[str, Any] | None = None
    _early_ssd_inputs: dict[str, Any] | None = None

    def _initialize_decoder_replay(self) -> None:
        # Engram uses the model-specific replay state instead of preparing
        # a second replay batch in AscendModelState.
        self.decoder_replay = None

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._replay_start_np: npt.NDArray[np.int32] = np.zeros(self.max_num_reqs, dtype=np.int32)
        # PCP represents each prefill's front/back chunks as separate local
        # requests. Only the gathered replay metadata uses that local layout.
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
        self._prefill_request_versions = np.zeros(self.max_num_reqs, dtype=np.int64)
        if depth > 0:
            model.register_forward_pre_hook(self._prepare_engram_before_forward, with_kwargs=True)
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full((self.max_num_reqs, depth), -1, dtype=torch.int32, device=device)
            if getattr(model, "supports_engram_graph_producer", False):
                self._engram_graph_inputs = {
                    # Separate from FIA's max_reqs+2 query buffer: its padding
                    # row must not become a real Engram request/history row.
                    "engram_query_start_loc": torch.zeros(self.max_num_reqs + 1, dtype=torch.int32, device=device),
                    "engram_valid_token_count": torch.zeros(1, dtype=torch.int32, device=device),
                }

    def add_request(self, req_index: int, new_req_data) -> None:
        super().add_request(req_index, new_req_data)
        self._prefill_request_versions[req_index] += 1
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
        # Engram owns its lookup buffers and events. Keep their retirement
        # beside the input preparation instead of exposing them to the runner.
        try:
            if self.decoder_replay_state is not None:
                self.decoder_replay_state.wait_for_metadata()
        except BaseException:
            failed = True
            raise
        finally:
            self._engram_inputs = None
            self._early_ssd_inputs = None
            try:
                self.model.retire_engram_lookups(reset_events=failed)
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
        # prepare_inputs runs before any forward context, so the graph mode of
        # this step is only known here; engram overlap dispatch keys off it.
        self._cg_mode = cudagraph_mode
        if self._replay_groups is None:
            from vllm_ascend.core.kv_cache_compat import get_group_layout
            from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable

            specs = [get_group_layout(group) for group in kv_cache_config.kv_cache_groups]
            windows = [int(getattr(spec, "prefix_replay_tokens", getattr(spec, "sliding_window", 0))) for spec in specs]
            self._replay_groups = (
                max(windows, default=0),
                torch.tensor(
                    [i for i, spec in enumerate(specs) if is_prefix_cacheable(spec)],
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

    def start_ssd_inputs(self, input_batch, req_states, cg_mode) -> None:
        # Called immediately after sampled/draft IDs and the PCP permutation
        # are ready. Attention preparation and the target forward can overlap
        # this rank's lookup. FULL replay will use the same fixed buffers.
        if getattr(self.model, "engram_ssd_early_inputs", False) is not True:
            return
        self._cg_mode = cg_mode
        self._early_ssd_inputs = self._prepare_engram_step(input_batch, req_states, early=True)

    def prepare_engram_inputs(self, input_batch: AscendInputBatch, req_states) -> dict[str, Any]:
        if self._early_ssd_inputs is not None:
            inputs, self._early_ssd_inputs = self._early_ssd_inputs, None
            return inputs
        return self._prepare_engram_step(input_batch, req_states)

    def _prepare_engram_step(self, input_batch, req_states, *, early=False):
        model_inputs: dict[str, Any] = {}
        window = self.lookback_token_ids
        if window is None:
            return model_inputs
        dummy = input_batch.is_dummy or self.kvpp_is_dummy_run
        batch = input_batch
        token_indices = None
        if self.pcp_context is not None and not dummy:
            # Hash contiguous requests; select local rows only after hashing.
            batch = self.pcp_context.global_batch
            token_indices = self.pcp_context.local_token_indices
        if dummy:
            # Idle ranks still participate in lookup, but have no history.
            window.fill_(-1)
        else:
            # Early SSD starts before attention builds the context. Both paths hash
            # the global sequences before selecting this PCP rank's actual tokens.
            if early and self.pcp_manager is not None:
                batch = self.pcp_manager.global_batch
                token_indices = self.pcp_manager.engram_local_token_indices(input_batch)
            elif not early and self.pcp_context is not None:
                batch = self.pcp_context.global_batch
                token_indices = self.pcp_context.local_token_indices
            all_token_ids = req_states.all_token_ids.gpu
            depth = window.shape[1]
            from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel

            _gather_lookback_kernel[(window.shape[0],)](
                window,
                batch.idx_mapping,
                req_states.num_computed_tokens.gpu,
                all_token_ids,
                all_token_ids.stride(0),
                batch.num_reqs,
                DEPTH=depth,
                BLOCK_DEPTH=triton.next_power_of_2(depth),
            )
        model_inputs["lookback_token_ids"] = window
        if self._engram_graph_inputs is not None and self._cg_mode in (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE):
            graph_inputs = self._engram_graph_inputs
            query = graph_inputs["engram_query_start_loc"]
            valid_tokens = 0 if dummy else batch.num_tokens
            query.fill_(valid_tokens)
            if not dummy:
                query[: batch.num_reqs + 1].copy_(batch.query_start_loc[: batch.num_reqs + 1])
            graph_inputs["engram_valid_token_count"].fill_(valid_tokens)
            model_inputs.update(graph_inputs)
            # Replay reads these buffers directly, bypassing the model pre-hook.
            return model_inputs
        # Collective lookups defer these inputs to the model's forward hook.
        self._engram_inputs = {
            "input_ids": batch.input_ids[: batch.num_tokens],
            "positions": batch.positions[: batch.num_tokens],
            "padded_tokens": input_batch.num_tokens_after_padding,
            "lookback_token_ids": window,
            "query_start_loc": None if dummy else batch.query_start_loc[: batch.num_reqs + 1],
            "cg_mode": self._cg_mode,
            "force_dummy": dummy,
            "token_indices": token_indices,
        }
        ssd_early = getattr(self.model, "engram_ssd_early_inputs", False) is True
        if ssd_early and not dummy and getattr(batch, "num_admitted_draft_tokens", None) is not None:
            # Adaptive verification packs the admitted draft IDs on-device;
            # num_tokens can remain the scheduler's upper bound.
            self._engram_inputs["valid_token_count"] = batch.query_start_loc[batch.num_reqs : batch.num_reqs + 1]
        if getattr(self.model, "engram_prefill_lookahead", False) is True:
            key, lookahead = self._plan_prefill_lookahead(
                batch, req_states, dummy, input_batch.num_tokens_after_padding
            )
            self._engram_inputs.update(prefill_key=key, prefill_next=lookahead)
        if ssd_early:
            model_inputs.update(self.prepare_engram())
        else:
            model_inputs.update(self.model.prepare_engram_graph_inputs(input_batch.num_tokens_after_padding))
        return model_inputs

    def _plan_prefill_lookahead(self, batch, req_states, dummy, padded_tokens):
        # All PCP peers plan from the same global batch. Any mixed batch or
        # changed scheduler boundary will fall back to its demand lookup.
        if (
            dummy
            or self._cg_mode != CUDAGraphMode.NONE
            or batch.num_reqs != 1
            or not batch.is_prefilling_np[0]
            or batch.num_draft_tokens
        ):
            return None, None
        as_decode = getattr(batch, "prefill_runs_as_decode_np", None)
        if as_decode is not None and as_decode[0]:
            return None, None
        req_index = int(batch.idx_mapping_np[0])
        start = int(batch.num_computed_tokens_np[0])
        size = int(batch.num_scheduled_tokens[0])
        end = start + size
        prompt_end = int(req_states.prompt_len.np[req_index])
        if size <= 0 or start != int(batch.num_computed_prefill_tokens_np[0]) or end > prompt_end:
            return None, None
        request = (batch.req_ids[0], int(self._prefill_request_versions[req_index]))
        key = (*request, start, end, padded_tokens)
        if end == prompt_end:
            return key, None
        next_end = min(end + size, prompt_end)
        next_size = next_end - end
        if self.pcp_manager is None:
            segments, padded_tokens = (slice(0, next_size),), next_size
        else:
            segments, padded_tokens = self.pcp_manager.prefill_lookahead_layout(next_size)
        return key, PrefillLookahead(
            (*request, end, next_end, padded_tokens),
            req_states.all_token_ids.gpu[req_index],
            segments,
            padded_tokens,
        )

    def prepare_engram_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        self._early_ssd_inputs = None
        self._engram_inputs = None
        model_inputs: dict[str, Any] = {}
        window = self.lookback_token_ids
        if window is not None:
            # The captured graph reads this buffer; replays refill it in place.
            window.fill_(-1)
            model_inputs["lookback_token_ids"] = window
            if self._engram_graph_inputs is not None:
                for buffer in self._engram_graph_inputs.values():
                    buffer.zero_()
                model_inputs.update(self._engram_graph_inputs)
                return model_inputs
            prime_engram = getattr(self.model, "prime_engram_v2_graph_inputs", None)
            if prime_engram is not None:
                model_inputs.update(prime_engram(num_tokens))
        return model_inputs

    def _prepare_engram_before_forward(self, model, args, kwargs) -> None:
        if self.has_pending_engram:
            kwargs.update(self.prepare_engram())

    @property
    def has_pending_engram(self) -> bool:
        return self._engram_inputs is not None

    def prepare_engram(self) -> dict[str, Any]:
        """Refresh buffers once inside eager forward or before FULL replay."""
        assert self._engram_inputs is not None
        model_inputs = self.model.prepare_engram_inputs(**self._engram_inputs)
        self._engram_inputs = None
        return model_inputs
