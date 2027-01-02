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
from vllm.triton_utils import triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.models.deepseek_v41.decoder_replay_state import DecoderReplayInputs, DecoderReplayState
from vllm_ascend.ops.triton.engram_replayed_slots import (
    _PAD_V2_REPLAYED_SLOTS_BLOCK,
    _PAD_V2_REPLAYED_SLOTS_KERNEL,
    register_pad_v2_replayed_slots_warmup,
)
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.model_states.default import AscendModelState, PostKVWarmupContext, ReplayAttnMetadata

_MISSING = object()


class EngramModelState(AscendModelState):
    """AscendModelState plus the engram lookback window and overlapped lookups.

    The engram n-gram hash needs the ids of the ``depth`` tokens preceding
    each request's chunk start. The runner keeps the full token history on
    device, so the window is gathered there every step. Lookup rows are then
    produced inside the forward context on the model's auxiliary stream:
    ``prepare_engram_inputs`` (with this step's ``cg_mode``) publishes
    persistent buffers plus ready events the model waits on (see
    ``DeepseekV41Model``).
    """

    _engram_graph_inputs: dict[str, torch.Tensor] | None = None
    _engram_inputs: dict[str, Any] | None = None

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
            self._engram_inputs = None
            self.model.retire_engram_lookups(reset_events=failed)
        finally:
            super().finish_execution(failed=failed)

    @staticmethod
    def _compute_replay_group_layout(
        kv_cache_config: KVCacheConfig,
    ) -> tuple[int, list[int]]:
        groups = kv_cache_config.kv_cache_groups
        return (
            max((int(group.prefix_replay_tokens) for group in groups), default=0),
            [i for i, group in enumerate(groups) if group.prefix_cacheable],
        )

    def _can_produce_prefix_replay(self) -> bool:
        """Whether this engine configuration can ever trigger prefix replay.

        The scheduler only calls ``_mark_prefix_replay`` (which sets
        ``request.replay_start > 0``) on local prefix-cache hits
        (``cache_config.enable_prefix_caching=True``) or external KV connector
        loads (``kv_transfer_config is not None``, including async remote KV
        loads when local prefix caching is disabled). Conservatively keep
        warmup enabled unless both routes are explicitly disabled.
        """
        vllm_config = getattr(self, "vllm_config", None)
        if vllm_config is None:
            return True
        cache_config = getattr(vllm_config, "cache_config", None)
        enable_prefix_caching = (
            _MISSING if cache_config is None else getattr(cache_config, "enable_prefix_caching", _MISSING)
        )
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", _MISSING)
        return enable_prefix_caching is not False or kv_transfer_config is not None

    def register_post_kv_warmup(self, context: PostKVWarmupContext) -> int:
        """Register Engram post-KV Triton kernels for startup JIT warmup.

        Covers both local ``slot_mappings`` and PCP ``_global_batch_slot_mappings``
        when present without allocating any device tensors. Skips registration
        when neither local prefix caching nor an external KV transfer connector
        is enabled, since ``request.replay_start`` can never be set.
        """
        registered = super().register_post_kv_warmup(context)
        if not self._can_produce_prefix_replay():
            return registered
        if self._replay_groups is not None:
            replay_window, cacheable_groups = self._replay_groups
            num_groups = cacheable_groups.numel()
        elif context.kv_cache_config is not None:
            replay_window, cacheable_indices = self._compute_replay_group_layout(context.kv_cache_config)
            num_groups = len(cacheable_indices)
        else:
            return registered

        if replay_window <= 0 or num_groups <= 0:
            return registered

        slot_mappings = getattr(context.block_tables, "slot_mappings", None)
        positions = getattr(context.input_buffers, "positions", None)
        if positions is None:
            return registered

        # ``group_stride`` is marked ``do_not_specialize``, so valid 2D layouts
        # sharing a dtype map to the same CompileKey and only register once.
        layouts: dict[torch.dtype, int] = {}
        for candidate in (
            slot_mappings,
            getattr(self.pcp_manager, "_global_batch_slot_mappings", None) if self.pcp_manager is not None else None,
        ):
            if candidate is not None and candidate.ndim >= 2:
                group_stride = int(candidate.stride(0))
                if group_stride > 0 and candidate.dtype not in layouts:
                    layouts[candidate.dtype] = group_stride

        if not layouts:
            return registered

        positions_dtype = positions.dtype
        for slot_mappings_dtype, group_stride in layouts.items():
            registered += int(
                register_pad_v2_replayed_slots_warmup(
                    slot_mappings_dtype=slot_mappings_dtype,
                    group_stride=group_stride,
                    positions_dtype=positions_dtype,
                    replay_window=replay_window,
                    num_groups=num_groups,
                )
            )
        return registered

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
            replay_window, cacheable_group_indices = self._compute_replay_group_layout(kv_cache_config)
            self._replay_groups = (
                replay_window,
                torch.tensor(
                    cacheable_group_indices,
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
                _PAD_V2_REPLAYED_SLOTS_KERNEL(
                    pcp_context.global_slot_mappings,
                    cacheable_groups,
                    global_batch.query_start_loc,
                    global_batch.positions,
                    self._global_replay_start.gpu,
                    replay_window=replay_window,
                    pad_slot_id=PAD_SLOT_ID,
                    NUM_GROUPS=cacheable_groups.numel(),
                    BLOCK=_PAD_V2_REPLAYED_SLOTS_BLOCK,
                    num_reqs=global_reqs,
                )
                self.pcp_manager.refresh_gathered_slot_mappings(slot_mappings)
        elif replay_window > 0 and has_replay and cacheable_groups.numel() > 0:
            assert replay_start is not None
            _PAD_V2_REPLAYED_SLOTS_KERNEL(
                slot_mappings,
                cacheable_groups,
                input_batch.query_start_loc,
                input_batch.positions,
                replay_start,
                replay_window=replay_window,
                pad_slot_id=PAD_SLOT_ID,
                NUM_GROUPS=cacheable_groups.numel(),
                BLOCK=_PAD_V2_REPLAYED_SLOTS_BLOCK,
                num_reqs=num_reqs,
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

    def prepare_engram_inputs(self, input_batch: AscendInputBatch, req_states) -> dict[str, Any]:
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
        # DP lookup needs the forward context, which is not established yet.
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
        model_inputs.update(self.model.prepare_engram_graph_inputs(input_batch.num_tokens_after_padding))
        return model_inputs

    def prepare_engram_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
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
        """Refresh buffers once inside eager forward or before graph replay."""
        assert self._engram_inputs is not None
        model_inputs = self.model.prepare_engram_inputs(**self._engram_inputs)
        self._engram_inputs = None
        return model_inputs
