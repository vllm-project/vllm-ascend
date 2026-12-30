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

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.models.deepseek_v41.decoder_replay_state import (
    DecoderReplayInputs,
    DecoderReplayState,
    replay_tp_pad,
)
from vllm_ascend.worker.v2.input_batch import AscendInputBatch
from vllm_ascend.worker.v2.model_states.default import AscendModelState, ReplayAttnMetadata

if TYPE_CHECKING:
    from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers


def _max_prefill_capture_tokens(compilation) -> int:
    max_prefill_capture = getattr(compilation, "max_prefill_cudagraph_capture_tokens", None)
    if max_prefill_capture is None:
        prefill_sizes = getattr(compilation, "prefill_cudagraph_capture_token_sizes", None)
        if prefill_sizes is not None:
            max_prefill_capture = max(prefill_sizes) if prefill_sizes else 0
        else:
            max_prefill_capture = compilation.max_cudagraph_capture_size or 0
    return max_prefill_capture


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

    def _initialize_replay_trim_threshold(self, layers: "AscendDecoderReplayLayers") -> None:
        """Let PIECEWISE model graphs this wide break out to the replay batch.

        Only breakable capture has a graph break, and only a break lets the tail
        run at a token count the graph was not captured at. The threshold has to
        clear the replay window, or the replay batch is the batch it trims.

        Prefill context parallelism is excluded: it rewrites
        `num_tokens_after_padding` from the global request count and the
        uniform token count, so it no longer follows the graph's
        `batch_descriptor.num_tokens`. The break decision reads that descriptor
        at capture and the padded count at run time, so under PCP the two could
        disagree about breaking out.

        Data parallelism is excluded too: a replay graph is captured at its
        bucket width, while the token counts shared across DP ranks still hold
        the unpadded replay width. Agreeing on a bucket across ranks is not
        implemented, so DP keeps the pre-existing eager replay behavior.

        Expert parallel MoE is gated when the MoE communication selector would
        pick AlltoAllV for the widest captured width: its dynamic dispatch
        synchronizes on the host and cannot run inside an ACL graph replay.
        Asking `select_moe_comm_method` for that width uses the real MC2
        capacity and the current hardware policy, rather than a bare
        `512 * tp` ceiling; MC2, Fused MC2 and AllGather remain graph-safe.
        `enable_expert_parallel` is checked on its own because DP=1 does not
        mean there is no EP MoE.

        The replay graph captures an `input_ids` buffer; a None input id is not
        equivalent to a zero-filled one for token-id based routing. The runner
        only keeps raw input ids on non-first PP ranks (and when inputs_embeds
        are supplied) when the model declares `requires_raw_input_tokens`, so
        require that declaration instead of restricting PP to the first rank.

        Vision models on MegaMoE pass an extra per-token image token mask to the
        replay layers, so their steps have five inputs and the four-input replay
        graphs never run. PIECEWISE trimming and the dedicated replay graphs are
        disabled for those configurations, while the existing eager bounded
        replay path is preserved.
        """
        from vllm_ascend.ascend_forward_context import MoECommType, select_moe_comm_method
        from vllm_ascend.models.deepseek_v41.decoder_replay_layers import supports_replay_graph_mode

        compilation = self.vllm_config.compilation_config
        parallel = self.vllm_config.parallel_config
        model = getattr(self, "model", None)
        if (
            not compilation.cudagraph_decoder_replay
            or not compilation.cudagraph_mode.has_piecewise_cudagraphs()
            or not supports_replay_graph_mode(compilation)
            or parallel.prefill_context_parallel_size > 1
            or parallel.data_parallel_size > 1
            or getattr(layers, "image_token_mask_replay", False)
            or not bool(getattr(model, "requires_raw_input_tokens", False))
            or self.vllm_config.lora_config is not None
            or self.vllm_config.model_config.enable_prompt_embeds
        ):
            return

        max_capture = getattr(compilation, "max_cudagraph_capture_size", None) or 0
        max_prefill_capture = _max_prefill_capture_tokens(compilation)
        configured_replay = getattr(compilation, "decoder_replay_cudagraph_capture_sizes", None)
        if configured_replay:
            max_replay = max(configured_replay)
        else:
            scheduler = getattr(self.vllm_config, "scheduler_config", None)
            max_replay = min(
                max_capture,
                getattr(scheduler, "max_num_batched_tokens", 0),
                getattr(self, "max_num_reqs", 0) * layers.window,
            )
        captured_width = max(max_prefill_capture, max_replay)
        if getattr(parallel, "enable_expert_parallel", False):
            comm_type = select_moe_comm_method(captured_width, self.vllm_config)
            if comm_type is None or comm_type == MoECommType.ALLTOALL:
                logger.warning_once(
                    "Decoder bounded replay is disabled: EP MoE selects %s for captured width %d, "
                    "so PIECEWISE trimming and dedicated replay graphs stay off.",
                    comm_type,
                    captured_width,
                )
                return
        # TODO(#19286): give the EP MoE custom ops a graph break and choose the
        # communication method from the replay bucket width, then drop the
        # AlltoAllV/None gate.
        # TODO: agree on a replay bucket across DP ranks (upstream's
        # _agree_across_dp flow) before enabling the feature under DP.
        # TODO: measure a per-hardware default for decoder_replay_trim_threshold
        # (A3/A5 and deployment shapes); upstream's default is 768.
        threshold = compilation.decoder_replay_trim_threshold
        if threshold is None:
            return
        if threshold <= layers.window:
            raise ValueError(
                f"decoder_replay_trim_threshold must exceed the replay window of {layers.window} "
                "tokens: smaller graphs have nothing to trim"
            )
        layers.trim_threshold = threshold
        logger.info_once(
            "Decoder bounded replay trims PIECEWISE graphs of %d tokens or more.",
            threshold,
        )

    def capture_inner_cudagraphs(
        self,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        stream=None,
    ) -> None:
        """Capture the replay tail's per-bucket ACL graphs.

        Runs after the model graphs are captured. It normally uses their capture
        stream so a replay graph shares the graph pool's free blocks; early
        auxiliary outputs get a separate graph pool.
        """
        from vllm_ascend.models.deepseek_v41.decoder_replay_aclgraph import (
            DecoderReplayAclGraphManager,
            replay_capture_sizes,
        )

        state = self.decoder_replay_state
        if state is None or state.layers is None:
            return
        layers = state.layers
        if layers.trim_threshold is None:
            return
        if getattr(layers, "image_token_mask_replay", False):
            # The replay layers take a fifth input for these steps, so the
            # four-input replay graphs cannot run. Skip the capture instead of
            # preparing graph buckets the eager break will not replay.
            logger.info_once(
                "Ascend decoder replay graphs are disabled: the model passes an image token mask to the replay layers."
            )
            return
        compilation = self.vllm_config.compilation_config
        sizes = replay_capture_sizes(
            window=layers.window,
            max_num_seqs=self.max_num_reqs,
            max_num_batched_tokens=self.vllm_config.scheduler_config.max_num_batched_tokens,
            max_cudagraph_capture_size=compilation.max_cudagraph_capture_size,
            configured=compilation.decoder_replay_cudagraph_capture_sizes,
            tp_pad=replay_tp_pad(self.vllm_config),
        )
        if not sizes:
            return
        # A PIECEWISE break only happens in token-keyed (prefill/mixed) graphs, so
        # the widest graph that can break is the largest prefill capture size.
        # The global max may belong to the FULL decode graphs when prefill and
        # decode have separate capture ranges.
        max_prefill_capture = _max_prefill_capture_tokens(compilation)
        if (
            max_prefill_capture < layers.trim_threshold
            and self.vllm_config.scheduler_config.max_num_batched_tokens <= max_prefill_capture
        ):
            # No PIECEWISE graph reaches the break threshold and every batch that
            # can be trimmed (a prefill or mixed batch) fits a captured graph, so
            # neither a break nor an eager replay batch can select these graphs;
            # skip the capture instead of paying for graphs that are never used.
            # Keep the graphs when eager prefill steps can exceed the prefill
            # capture range: those steps replay them regardless of the threshold,
            # so a threshold-only "off" configuration still uses the inner graphs
            # for eager prefills.
            logger.info_once(
                "Decoder bounded replay: no captured prefill graph (%d tokens) reaches the trim threshold (%d)",
                max_prefill_capture,
                layers.trim_threshold,
            )
            return
        manager = DecoderReplayAclGraphManager(
            self.vllm_config,
            self.device,
            layers,
            sizes,
            ids_dtype=input_buffers.input_ids.dtype,
        )

        def prepare(bucket: int):
            num_reqs = min(bucket, self.max_num_reqs)
            batch = AscendInputBatch.make_dummy(num_reqs, bucket, input_buffers)
            inputs = DecoderReplayInputs(
                batch,
                block_tables.get_dummy_block_tables(num_reqs),
                block_tables.get_dummy_slot_mappings(bucket),
                attn_groups,
                torch.zeros(num_reqs, dtype=torch.int32, device=self.device),
            )
            state.prepare_capture(inputs, bucket)
            return lambda mode: state.forward_context(cudagraph_runtime_mode=mode)

        try:
            manager.capture_replay_graphs(prepare, stream)
        finally:
            layers.rows = None
            layers.context_factory = None
            layers.num_padded_rows = None
        state.graphs = manager
        if manager.sizes:
            logger.info_once("Captured decoder replay ACL graphs for buckets %s.", tuple(manager.sizes))

    def _initialize_decoder_replay(self) -> None:
        # Engram uses the model-specific replay state instead of preparing
        # a second replay batch in AscendModelState.
        self.decoder_replay = None
        # Engram replaces where the replay batch is prepared, not the trim gate:
        # `DecoderReplayState.prepare` prepares the batch for a PIECEWISE graph that
        # breaks out, and the layers still need the threshold that decides it.
        layers = getattr(self.model, "decoder_replay_layers", None)
        if layers is not None:
            self._initialize_replay_trim_threshold(layers)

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
        # A PIECEWISE break rebuilds the decoder replay metadata from the device
        # replay_start buffer, so it has to carry this step's boundaries even
        # when no request replays from the prefix cache: the buffer may still
        # hold a previous step's replay_start for the same request slot. Only a
        # graph that actually breaks out reads that metadata; smaller graphs and
        # configurations whose replay optimization is gated off need no upload.
        replay_layers = getattr(self.decoder_replay_state, "layers", None)
        breaks_out = (
            cudagraph_mode == CUDAGraphMode.PIECEWISE
            and replay_layers is not None
            and replay_layers.graph_uses_replay_batch(input_batch.num_tokens_after_padding)
        )
        needs_decoder_replay_upload = self.decoder_replay_state is not None and (
            self.decoder_replay_state.slots is None
            or (
                not for_capture
                and (cudagraph_mode == CUDAGraphMode.NONE or (cudagraph_mode == CUDAGraphMode.PIECEWISE and breaks_out))
            )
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
