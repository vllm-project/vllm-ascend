#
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

"""Two-pass Qwen3.6 residual drafting on Ascend Model Runner V2."""

from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as _dflash2_spec
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    prepare_prefill_inputs,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import (
    AscendDFlash2Speculator,
)
from vllm_ascend.worker.v2.spec_decode.dmtp2.aclgraph import (
    DMTPDFlashGraphManager,
    DMTPFirstTokenGraphManager,
    DMTPResidualGraphManager,
)


class AscendDMTP2Speculator(AscendDFlash2Speculator):
    """D-MTP2 drafter: frozen-MTP first token + DFlash2 continuation."""

    _speculator_name = "DMTP2"
    uses_target_seq_lens_cpu_for_fia = True
    t1_graph: DMTPFirstTokenGraphManager | None = None
    use_dflash_attention = False

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)

        if self.num_speculative_steps < 2:
            raise ValueError(
                "D-MTP2 needs num_speculative_tokens >= 2 (T1 + at least one "
                f"DFlash2 slot); got {self.num_speculative_steps}."
            )
        if self.enable_adaptive_verification:
            raise NotImplementedError("D-MTP2 does not support adaptive verification yet.")
        if self.use_draft_logits:
            raise NotImplementedError("D-MTP2 only supports draft_sample_method='greedy' for now.")
        if self.num_query_per_req != self.num_speculative_steps + 1:
            raise ValueError("The Qwen3.6 residual draft requires an anchor followed by one query per proposal")
        if self.context_kv_only:
            raise NotImplementedError("DMTP requires the native MTP cache to advance on every prefill")
        parallel = vllm_config.parallel_config
        if parallel.pipeline_parallel_size != 1:
            raise NotImplementedError("DMTP needs the target embedding, final residual, and LM head on each draft rank")
        if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
            raise NotImplementedError("DMTP requires full target sequences on each draft rank")
        if vllm_config.parallel_config.data_parallel_size > 1:
            raise NotImplementedError(
                "D-MTP2's MTP pass does not synchronize token counts across data-parallel ranks yet."
            )
        if vllm_config.parallel_config.use_ubatching:
            raise NotImplementedError("D-MTP2 cannot reuse the target attention metadata with ubatching enabled.")
        if vllm_config.parallel_config.enable_eplb:
            raise NotImplementedError("D-MTP2 does not prepare EPLB state for the frozen MTP MoE forward yet.")

        # Dual-anchor layout: slot 0 is the bonus anchor, slot 1 is T1, and only
        # the remaining block slots are drafted by the DFlash2 pass.
        self.num_sample_steps = self.num_speculative_steps - 1

        # The base constructor sized this for ``num_speculative_steps``; the
        # re-indexed sample buffers carry one fewer step, and the walk kernel
        # strides by ``self.num_steps``.
        self.candidate_sampler = _dflash2_spec.CandidateSampler(
            self.max_num_reqs, self.num_sample_steps, self.top_k, device
        )

        self._fusion_rows = (
            torch.arange(self.max_num_reqs, dtype=torch.int64, device=device) * self.num_query_per_req + 1
        )
        self.t1_tokens = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        self.t1_hidden = torch.zeros(self.max_num_reqs, self.hidden_size, dtype=self.dtype, device=device)
        self.walk_tokens = torch.zeros(
            self.max_num_reqs,
            self.num_sample_steps,
            dtype=torch.int64,
            device=device,
        )
        self.mtp_last_token_indices = torch.zeros(self.max_num_reqs, dtype=torch.int64, device=device)
        # prepare_prefill_inputs resets this scratch to 0 every call.
        self._mtp_step_scratch = torch.zeros((), dtype=torch.int64, device=device)

    # -- bring-up ---------------------------------------------------------

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        self.t1_graph = None
        mode = get_ascend_config().draft_attention_mode
        self.use_dflash_attention = mode == "dflash"
        logger.info_once("DMTP2 draft_attention_mode=%s", mode)
        if (
            self.speculative_config.enforce_eager
            or cudagraph_mode.decode_mode() != CUDAGraphMode.FULL
            or self.attn_cg_support.min_cg_support.value < AttentionCGSupport.UNIFORM_BATCH.value
        ):
            super().init_cudagraph_manager(CUDAGraphMode.NONE)
            return
        if self.use_dflash_attention:
            self.query_cudagraph_manager = DMTPDFlashGraphManager(self)
        else:
            self.query_cudagraph_manager = DMTPResidualGraphManager(self)
        if not self.query_cudagraph_manager.needs_capture():
            return
        if not self.use_dflash_attention:
            # Only the anchor path rebuilds its window entirely on device.
            self.supports_decode_metadata_update = True
        names = set(self.model._mtp_attn_layer_names())
        if all(self.attn_backends.get(name) in (AscendAttentionBackend, AscendFlashAttentionBackend) for name in names):
            self.t1_graph = DMTPFirstTokenGraphManager(self, names)

    def capture(self) -> None:
        if self.t1_graph is not None:
            self.mtp_last_token_indices.zero_()
            self.t1_graph.capture_t1(self)
        super().capture()

    def _prepare_graph_forward(self, num_reqs, attn_metadata):
        if self.use_dflash_attention:
            return super()._prepare_graph_forward(num_reqs, attn_metadata)
        # Keep upstream's hidden fusion, rejection-adjusted anchor and context
        # KV stores. Residual attention does not consume its FIA/FA query plan.
        super()._prepare_graph_forward(num_reqs, None)
        for groups in self.attn_groups:
            for group in groups:
                table = self.block_tables.input_block_tables[group.kv_cache_group_id][:num_reqs]
                pages = group.map_to_kernel_block_table(table)
                for name in group.layer_names:
                    attn_metadata[name].block_tables = pages

    def _capture_t1(self, num_reqs, num_tokens, metadata, slots, num_tokens_across_dp, cg_mode):
        self._run_t1(
            self.input_buffers.input_ids[:num_tokens],
            self.input_buffers.positions[:num_tokens],
            self.hidden_states[:num_tokens],
            self.mtp_last_token_indices[:num_reqs],
            metadata,
            slots,
            cg_mode=cg_mode,
            capture_t1=True,
        )

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        model = super().load_draft_model(target_model, target_attn_layer_names)
        target_lm = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        target_inner = getattr(target_lm, "model", target_lm)
        embedding = target_inner.embed_tokens
        if model.model.embed_tokens is not getattr(embedding, "base_layer", embedding):
            raise ValueError("Standalone T1 residual draft requires the target token embedding")
        head = getattr(target_lm, "lm_head", None) or getattr(target_model, "lm_head", None)
        if head is None or model.lm_head is not head:
            raise ValueError("Standalone T1 residual draft requires the target LM head")

        # MRV2 has configured the target's auxiliary taps and built the
        # draft FC for exactly those taps. Add the final decoder residual
        # on the target only, before warmup / target graph capture.
        trunk_layers = get_eagle3_aux_layers_from_config(self.speculative_config) or ()
        final_layer = model.config.num_target_layers
        if (
            not trunk_layers
            or tuple(sorted(set(trunk_layers))) != tuple(trunk_layers)
            or not all(0 <= layer <= final_layer for layer in trunk_layers)
        ):
            raise ValueError(f"Invalid DMTP trunk capture layers {trunk_layers} for target depth {final_layer}")
        self.num_trunk_captures = len(trunk_layers)
        capture_layers = trunk_layers if final_layer in trunk_layers else (*trunk_layers, final_layer)
        self.num_target_captures = len(capture_layers)
        target_model.set_aux_hidden_state_layers(capture_layers)
        # The MTP block embeds the shifted target tokens with the verifier's
        # embedding, which the draft already shares with the target.
        model.mtp.embed_tokens = model.model.embed_tokens
        return model

    # -- MTP first-token pass ---------------------------------------------

    @torch.inference_mode()
    def _propose_t1(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],  # noqa: ARG002
        slot_mappings: dict[str, torch.Tensor],  # noqa: ARG002
        last_hidden_states: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
    ) -> None:
        """Run the frozen MTP block over the target batch.

        Keeps the MTP KV cache in sync and proposes T1 (+ ``h_MTP``) for every
        request. Runs before ``prepare_dflash_inputs``, which overwrites the
        draft input buffers.
        """
        num_reqs = input_batch.num_reqs
        num_tokens_padded = input_batch.num_tokens_after_padding

        # Shift the target tokens one position left inside each request's
        # query segment and record its last valid row. Writes the draft input
        # buffers, which ``prepare_dflash_inputs`` refills for the DFlash2
        # pass immediately after.
        prepare_prefill_inputs(
            self.mtp_last_token_indices,
            self._mtp_step_scratch,
            self.input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            self.max_num_reqs,
        )
        mtp_ids = self.input_buffers.input_ids[:num_tokens_padded]
        mtp_positions = self.input_buffers.positions[:num_tokens_padded]

        graph_desc = self.t1_graph.match(input_batch) if self.t1_graph is not None else None
        batch_desc = graph_desc or BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens_padded,
            num_reqs=num_reqs,
        )
        # The MTP block sees the target batch, so its metadata follows the
        # target's variable-length query layout rather than the draft's
        # uniform 1+N one.
        self.draft_max_seq_len = self.max_model_len
        mtp_attn_metadata = None
        if graph_desc is not None and not self.t1_graph.graphs[graph_desc].tasks:
            # Device-only FA replans from live lengths inside the captured graph.
            # Refresh any manager-to-kernel page mapping before replay.
            self._map_kernel_block_tables()
        else:
            prefill_flags = self.draft_is_prefilling[:num_reqs]
            prefill_flags.copy_(torch.as_tensor(input_batch.is_prefilling_np))
            try:
                mtp_attn_metadata = self._build_attn_metadata(
                    num_reqs=num_reqs,
                    batch_desc=batch_desc,
                    query_start_loc_np=input_batch.query_start_loc_np,
                    seq_lens_cpu_upper_bound=input_batch.seq_lens_cpu_upper_bound,
                    # prepare_prefill_inputs copies target KV lengths verbatim.
                    # Rejections shorten the query, not this length.
                    dmtp_seq_lens_cpu=getattr(input_batch, "dmtp_seq_lens_cpu", None),
                    step=0,
                    causal=True,
                )
            finally:
                # DFlash builds decode metadata for its own uniform query block.
                prefill_flags.zero_()
        if graph_desc is not None:
            # The trunk repopulates this persistent buffer after T1 completes.
            self.hidden_states[:num_tokens_padded].copy_(last_hidden_states[:num_tokens_padded])
            self.t1_graph.replay_t1(graph_desc, mtp_attn_metadata)
            return

        mtp_slot_mappings = build_slot_mappings_by_layer(
            self.block_tables.slot_mappings[:, :num_tokens_padded],
            self.kv_cache_config,
        )
        self._run_t1(
            mtp_ids,
            mtp_positions,
            last_hidden_states[:num_tokens_padded],
            self.mtp_last_token_indices[:num_reqs],
            mtp_attn_metadata,
            mtp_slot_mappings,
        )

    def _run_t1(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        rows: torch.Tensor,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        *,
        cg_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        capture_t1: bool = False,
    ) -> None:
        num_tokens = input_ids.shape[0]
        num_reqs = rows.shape[0]
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cg_mode,
            slot_mapping=slot_mappings,
            batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
        ):
            if capture_t1:
                # The native MTP entry bypasses ModelWithContext.forward.
                _EXTRA_CTX.is_draft_model = True
                _EXTRA_CTX.is_draft_model_prefill = True
                _EXTRA_CTX.capturing = torch.npu.is_current_stream_capturing()
            mtp_hidden = self.model.mtp_forward(input_ids=input_ids, positions=positions, hidden_states=hidden_states)

        h_mtp = mtp_hidden[rows]
        self.t1_hidden[:num_reqs] = h_mtp
        t1_logits = self.model.compute_t1_logits(h_mtp)
        self.t1_tokens[:num_reqs] = t1_logits.argmax(dim=-1)

    @torch.inference_mode()
    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        if aux_hidden_states is None or len(aux_hidden_states) != self.num_target_captures:
            raise ValueError(
                f"Expected {self.num_target_captures} DMTP target captures including the final pre-norm residual"
            )
        # vLLM emits captures in decoder execution order. If the trunk
        # already uses the final layer, both consumers share that tensor.
        mtp_input = aux_hidden_states[-1]
        aux_hidden_states = aux_hidden_states[: self.num_trunk_captures]
        if dummy_run and is_profile and skip_attn_for_dummy_run:
            # MRV2 profiles before KV allocation. Its synthetic target batch has
            # valid token IDs, positions and one last query row per request.
            # A metadata-free forward uses the attention backend's profile path.
            num_tokens = input_batch.num_tokens_after_padding
            self._run_t1(
                input_batch.input_ids[:num_tokens],
                input_batch.positions[:num_tokens],
                mtp_input[:num_tokens],
                input_batch.logits_indices[:num_reqs],
                attn_metadata=None,
                slot_mappings=None,
            )
        elif dummy_run and not is_profile:
            self.t1_tokens[:num_reqs] = self.parallel_drafting_token_id
            self.t1_hidden[:num_reqs].zero_()
        else:
            # Runs even when no drafts are needed this step: the MTP KV cache
            # must stay in sync with the accepted tokens.
            self._propose_t1(
                input_batch,
                attn_metadata,
                slot_mappings,
                mtp_input,
                num_sampled,
                num_rejected,
                last_sampled,
                next_prefill_tokens,
            )
        # DFlash caches only replay metadata. DMTP dispatch also needs the live
        # prefill flag and sequence bounds to reject clipped or mixed batches.
        self.input_batch = input_batch
        return super().propose(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            temperature,
            seeds,
            dp_sync_state=dp_sync_state,
            dummy_run=dummy_run,
            skip_attn_for_dummy_run=skip_attn_for_dummy_run,
            mm_inputs=mm_inputs,
            is_profile=is_profile,
            num_speculative_tokens=num_speculative_tokens,
        )

    # -- DFlash2 pass with T1 injected -------------------------------------

    def _dmtp_sample_buffers(self, num_reqs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-index the kernel-produced sample buffers from slots 1..N to 2..N.

        ``prepare_dflash_inputs`` numbers the sampled slots ``1 + k`` for
        ``k in [0, N)``. DMTP2 drafts only ``N - 1`` of them (slot 1 is the
        externally proposed T1), so the first entry of every request is
        dropped -- the pinned kernel has no ``first_draft_offset`` switch.
        """
        base = torch.arange(num_reqs, device=self.device) * self.num_speculative_steps
        src = (base[:, None] + torch.arange(1, self.num_speculative_steps, device=self.device)[None, :]).reshape(-1)
        return (
            self.sample_indices[src],
            self.sample_pos[src],
            self.sample_idx_mapping[src],
        )

    @torch.inference_mode()
    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        num_query_tokens = num_reqs * self.num_query_per_req
        input_ids = self.input_buffers.input_ids
        t1 = self.t1_tokens[:num_reqs]

        # Inject T1 into slot 1 of every block (prepare_dflash_inputs wrote the
        # mask token there) and add the fusion residual to its embedding.
        input_ids[1 : num_query_tokens : self.num_query_per_req] = t1
        inputs_embeds = self.model.embed_input_ids(input_ids[:num_tokens_padded])
        fusion_rows = self._fusion_rows[:num_reqs]
        inputs_embeds[fusion_rows] = self.model.fuse_t1_embedding(
            inputs_embeds[fusion_rows], self.t1_hidden[:num_reqs]
        ).to(inputs_embeds.dtype)

        last_hidden_states = self._run_model_with_embeds(
            num_tokens_padded,
            inputs_embeds,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )

        sample_indices, sample_pos, sample_idx_mapping = self._dmtp_sample_buffers(num_reqs)
        hidden_states = last_hidden_states[sample_indices].view(num_reqs, self.num_sample_steps, -1)
        candidate_ids, unary_logits = self.model.compute_candidates(hidden_states.flatten(0, 1))
        candidate_ids = candidate_ids.view(num_reqs, self.num_sample_steps, self.top_k)
        unary_logits = unary_logits.view_as(candidate_ids)
        scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)
        self.candidate_sampler.sample(
            candidate_ids,
            scores,
            num_reqs,
            sample_pos,
            sample_idx_mapping,
            self.temperature,
            self.seeds,
            self.walk_tokens,
            None,  # draft_logits: greedy-only
            self.use_fp64_gumbel,
        )
        self.draft_tokens[:num_reqs, 0] = t1
        self.draft_tokens[:num_reqs, 1:] = self.walk_tokens[:num_reqs]

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """Selector scores seeded with T1 as the first predecessor.

        DFlash2 seeds the walk from the anchor; DMTP2's first walked slot
        follows the MTP-proposed T1, so the predecessor column is T1.
        """
        t1 = self.t1_tokens[: candidate_ids.shape[0]]
        return self.model.model.candidate_selector(candidate_ids, unary_logits, hidden_states, t1)

    @torch.inference_mode()
    def _run_model_with_embeds(
        self,
        num_tokens: int,
        inputs_embeds: torch.Tensor,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> torch.Tensor:
        batch_descriptor = BatchDescriptor(num_tokens=num_tokens)
        with set_forward_context(
            attn_metadata,
            self.vllm_config,
            num_tokens=num_tokens,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            num_tokens_across_dp=num_tokens_across_dp,
            slot_mapping=slot_mappings,
            batch_descriptor=batch_descriptor,
        ):
            return self.model(
                input_ids=self.input_buffers.input_ids[:num_tokens],
                positions=self.input_buffers.positions[:num_tokens],
                inputs_embeds=inputs_embeds,
            )
