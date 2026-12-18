# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash model state."""

from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.models.hy_v4_flash.config import (
    uses_eager_prefill_fusions,
    uses_prefill_ops,
)
from vllm_ascend.utils import lmhead_tp_enable

from .engram import FlashModelState as TargetModelState

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch

    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class Hy4PrefillRopeState:
    """Preserve the upstream RoPE buffers and omit position writes for text requests."""

    def __init__(self, base):
        from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor

        self._base = base
        self.prefill_linear = UvaBackedTensor(base.max_num_reqs, dtype=torch.int32)
        self._linear_dirty = False
        # Effective prompt length passed to upstream prepare_positions. Zero
        # selects the linear position path for text-only requests.
        self.prefill_lens_effective = UvaBackedTensor(base.max_num_reqs, dtype=torch.int32)
        self._effective_dirty = False

    def __getattr__(self, name):
        return getattr(self._base, name)

    def init_prefill_positions(self, req_idx, model, prefill_token_ids, mm_features, position_delta=None):
        # The model state has already filtered out prompt_embeds passthrough features.
        linear = not mm_features and not position_delta
        self._set_linear(req_idx, linear)
        self._set_effective_prefill_len(req_idx, 0 if linear else len(prefill_token_ids))
        if not linear:
            self._base.init_prefill_positions(
                req_idx, model, prefill_token_ids, mm_features, position_delta=position_delta
            )
        else:
            self.prefill_delta.np[req_idx] = 0

    def apply_staged_writes(self):
        self._base.apply_staged_writes()
        if self._linear_dirty:
            self.prefill_linear.copy_to_uva()
            self._linear_dirty = False
        if self._effective_dirty:
            self.prefill_lens_effective.copy_to_uva()
            self._effective_dirty = False

    def _set_linear(self, req_idx, linear):
        if self.prefill_linear.np[req_idx] != linear:
            self.prefill_linear.np[req_idx] = linear
            self._linear_dirty = True

    def _set_effective_prefill_len(self, req_idx, prefill_len):
        if self.prefill_lens_effective.np[req_idx] != prefill_len:
            self.prefill_lens_effective.np[req_idx] = prefill_len
            self._effective_dirty = True

    def read_prefill_positions(self, req_idx, length):
        if self.prefill_linear.np[req_idx]:
            pos = torch.arange(length, dtype=self.prefill_positions.dtype, device=self.device)
            return pos.expand(self.num_dims, -1)
        return self._base.read_prefill_positions(req_idx, length)

    def update_prefill_positions(self, req_idx, positions, delta):
        self._base.update_prefill_positions(req_idx, positions, delta)
        self._set_linear(req_idx, False)
        self._set_effective_prefill_len(req_idx, positions.shape[1])

    def prepare_positions(self, idx_mapping, query_start_loc, prefill_lens, input_positions):
        # Reuse the upstream RopeState kernel. It reads the staged table only
        # when a scheduled token starts below the effective prompt length;
        # linear requests pass zero and fall back to absolute position + delta.
        self._base.prepare_positions(
            idx_mapping,
            query_start_loc,
            self.prefill_lens_effective.gpu,
            input_positions,
        )


class FlashModelState(TargetModelState):
    model: Any
    rope_state: Any
    _graph_hashes: Any

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._reuse_eager_embeddings = (
            uses_prefill_ops(vllm_config)
            and vllm_config.model_config.enforce_eager
            and vllm_config.parallel_config.prefill_context_parallel_size == 1
        )
        self._use_prefill_fusions = (
            self._reuse_eager_embeddings and device.type == "npu" and uses_eager_prefill_fusions(vllm_config)
        )
        if (
            self._use_prefill_fusions
            and self.rope_state is not None
            and self.rope_state.num_dims == 3
            and self.mm_pruner is None
        ):
            self.rope_state = Hy4PrefillRopeState(self.rope_state)
        self._defer_hc_head = (
            self._use_prefill_fusions
            and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.NONE
            and vllm_config.lora_config is None
            and vllm_config.parallel_config.pipeline_parallel_size == 1
            and vllm_config.parallel_config.data_parallel_size == 1
            and vllm_config.parallel_config.decode_context_parallel_size == 1
            and not vllm_config.parallel_config.enable_batch_sharded_sampling
            and not lmhead_tp_enable()
            and self._flash_model.engram_hash is not None
        )

    def _prepare_prefill_inputs(self, input_batch: "AscendInputBatch", req_states):
        inputs = super().prepare_inputs(input_batch, req_states)
        worker = self.prompt_logprobs_worker
        if (
            self._defer_hc_head
            and not input_batch.is_dummy
            and not self.kvpp_is_dummy_run
            and input_batch.num_tokens == input_batch.num_tokens_after_padding
            and input_batch.logits_indices.numel() > 0
            and (
                input_batch.num_computed_prefill_tokens_np < req_states.prefill_len.np[input_batch.idx_mapping_np]
            ).all()
            and worker is not None
            and not worker.uses_prompt_logprobs[input_batch.idx_mapping_np].any()
            and not any(req_id in worker.token_id_scores for req_id in input_batch.req_ids)
        ):
            inputs["defer_hc_head"] = True
        return inputs

    def compute_sample_logits(self, hidden_states):
        if self._defer_hc_head and hidden_states.ndim == 3:
            hidden_states = self._flash_model.finish_hidden_states(hidden_states)
        return super().compute_sample_logits(hidden_states)

    def prepare_inputs_embeds(self, scheduled_encoder_inputs, input_batch: "InputBatch", req_states) -> torch.Tensor:
        num_tokens = input_batch.num_tokens
        if (
            not self._reuse_eager_embeddings
            or num_tokens != input_batch.num_tokens_after_padding
            or not self.supports_mm_inputs
            or self.prompt_embeds_state is not None
            or self.mm_pruner is not None
        ):
            return super().prepare_inputs_embeds(scheduled_encoder_inputs, input_batch, req_states)

        set_padded_tokens = getattr(self.model, "set_embedding_num_tokens_padded", None)
        if set_padded_tokens is not None:
            set_padded_tokens(num_tokens)
        input_ids = input_batch.input_ids[:num_tokens]
        self.execute_mm_encoder(scheduled_encoder_inputs)
        mm_embeds, is_mm_embed = self.gather_mm_embeddings(input_batch)
        embeddings = self.model.embed_input_ids(
            input_ids,
            multimodal_embeddings=mm_embeds,
            is_multimodal=is_mm_embed,
        )
        buffer = self.encoder_runner.inputs_embeds

        # Eager Prefill consumes the newly produced embeddings immediately.
        return embeddings.to(device=buffer.device, dtype=buffer.dtype).contiguous()

    def prepare_inputs(self, input_batch, req_states):
        if self._reuse_eager_embeddings:
            return self._prepare_prefill_inputs(input_batch, req_states)
        return super().prepare_inputs(input_batch, req_states)
