# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image DFly semantics on MRV2's block drafting and sampling infrastructure."""

from copy import copy

import torch
from vllm.config import VllmConfig, replace
from vllm.model_executor.model_loader import get_model

from vllm_ascend.ascend_config import draft_config_context
from vllm_ascend.models.hy_v4.dfly_indices import build_reuse_indices
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator


class AscendHY4DFlySpeculator(AscendDFlashSpeculator):
    """One causal block forward, followed by conditional hidden correction.

    MRV2 owns input preparation, request state, rejection-adjusted positions,
    attention metadata, KV allocation and draft-logit caching. DFly supplies
    slot-zero fusion, target top-k snapshots and the sequential candidate head.
    The initial port is restricted to TP8/DP1/PP1, eager draft and text-only inputs.
    """

    _dfly_num_sampled: torch.Tensor | None = None

    @draft_config_context()
    def load_draft_model(self, target_model, target_attn_layer_names):
        draft_config = self.speculative_config.draft_model_config
        draft_vllm_config = replace(
            self.vllm_config,
            model_config=draft_config,
            parallel_config=self.speculative_config.draft_parallel_config,
            quant_config=VllmConfig.get_quantization_config(draft_config, self.vllm_config.load_config),
        )
        model = get_model(
            vllm_config=draft_vllm_config,
            model_config=self.speculative_config.draft_model_config,
            prefix="dfly",
        )
        model.model.embed_tokens = target_model.model.embed_tokens
        model.lm_head = target_model.lm_head
        self._target_snapshots = {}
        self._snapshot_hooks = []
        layers = target_model.model.layers
        for index in set(model.config.target_index_layer):
            attention = layers[index].self_attn
            if attention.skip_topk or attention.indexer is None:
                raise ValueError(f"DFly target layer {index} must produce top-k indices")
            if attention.topk_indices_buffer.shape[-1] != model.config.target_index_topk:
                raise ValueError("DFly target snapshot width must match the configured history top-k")
            snapshot = torch.full_like(attention.topk_indices_buffer, -1)
            self._target_snapshots[index] = snapshot

            def capture(module, args, output, buffer=snapshot):
                # HYV4MLAAttention returns one row per token regardless of
                # whether its inputs were passed by position or by keyword.
                count = output.shape[0]
                buffer[:count].copy_(module.topk_indices_buffer[:count])

            self._snapshot_hooks.append(attention.register_forward_hook(capture))
        for draft, index in zip(model.model.layers, model.config.target_kv_layers, strict=True):
            source = layers[index].self_attn.mla_attn.mla_attn
            dest = draft.self_attn.mla_attn.mla_attn
            if self.vllm_config.attention_config.hisparse_config is not None:
                self._bind_hisparse_reader(source, dest, model.config)
            # Set both: Core allocates no new pages for the reader, and the
            # Ascend implementation resolves sharing metadata by the same name.
            dest.kv_sharing_target_layer_name = source.layer_name
            dest.impl.kv_sharing_target_layer_name = source.layer_name
        return model

    def _bind_hisparse_reader(self, source, dest, config):
        from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

        if (
            not isinstance(dest.impl, AscendHiSparseImpl)
            or source.hisparse_cache is None
            or dest.hisparse_cache is None
        ):
            raise ValueError("HY4 DFly needs HiSparse on both the target and draft")
        owner, reader = source.hisparse_cache.runtime, dest.hisparse_cache.runtime
        # A reader can replace a Hot slot without refilling other layers in
        # the target's group. HY4 uses independent per-layer resolver groups.
        if any(not rt.is_group_leader or rt.index_group.followers for rt in (owner, reader)):
            raise ValueError("HY4 DFly requires independent HiSparse index groups")
        width = self.num_query_per_req
        if (
            owner.index_group is reader.index_group
            or owner.region_stride != reader.region_stride
            or owner.kv_dtype != torch.bfloat16
            or reader.kv_dtype != owner.kv_dtype
            or reader.row_width != owner.row_width
            or reader.max_swap_rows < self.max_num_reqs * width
            or dest.impl.topk < config.target_index_topk + (config.context_local_window or 0) + width
            or dest.impl.enable_sparse_sfa_c8
            or not dest.impl.qk_rope_head_dim
        ):
            raise ValueError("Incompatible HY4 DFly HiSparse KV or TopK geometry")
        dest.impl.dfly_query_width = width

    def set_attn(self, *args, **kwargs):
        super().set_attn(*args, **kwargs)
        if self.vllm_config.attention_config.hisparse_config is not None:
            # DFlash rewrites the source group's slots while preparing queries.
            # Keep the live input page tables, but never mutate the target's
            # Host mirror destinations, including for a rejected suffix.
            self.block_tables = copy(self.block_tables)
            self.block_tables.slot_mappings = torch.full_like(self.block_tables.slot_mappings, -1)

    def propose(
        self,
        input_batch,
        attn_metadata,
        slot_mappings,
        last_hidden_states,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        *args,
        **kwargs,
    ):
        # The DFlash hook receives rejection counts but not the sampled count.
        # A chunked prefill with no sample has no live DFly query block.
        self._dfly_num_sampled = num_sampled
        try:
            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                *args,
                **kwargs,
            )
        finally:
            self._dfly_num_sampled = None

    def prepare_context_anchor(self, num_reqs, query_start_loc, num_rejected):
        rows = query_start_loc[1 : num_reqs + 1] - 1
        if num_rejected is not None:
            rows = rows - num_rejected[:num_reqs]
        valid_rows = (rows >= query_start_loc[:num_reqs]) & (rows < query_start_loc[1 : num_reqs + 1])
        rows = torch.where(valid_rows, rows, 0).long()
        width = self.num_query_per_req
        # Input preparation has already removed rejected positions. These are
        # linear KV indices; text-only M-RoPE expands them to three axes later.
        positions = self.input_buffers.positions[: num_reqs * width : width]
        padding = self.input_buffers.is_padding[: num_reqs * width].view(num_reqs, width)
        active = valid_rows & ~padding[:, 0]
        if self._dfly_num_sampled is not None:
            active &= (self._dfly_num_sampled[:num_reqs] > 0) & (positions + width <= self.max_model_len_gpu)
        padding.logical_or_(~active[:, None])
        self.model.anchor_hidden = self.hidden_states[rows].masked_fill(~active[:, None], 0)
        self.model.model.topk_indices.fill_(-1)
        for layer, index in enumerate(self.model.config.target_index_layer):
            build_reuse_indices(
                self._target_snapshots[index][rows],
                positions,
                width,
                self.model.config.context_local_window or 0,
                active,
                self.model.model.topk_indices[layer],
            )

    def _precompute_context_kv(self, start, end, dummy_run=False):
        # Context KV belongs to the target. HiSparse stages queries privately.
        return

    def _generate_draft(
        self, num_reqs, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode
    ):
        hidden = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        steps = self.num_speculative_steps
        width = self.num_query_per_req
        count = num_reqs * steps
        previous = self.input_buffers.input_ids[: num_reqs * width : width].long()
        for step in range(steps):
            selected = self.sample_indices[step:count:steps]
            corrected = self.model.apply_hidden_correction(hidden[selected], previous)
            # Cache the logits AFTER correction. Standard rejection sampling
            # must compare the target against the distribution actually drawn.
            previous = self.sample_draft(
                corrected,
                self.sample_pos[step:count:steps] - 1,
                self.sample_idx_mapping[step:count:steps],
                self.temperature,
                self.seeds,
                self.sample_col[step:count:steps],
                self.draft_logits,
                spec_step_idx=step,
            )
            self.draft_tokens[:num_reqs, step] = previous
        inactive = self.input_buffers.is_padding[: num_reqs * width : width]
        self.draft_tokens[:num_reqs].masked_fill_(inactive[:, None], -1)
