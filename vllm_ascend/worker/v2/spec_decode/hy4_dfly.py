# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image DFly semantics on MRV2's block drafting and sampling infrastructure."""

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
    The initial port is restricted to TP8/DP1/PP1, eager and text-only inputs.
    """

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
            snapshot = torch.full_like(attention.topk_indices_buffer, -1)
            self._target_snapshots[index] = snapshot

            def capture(module, args, kwargs, output, buffer=snapshot):
                hidden = kwargs.get("hidden_states", args[1] if len(args) > 1 else None)
                count = hidden.shape[0]
                buffer[:count].copy_(module.topk_indices_buffer[:count])

            self._snapshot_hooks.append(attention.register_forward_hook(capture, with_kwargs=True))
        for draft, index in zip(model.model.layers, model.config.target_kv_layers):
            source = layers[index].self_attn.mla_attn.mla_attn
            dest = draft.self_attn.mla_attn.mla_attn
            # Set both: Core allocates no new pages for the reader, and the
            # Ascend implementation resolves sharing metadata by the same name.
            dest.kv_sharing_target_layer_name = source.layer_name
            dest.impl.kv_sharing_target_layer_name = source.layer_name
        return model

    def prepare_context_anchor(self, num_reqs, query_start_loc, num_rejected):
        rows = query_start_loc[1 : num_reqs + 1] - 1
        if num_rejected is not None:
            rows = rows - num_rejected[:num_reqs]
        rows = rows.long()
        self.model.anchor_hidden = self.hidden_states[rows]
        width = self.num_query_per_req
        # Input preparation has already removed rejected positions. These are
        # linear KV indices; text-only M-RoPE expands them to three axes later.
        positions = self.input_buffers.positions[: num_reqs * width : width]
        active = ~self.input_buffers.is_padding[: num_reqs * width : width]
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
        # Context KV belongs to the target projections. DFly only writes the
        # anchor/mask block into the unused lookahead slots of that same cache.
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
