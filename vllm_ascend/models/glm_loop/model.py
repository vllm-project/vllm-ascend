# SPDX-License-Identifier: Apache-2.0
"""GLM-5.4 eager target. Physical modules own weights, logical calls own KV."""

from copy import copy

import torch
from torch import nn
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mla import MLAModules
from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsMRoPE
from vllm.models.glm_loop.common.layout import (
    compute_glm_loop_damp_beta,
    resolve_glm_loop_layout,
)

from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM
from vllm_ascend.ops.mla import AscendMultiHeadLatentAttention

from .ops import merge_banks, run_loop, window_indices


class LoopWindowSFA(AscendSFAImpl):
    """Use first-cycle packed projections with a distinct second-cycle cache."""

    def __init__(self, source, layer_name, window):
        self.source = source
        self.layer_name = layer_name
        self.window = window
        self.has_indexer = False
        self.indexer = None
        self._skip_topk = True
        self.skip_indexer_pre_process = True

    def __getattr__(self, name):
        return getattr(self.source.impl, name)

    def process_weights_after_loading(self, act_dtype=None):
        # The physical SFA instance packs and then releases kv_b_proj once.
        pass

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        def attend(cache, indices, metadata, table=None):
            return DeviceOperator.execute_sparse_flash_attention_process(
                self,
                ql_nope,
                q_pe,
                cache,
                indices,
                metadata,
                actual_seq_lengths_query,
                actual_seq_lengths_key,
                block_table=table,
                return_lse=True,
            )

        anchor_metadata = get_forward_context().attn_metadata[self.source.layer_name]
        anchor = attend(self.source.kv_cache, topk_indices, anchor_metadata)
        indices = window_indices(actual_seq_lengths_query, actual_seq_lengths_key, ql_nope.size(0), self.window)
        return merge_banks(anchor, attend(kv_cache, indices, attn_metadata, block_table))


def make_window_attention(attn, cache_config, prefix, window):
    source = attn.mla_attn
    modules = MLAModules(
        kv_a_layernorm=attn.kv_a_layernorm,
        kv_b_proj=attn.kv_b_proj,
        rotary_emb=attn.rotary_emb,
        o_proj=attn.o_proj,
        fused_qkv_a_proj=attn.fused_qkv_a_proj,
        kv_a_proj_with_mqa=None,
        q_a_layernorm=attn.q_a_layernorm,
        q_b_proj=attn.q_b_proj,
        q_proj=None,
        indexer=None,
        is_sparse=True,
        topk_indices_buffer=source.topk_indices_buffer,
    )
    wrapper = AscendMultiHeadLatentAttention(
        attn.hidden_size,
        attn.num_local_heads,
        attn.scaling,
        attn.qk_nope_head_dim,
        attn.qk_rope_head_dim,
        attn.v_head_dim,
        attn.q_lora_rank,
        attn.kv_lora_rank,
        modules,
        cache_config,
        prefix=prefix,
        skip_topk=True,
    )
    wrapper.mla_attn.impl = LoopWindowSFA(source, wrapper.layer_name, window)
    return wrapper


def replay_layer(layer, attention):
    def forward(positions, hidden, residual):
        if residual is None:
            residual = hidden
            hidden = layer.input_layernorm(hidden)
        else:
            hidden, residual = layer.input_layernorm(hidden, residual)
        hidden = attention(positions, hidden)
        hidden, residual = layer.post_attention_layernorm(hidden, residual)
        return layer.mlp(hidden), residual

    return forward


class AscendGlmLoopModel(DeepseekV2Model, EagleModelMixin):
    def __init__(self, *, vllm_config, prefix=""):
        local = copy(vllm_config)
        local.model_config = copy(vllm_config.model_config)
        config = copy(local.model_config.hf_text_config)
        layout = resolve_glm_loop_layout(config)
        config.num_hidden_layers = layout.physical_layers
        config.index_topk_pattern = "".join("F" if kind == "full" else "S" for kind in config.indexer_types)
        config.use_index_cache = True
        local.model_config.hf_config = local.model_config.hf_text_config = config
        super().__init__(vllm_config=local, prefix=prefix)
        if any(layer.use_sequence_parallel_moe for layer in self.layers):
            raise ValueError("GLM Loop requires sequence parallel MoE disabled")
        self.layout = layout
        self.loop_damp_gates = nn.ModuleList(nn.Linear(config.hidden_size, 1) for _ in range(layout.cycles))

        # Retain every top-k group used by the second pass. A single shared
        # scratch tensor would leave only the final group's indices alive.
        scratch = self.topk_indices_buffer
        buffer = scratch
        for i, layer in enumerate(self.layers):
            if config.index_topk_pattern[i] == "F":
                buffer = torch.empty_like(scratch) if layout.is_cycle0_slot(i) else scratch
            wrapper = layer.self_attn.mla_attn
            wrapper.topk_indices_buffer = buffer
            wrapper.impl.use_index_cache = True

        self.windows = nn.ModuleList()
        self.replay = {}
        for offset, (slot, physical) in enumerate(layout.alias_pairs):
            layer = self.layers[physical]
            attention = make_window_attention(
                layer.self_attn,
                local.cache_config,
                f"{prefix}.layers.{layout.physical_layers + offset}.self_attn",
                config.loop_swa_window,
            )
            self.windows.append(attention)
            self.replay[slot] = replay_layer(layer, attention)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        hidden = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        stream, aux = run_loop(
            self.layout,
            self.layers,
            self.replay,
            self.loop_damp_gates,
            compute_glm_loop_damp_beta,
            positions,
            hidden,
            self.aux_hidden_state_layers,
        )
        output = self.norm(stream)
        return (output, aux) if aux else output


class AscendGlmLoopForCausalLM(AscendGlmMoeDsaForCausalLM, SupportsMRoPE):
    model_cls = AscendGlmLoopModel

    def get_mrope_input_positions(self, input_tokens, mm_features):
        if mm_features:
            raise ValueError("GLM Loop text decoder requires text inputs")
        return torch.arange(len(input_tokens)).repeat(3, 1), 0

    def set_moe_parameters(self):
        super().set_moe_parameters()
        self.num_moe_layers = len(self.moe_layers)

    def load_weights(self, weights):
        # Physical checkpoint ids already match self.model.layers. Do not
        # apply upstream's coda shift to this unexpanded module list.
        return super().load_weights(
            (name.replace("loop_region_gate_1_", "model.loop_damp_gates."), value) for name, value in weights
        )
