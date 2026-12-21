#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
# from collections.abc import Iterable
# mypy: ignore-errors


import os
from functools import wraps

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather, tensor_model_parallel_all_reduce
from vllm.distributed.parallel_state import get_pp_group
from vllm.distributed.utils import get_pp_indices
from vllm.logger import logger
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.kv_transfer_utils import maybe_transfer_kv_layer
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as _GDNBaseCls
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention, Qwen3NextSparseMoeBlock

try:
    from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor
    from vllm.sequence import IntermediateTensors
except ImportError:
    Qwen3_5MultiTokenPredictor = None
    IntermediateTensors = None
from vllm.model_executor.models.qwen3_next import Qwen3NextForCausalLM
from vllm.utils.torch_utils import LayerNameType, _encode_layer_name, _resolve_layer_name, direct_register_custom_op

from vllm_ascend.ascend_config import SchedulerConfig, get_ascend_config
from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention, initialize_packed_conv_weight
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.fused_norm_quant import maybe_fused_add_norm_quant
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter, sp_shard
from vllm_ascend.models.qwen_gdn_recoverssm import (
    _uses_gdn_recoverssm,
    gdn_mamba_state_dtype_from_config,
    gdn_mamba_state_shape_from_config,
)
from vllm_ascend.ops.gdn_checkpoint import initialize_gdn_checkpoints

_GDN_PATCH_TARGET = _GDNBaseCls
_GDN_ORIGINAL_INIT = _GDN_PATCH_TARGET.__init__


def _flashcomm_switch_enabled(vllm_config) -> bool:
    """Whether the user explicitly turned on the FlashComm switch.

    Mirrors the ``enable_flashcomm1`` read in
    ``AscendConfig.derive_and_validate`` (additional_config first, then the
    ``VLLM_ASCEND_ENABLE_FLASHCOMM1`` env var) so this predicate and the
    config-time resolution can never diverge.
    """
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    switch = additional_config.get("enable_flashcomm1", False)
    if isinstance(switch, str):
        return switch.strip().lower() in ("1", "true")
    if bool(switch):
        return True
    return os.getenv("VLLM_ASCEND_ENABLE_FLASHCOMM1", "0").strip().lower() in ("1", "true")


# Dense (non-MoE) model families that run sequence parallelism through the
# FlashComm switch on Ascend. The Qwen3.5 dense family covers Qwen3.5-27B,
# Qwen3.6-27B and Qwen3.8-27B dense checkpoints (model_type "qwen3_5_text").
DENSE_SP_MODEL_TYPES = ("qwen3_5_text",)


def enable_dense_sp(vllm_config=None) -> bool:
    """Dense-model sequence parallelism for the Qwen3.5 dense family.

    Upstream gates sequence parallelism on ``use_sequence_parallel_moe``,
    which requires an MoE checkpoint with expert parallelism. On Ascend the
    FlashComm switch additionally covers the dense Qwen3.5 family: hidden
    states and the residual stay sequence-sharded across the whole decoder
    stack, attention (full and GDN) gathers before / reduce-scatters after its
    sequence-parallel output projection, and the dense MLP gathers around its
    TP-sharded weights. Enabled with TP > 1, PP == 1 and
    ``additional_config.enable_flashcomm1`` (or the
    ``VLLM_ASCEND_ENABLE_FLASHCOMM1`` env var).

    Active only where the standard worker patches load: this module installs
    the dense-SP decoder layout and ``patch/worker/__init__.py`` imports it
    exclusively under ``STANDARD_WORKER_PATCHES`` (310P wires its GDN stack
    through ``patch_idex_310`` instead).

    ``vllm_ascend.utils.enable_sp`` consults this predicate through a lazy
    import; keep this module importable without a live NPU (its UTs run on
    CPU).
    """
    if not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
        return False

    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        except AssertionError:
            vllm_config = None

    if vllm_config is None:
        return False

    parallel_config = vllm_config.parallel_config
    tp_size = getattr(parallel_config, "tensor_parallel_size", 0)
    pp_size = getattr(parallel_config, "pipeline_parallel_size", 0)
    if tp_size <= 1 or pp_size != 1:
        return False

    model_config = getattr(vllm_config, "model_config", None)
    if model_config is None:
        return False
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if getattr(hf_text_config, "model_type", None) not in DENSE_SP_MODEL_TYPES:
        return False

    return _flashcomm_switch_enabled(vllm_config)


def _uses_multimodal_rope(attention: Qwen3NextAttention) -> bool:
    """Return whether a Qwen3.5 attention layer exposes multimodal RoPE."""
    return "qwen3_5" in attention.config.model_type and hasattr(attention.rotary_emb, "mrope_section")


@eager_break_during_capture
@maybe_transfer_kv_layer
def qwen_c8_attention_with_output(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    metadata, layer, cache, _ = get_attention_context(_resolve_layer_name(layer_name))
    layer.impl.forward(layer, query, key, value, cache, metadata, output=output, gate=gate)


direct_register_custom_op(
    op_name="qwen_c8_attention_with_output",
    op_func=qwen_c8_attention_with_output,
    mutates_args=["output"],
)


@maybe_transfer_kv_layer
def _packed_c8_attention(qkv, qw, kw, table, eps, output, layer_name):
    # Eager only. Keep the KV transfer wait/save around the complete cache update.
    metadata, layer, cache, _ = get_attention_context(_resolve_layer_name(layer_name))
    layer.impl.forward(layer, qkv, None, None, cache, metadata, output=output, packed=(qw, kw, table, eps))


def _cache_norm_offset(norm):
    loader = getattr(norm.weight, "weight_loader", default_weight_loader)
    norm.register_buffer("qwen_offset_weight", None, persistent=False)

    def load_weight(param, loaded_weight):
        loader(param, loaded_weight)
        if norm.qwen_offset_weight is None:
            norm.qwen_offset_weight = torch.empty_like(param)
        torch.add(param.detach(), 1.0, out=norm.qwen_offset_weight)

    norm.weight.weight_loader = load_weight


class AscendQwen3NextAttention(Qwen3NextAttention):
    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor | QuantizedActivation, output: torch.Tensor = None
    ):
        qkv, _ = self.qkv_proj(hidden_states)
        if _uses_multimodal_rope(self):
            cache = self.rotary_emb.cos_sin_cache
            gather = (
                getattr(self, "use_qwen_c8", False)
                # Preserve the original K rounding for non-packed 16:1 attention.
                and (self.num_heads != 16 or getattr(self, "use_packed_prefill", False))
                and qkv.dtype == cache.dtype == torch.bfloat16
                and cache.device == positions.device == qkv.device
                and cache.ndim == 2
                and cache.shape[1] == self.rotary_emb.rotary_dim
                and cache.stride(1) == 1
                and qkv.is_contiguous()
                and positions.shape[-1] == qkv.shape[0]
                and positions.dtype in (torch.int32, torch.int64)
                and (positions.ndim == 1 or (positions.ndim == 2 and positions.shape[0] == 3))
            )
            if not gather:
                if positions.ndim == 1:
                    positions = positions.unsqueeze(0).expand(3, -1)
                cache = cache[positions].to(device=qkv.device, dtype=qkv.dtype)

            tiled_outputs = None
            if gather and getattr(self, "use_tiled_mrope", False) and self.rotary_emb.mrope_interleaved:
                from vllm_ascend.ops.triton.linearnorm.tiled_mrope import tiled, try_rotary_table

                qw, kw = self.q_norm.weight, self.k_norm.weight
                eps = self.config.rms_norm_eps
                table = try_rotary_table(
                    qkv,
                    qw,
                    kw,
                    positions,
                    cache,
                    self.num_heads,
                    self.num_kv_heads,
                    eps,
                    self.rotary_emb.mrope_section,
                )
                if table is not None:
                    if self.use_packed_prefill:
                        result = qkv.new_empty((qkv.shape[0], self.num_heads, self.head_dim))
                        _packed_c8_attention(qkv, qw, kw, table, eps, result, _encode_layer_name(self.attn.layer_name))
                        out, _ = self.o_proj(result.flatten(1))
                        if output is not None:
                            output[:] = out
                        return out
                    tiled_outputs = tiled(
                        qkv, qw, kw, table, self.num_heads, self.num_kv_heads, eps, 16 // self.num_heads
                    )
            if tiled_outputs is not None:
                q, k, v, gate = tiled_outputs
            else:
                q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
                    qkv=qkv,
                    q_weight=self.q_norm.weight if gather else 1.0 + self.q_norm.weight,
                    k_weight=self.k_norm.weight if gather else 1.0 + self.k_norm.weight,
                    cos_sin=cache,
                    positions=positions if gather else None,
                    num_q_heads=self.num_heads,
                    num_kv_heads=self.num_kv_heads,
                    head_size=self.head_dim,
                    eps=self.config.rms_norm_eps,
                    mrope_section=self.rotary_emb.mrope_section,
                    is_interleaved=self.rotary_emb.mrope_interleaved,
                    rope_dim=self.rotary_emb.rotary_dim,
                    has_gate=self.attn_output_gate,
                )
        else:
            if self.attn_output_gate:
                q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
                orig_shape = q_gate.shape[:-1]
                q_gate = q_gate.view(*orig_shape, self.num_heads, -1)
                q, gate = torch.chunk(q_gate, 2, dim=-1)
                q = q.reshape(*orig_shape, -1)
                gate = gate.reshape(*orig_shape, -1)
            else:
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).view(-1, self.num_heads * self.head_dim)
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).view(-1, self.num_kv_heads * self.head_dim)

            q, k = self.rotary_emb(positions, q, k)

        if getattr(self, "use_qwen_c8", False) and q.dtype == torch.bfloat16:
            attn_output = torch.empty_like(q)
            torch.ops.vllm.qwen_c8_attention_with_output(
                q.view(-1, self.num_heads, self.head_dim),
                k.view(-1, self.num_kv_heads, self.head_dim),
                v.view(-1, self.num_kv_heads, self.head_dim),
                gate,
                attn_output.view(-1, self.num_heads, self.head_dim),
                _encode_layer_name(self.attn.layer_name),
            )
        else:
            attn_output = self.attn(q, k, v)
            if self.attn_output_gate:
                attn_output = attn_output * torch.sigmoid(gate)

        out, _ = self.o_proj(attn_output)
        if output is not None:
            output[:] = out
        return out


def _sequence_parallel_dense_mlp_forward(mlp: torch.nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
    """Run a TP-sharded dense MLP on the sequence-parallel token shard.

    ``gate_up_proj``/``down_proj`` keep their TP weight shards, so every rank
    must see the same (padded) token rows: all-gather the shard, run the
    column-parallel / row-parallel GEMMs (``down_proj.reduce_results=False``
    leaves partial sums) and reduce-scatter back to the rank-local shard.
    """
    hidden_states = sp_all_gather(hidden_states)
    gate_up, _ = mlp.gate_up_proj(hidden_states)
    hidden_states = mlp.act_fn(gate_up)
    hidden_states, _ = mlp.down_proj(hidden_states)
    return sp_reduce_scatter(hidden_states)


class AscendQwen3_5DecoderLayer(Qwen3_5DecoderLayer):
    """Sequence-parallel decoder layer for the Qwen3.5 family.

    Replicates upstream ``Qwen3NextDecoderLayer.forward`` and extends it for
    Ascend sequence parallelism: under SP the attention output projections
    (``o_proj`` / GDN ``out_proj``) leave TP partial sums that this layer
    completes with a reduce-scatter, and a dense ``Qwen3NextMLP`` gathers the
    full sequence around its TP-sharded weights. MoE blocks keep the upstream
    ``already_sequence_parallel=True`` contract. The layout is driven by
    ``use_attn_reduce_scatter_for_moe``, which the patched ``__init__`` below
    also raises for the dense Qwen3.5 family when the FlashComm switch
    enables dense SP.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor = None,
        **kwargs: object,
    ):
        full_num_tokens = positions.shape[-1]
        pp_tp_size = getattr(self, "_pp_sp_tp_size", 0)
        # Keep very short steps on the full-row path, including every PP
        # stage. The output projections still return partial sums in this mode.
        stage_sp = pp_tp_size > 0 and full_num_tokens >= pp_tp_size
        use_sp = stage_sp or getattr(self, "use_attn_reduce_scatter_for_moe", False)
        if stage_sp and self._pp_sp_first:
            hidden_states = sp_shard(hidden_states)
            if residual is not None:
                residual = sp_shard(residual)

        is_gdn = self.layer_type == "linear_attention"
        in_proj = self.linear_attn.in_proj_qkvz if is_gdn else self.self_attn.qkv_proj

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            if use_sp or is_gdn:
                hidden_states, residual = self.input_layernorm(hidden_states, residual)
            else:
                hidden_states, residual = maybe_fused_add_norm_quant(
                    hidden_states,
                    residual,
                    self.input_layernorm,
                    in_proj,
                )

        if use_sp:
            # Attention (full and GDN) needs the full token sequence; the
            # sequence-parallel output projection above it leaves partial
            # sums that the reduce-scatter below completes on the shard.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]

        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(hidden_states=hidden_states)
        elif self.layer_type == "full_attention":
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                positions=positions,
            )
        else:
            raise ValueError("Invalid layer_type")

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (self.attn_layer_scale.to(hidden_states.dtype)[0] + 1)
            else:
                hidden_states = hidden_states * (self.attn_layer_scale.to(hidden_states.dtype) + 1)

        if use_sp:
            hidden_states = sp_reduce_scatter(hidden_states)
        elif pp_tp_size:
            hidden_states = tensor_model_parallel_all_reduce(hidden_states)

        # Fully Connected
        if use_sp or isinstance(self.mlp, Qwen3NextSparseMoeBlock):
            hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        else:
            hidden_states, residual = maybe_fused_add_norm_quant(
                hidden_states,
                residual,
                self.post_attention_layernorm,
                self.mlp.gate_up_proj,
            )

        if use_sp:
            if isinstance(self.mlp, Qwen3NextSparseMoeBlock):
                hidden_states = self.mlp(hidden_states, already_sequence_parallel=True)
            else:
                # TP-sharded dense weights must see the same token rows on
                # every rank; restore the padded full sequence for the MLP,
                # then reduce its TP partial output back to the local shard.
                hidden_states = _sequence_parallel_dense_mlp_forward(self.mlp, hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)

        if self.layer_scale:
            if len(hidden_states.shape) == 2:
                hidden_states = hidden_states * (self.ffn_layer_scale.to(hidden_states.dtype)[0] + 1)
            else:
                assert len(hidden_states.shape) == len(self.ffn_layer_scale.shape), (
                    f"shape must be the same {len(hidden_states.shape)}, {len(self.ffn_layer_scale.shape)}"
                )
                hidden_states = hidden_states * (self.ffn_layer_scale.to(hidden_states.dtype) + 1)

        if stage_sp and self._pp_sp_last:
            # Keep both MRV2 inputs contiguous. The next PP stage (or final
            # norm) expects the original row count, without TP padding.
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]
            residual = sp_all_gather(residual)[:full_num_tokens]
        return hidden_states, residual


_QWEN3_5_LAYER_ORIGINAL_INIT = Qwen3_5DecoderLayer.__init__


def _qwen3_5_decoder_layer_init_with_dense_sp(
    self,
    vllm_config: VllmConfig,
    layer_type: str,
    prefix: str = "",
) -> None:
    _QWEN3_5_LAYER_ORIGINAL_INIT(self, vllm_config, layer_type, prefix=prefix)
    if layer_type == "full_attention" and hasattr(self.self_attn, "attn") and is_950():
        from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackendImpl

        attention = self.self_attn
        if (
            isinstance(attention.attn.impl, AscendC8MXFPAttentionBackendImpl)
            and get_ascend_config().ascend_fusion_config.qwen_c8_full_attention
            and _uses_multimodal_rope(attention)
            and attention.attn_output_gate
            and attention.head_dim == 256
            and attention.num_kv_heads > 0
            and attention.num_heads % attention.num_kv_heads == 0
            and (
                attention.num_heads // attention.num_kv_heads in (4, 8)
                or (
                    (attention.num_heads, attention.num_kv_heads) == (16, 1)
                    and getattr(vllm_config.model_config, "enforce_eager", False)
                )
            )
        ):
            attention.use_qwen_c8 = True
            attention.use_packed_prefill = get_ascend_config().ascend_fusion_config.qwen_c8_packed_prefill
            attention.use_tiled_mrope = getattr(vllm_config.model_config, "enforce_eager", False)
            attention.attn.impl.use_qwen_c8 = True
            attention.attn.impl.tiled_prefill_gate = (
                attention.use_tiled_mrope and get_ascend_config().ascend_fusion_config.tiled_prefill_gate
            )
            _cache_norm_offset(self.input_layernorm)
            _cache_norm_offset(self.post_attention_layernorm)
    # Enable during construction, before the MoE early return. The packed op
    # consumes a flat [Q,K,V,Z] projection and a separate [B,A] projection.
    if (
        layer_type == "linear_attention"
        and vllm_config.model_config.hf_text_config.model_type == "qwen3_5_moe_text"
        and is_950()
        and get_ascend_config().ascend_fusion_config.qwen_gdn_norm_offset
        and not self.linear_attn.gqa_interleaved_layout
        and getattr(self.linear_attn.out_proj, "pcp_group", None) is None
        and not (getattr(self.linear_attn, "disable_tp_for_ba_proj", False) and self.linear_attn.tp_size > 1)
        and not hasattr(self.linear_attn, "in_proj_qkv")
        and getattr(self.linear_attn, "in_proj_qkvz", None) is not None
        and getattr(self.linear_attn, "in_proj_ba", None) is not None
    ):
        self.linear_attn.use_packed_gdn = True
        if hasattr(self, "input_layernorm") and hasattr(self, "post_attention_layernorm"):
            _cache_norm_offset(self.input_layernorm)
            _cache_norm_offset(self.post_attention_layernorm)
    scheduler = SchedulerConfig.from_additional_config(vllm_config.additional_config or {})
    if scheduler.enable_pp_sequence_parallel:
        if not getattr(self.mlp, "is_sequence_parallel", False):
            raise ValueError("PP stage SP requires sequence-parallel MoE")
        # The model uses this layer flag to decide whether to shard the
        # PP interface. Keep that interface full-row in stage-local mode.
        self.use_attn_reduce_scatter_for_moe = False
        pp = get_pp_group()
        model_config = vllm_config.model_config.hf_text_config
        start, end = get_pp_indices(model_config.num_hidden_layers, pp.rank_in_group, pp.world_size)
        if not start <= self.layer_idx < end:
            raise ValueError(f"Qwen3.5 layer {self.layer_idx} outside PP stage [{start}, {end})")
        self._pp_sp_tp_size = vllm_config.parallel_config.tensor_parallel_size
        self._pp_sp_first = self.layer_idx == start
        self._pp_sp_last = self.layer_idx == end - 1
        projection = self.linear_attn.out_proj if layer_type == "linear_attention" else self.self_attn.o_proj
        if getattr(projection, "custom_op", None) is not None:
            raise ValueError("PP stage SP cannot combine with a custom output projection collective")
        projection.reduce_results = False
        if self._pp_sp_first:
            logger.info("Qwen3.5 PP stage SP layers=[%d,%d) TP=%d full PP boundary", start, end, self._pp_sp_tp_size)
        return
    if not enable_dense_sp(vllm_config) or self.use_attn_reduce_scatter_for_moe:
        return
    # Dense FlashComm SP reuses the upstream SP-MoE layer contract: the flag
    # drives Qwen3NextModel's entry chunk / exit all-gather, the MTP head's
    # chunk / gather, and this patch's gather / scatter decoder layout.
    self.use_attn_reduce_scatter_for_moe = True
    # The output projections were built with reduce_results=True (the upstream
    # flag is False for dense checkpoints); under SP the decoder layer's
    # reduce-scatter completes the sum instead.
    if layer_type == "linear_attention":
        self.linear_attn.out_proj.reduce_results = False
    else:
        self.self_attn.o_proj.reduce_results = False
    if not isinstance(self.mlp, Qwen3NextSparseMoeBlock):
        self.mlp.down_proj.reduce_results = False


if Qwen3_5MultiTokenPredictor is not None:

    def qwen3_5_mtp_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        # Backport upstream Qwen3.5 MTP behavior: the local drafter runs on the
        # last PP stage and should always combine token embeddings with the
        # target hidden states instead of consuming PP intermediate tensors.
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        assert hidden_states.shape[-1] == inputs_embeds.shape[-1]
        inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
        hidden_states = self.fc(hidden_states)
        residual = None

        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[current_step_idx]
        if mtp_layer.use_attn_reduce_scatter_for_moe:
            # SP chunk before decoder to keep residual shape consistent with
            # reduced hidden_states after Qwen3NextDecoderLayer's reduce_scatter.
            from vllm.model_executor.models.utils import sequence_parallel_chunk

            assert hidden_states.shape[0] == positions.shape[-1]
            hidden_states = sequence_parallel_chunk(hidden_states)
            assert residual is None
        hidden_states, residual = mtp_layer(
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
        )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                }
            )

        hidden_states, _ = self.norm(hidden_states, residual)
        if mtp_layer.use_attn_reduce_scatter_for_moe:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)
            hidden_states = hidden_states[: positions.shape[-1]]
        return hidden_states


@wraps(_GDN_ORIGINAL_INIT)
def _gdn_init_with_packed_weight(self, *args, **kwargs):
    _GDN_ORIGINAL_INIT(self, *args, **kwargs)
    initialize_packed_conv_weight(self)


def _patch_gdn_model_state_classmethods(target):
    # Delegate upstream text model entrypoints to the shared Ascend descriptors.
    if getattr(target, "_gdn_recoverssm_state_patched", False):
        return

    @classmethod
    def get_mamba_state_shape_from_config(cls, config):
        return gdn_mamba_state_shape_from_config(config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, config):
        return gdn_mamba_state_dtype_from_config(config)

    target.get_mamba_state_shape_from_config = get_mamba_state_shape_from_config
    target.get_mamba_state_dtype_from_config = get_mamba_state_dtype_from_config
    target._gdn_recoverssm_state_patched = True


# Apply this module's patches only where the standard worker patches load:
# patch/worker/__init__.py imports this module exclusively under
# STANDARD_WORKER_PATCHES, and utils.enable_sp reaches enable_dense_sp
# through a lazy import, so the guard keeps that import side-effect-free on
# devices that exclude this patch (310P wires its GDN stack through
# patch_idex_310 instead).
if get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
    if Qwen3_5MultiTokenPredictor is not None:
        Qwen3_5MultiTokenPredictor.forward = qwen3_5_mtp_forward

    Qwen3NextAttention.forward = AscendQwen3NextAttention.forward
    # Sequence-parallel decoder layout (upstream SP-MoE contract plus the dense
    # Qwen3.5-family FlashComm SP extension) and the dense-SP layer wiring.
    Qwen3_5DecoderLayer.__init__ = _qwen3_5_decoder_layer_init_with_dense_sp
    Qwen3_5DecoderLayer.forward = AscendQwen3_5DecoderLayer.forward

    for _model_cls in (Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM, Qwen3NextForCausalLM):
        _patch_gdn_model_state_classmethods(_model_cls)

    _GDN_PATCH_TARGET._split_ba_for_tp = AscendGatedDeltaNetAttention._split_ba_for_tp
    _GDN_PATCH_TARGET.get_state_shape = AscendGatedDeltaNetAttention.get_state_shape
    _GDN_PATCH_TARGET.get_state_dtype = AscendGatedDeltaNetAttention.get_state_dtype
    _GDN_PATCH_TARGET.get_attn_backend = AscendGatedDeltaNetAttention.get_attn_backend
    # STANDARD_WORKER_PATCHES hardware never carries the 310P-only
    # GDN_COMPATIBILITY capability, so the former 310P branch of the GDN
    # wiring was dead under this guard and is gone; 310P GDN is wired by
    # patch_idex_310.py.
    _GDN_PATCH_TARGET._pack_conv_weights = AscendGatedDeltaNetAttention._pack_conv_weights

    _gdn_replayssm_unsupported_reason = _GDN_PATCH_TARGET._replayssm_unsupported_reason

    def _ascend_gdn_replayssm_unsupported_reason(vllm_config: VllmConfig, beta_scale: float = 1.0) -> str | None:
        # The native ReplaySSM path only supports standard decode. Ascend
        # uses a separate RecoverSSM kernel for validated speculative config.
        if beta_scale == 1.0 and _uses_gdn_recoverssm(vllm_config):
            return None
        return _gdn_replayssm_unsupported_reason(vllm_config, beta_scale)

    _GDN_PATCH_TARGET._replayssm_unsupported_reason = staticmethod(_ascend_gdn_replayssm_unsupported_reason)

    @wraps(_GDN_ORIGINAL_INIT)
    def _gdn_init_with_packed_weight(self, *args, **kwargs):
        _GDN_ORIGINAL_INIT(self, *args, **kwargs)
        self.use_gdn_recoverssm = _uses_gdn_recoverssm(self.vllm_config)
        if self.use_gdn_recoverssm:
            self.use_replayssm = False
        initialize_packed_conv_weight(self)
        initialize_gdn_checkpoints(self)

    _GDN_PATCH_TARGET.__init__ = _gdn_init_with_packed_weight
    _GDN_PATCH_TARGET.forward = AscendGatedDeltaNetAttention.forward
    _GDN_PATCH_TARGET._forward_core = AscendGatedDeltaNetAttention._forward_core
    _GDN_PATCH_TARGET._warmup_prefill_kernels = AscendGatedDeltaNetAttention._warmup_prefill_kernels
