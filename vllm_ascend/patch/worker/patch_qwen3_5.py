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
from vllm.config import VllmConfig
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_pp_group
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention as _GDNBaseCls
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention, Qwen3NextSparseMoeBlock

try:
    from vllm.model_executor.models.qwen3_5_mtp import Qwen3_5MultiTokenPredictor
    from vllm.sequence import IntermediateTensors
except ImportError:
    Qwen3_5MultiTokenPredictor = None
    IntermediateTensors = None
from vllm.model_executor.models.qwen3_next import Qwen3NextForCausalLM

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention, initialize_packed_conv_weight
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.fused_norm_quant import maybe_fused_add_norm_quant
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm_ascend.models.qwen_gdn_recoverssm import (
    _uses_gdn_recoverssm,
    gdn_mamba_state_dtype_from_config,
    gdn_mamba_state_shape_from_config,
)
from vllm_ascend.ops.gdn_agmm import (
    supports_gdn_agmm,
    supports_mc2_collectives,
    supports_qwen_sp_fusion,
    try_gdn_agmm,
)
from vllm_ascend.ops.gdn_checkpoint import initialize_gdn_checkpoints
from vllm_ascend.ops.linear import AscendRowParallelLinear
from vllm_ascend.ops.mmrs import SequenceParallelMMReduceScatterOp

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


class AscendQwen3NextAttention(Qwen3NextAttention):
    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor | QuantizedActivation, output: torch.Tensor = None
    ):
        qkv, _ = self.qkv_proj(hidden_states)
        if _uses_multimodal_rope(self):
            cos_sin = self.rotary_emb.cos_sin_cache
            q_weight, k_weight = self.q_norm.weight, self.k_norm.weight
            # Direct lookup also adds the RMSNorm unit offset inside the kernel.
            gather_in_kernel = (
                "mtp" not in self.attn.layer_name.split(".")
                and qkv.is_contiguous()
                and qkv.dtype == cos_sin.dtype == torch.bfloat16
                and qkv.device == cos_sin.device == positions.device
            )
            if not gather_in_kernel:
                if positions.ndim == 1:
                    positions = positions.unsqueeze(0).expand(3, -1)
                cos_sin = cos_sin[positions].to(qkv)
                q_weight, k_weight = 1.0 + q_weight, 1.0 + k_weight

            q, k, v, gate = torch.ops.vllm.triton_split_qkv_rmsnorm_mrope(
                qkv=qkv,
                q_weight=q_weight,
                k_weight=k_weight,
                cos_sin=cos_sin,
                positions=positions if gather_in_kernel else None,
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

        attn_output = self.attn(q, k, v)

        if self.attn_output_gate:
            gate = torch.sigmoid(gate)
            attn_output = attn_output * gate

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
        use_sp = getattr(self, "use_attn_reduce_scatter_for_moe", False)
        full_num_tokens = positions.shape[-1]

        is_gdn = self.layer_type == "linear_attention"

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        elif use_sp or is_gdn:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        else:
            hidden_states, residual = maybe_fused_add_norm_quant(
                hidden_states, residual, self.input_layernorm, self.self_attn.qkv_proj
            )

        fused_input = None
        if use_sp and is_gdn and full_num_tokens in getattr(self, "_agmm_tokens", ()):
            fused_input = try_gdn_agmm(self.linear_attn, hidden_states, full_num_tokens)
        if use_sp and fused_input is None:
            hidden_states = sp_all_gather(hidden_states)[:full_num_tokens]

        if fused_input is not None:
            # BA consumes the gathered input. Release both buffers before the MLP.
            hidden_states = self.linear_attn(hidden_states=fused_input[0], projected_qkvz=fused_input[1])
            del fused_input
        elif is_gdn:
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

        if use_sp and not getattr(self, "_attention_owns_reduce_scatter", False):
            hidden_states = sp_reduce_scatter(hidden_states)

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

        return hidden_states, residual


# Limit the eager CCU path to the measured Qwen3.5 output projection tile.
_MMRS_WEIGHT_SHAPE = (4096, 1024)


class _QwenAttentionMMRS(SequenceParallelMMReduceScatterOp):
    def _can_fuse(self, x: torch.Tensor) -> bool:
        return super()._can_fuse(x) and supports_mc2_collectives()

    def _is_pure_prefill(self, metadata) -> bool:
        # GDN counts speculative rows separately from ordinary decode rows.
        return super()._is_pure_prefill(metadata) and not getattr(metadata, "num_spec_decodes", 0)


def _install_attention_mmrs(layer, config: VllmConfig) -> bool:
    """Move the SP reduction into a compatible attention output projection."""
    if (
        not layer.use_attn_reduce_scatter_for_moe
        or not supports_qwen_sp_fusion(config)
        or layer.layer_scale
        or not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_AI_CPU_INFERENCE)
    ):
        return False

    if layer.layer_type == "linear_attention":
        proj = layer.linear_attn.out_proj
        name = layer.linear_attn.prefix
    elif layer.layer_type == "full_attention":
        proj = layer.self_attn.o_proj
        name = layer.self_attn.attn.layer_name
    else:
        return False

    if (
        not isinstance(proj, AscendRowParallelLinear)
        or proj.custom_op is not None
        or getattr(proj, "pcp_group", None) is not None
        or getattr(proj, "out_dtype", None) is not None
        or getattr(proj, "weight", None) is None
        or proj.weight.shape != _MMRS_WEIGHT_SHAPE
    ):
        return False

    lower, upper = get_ascend_config().ascend_fusion_config.qwen_mmrs_tokens
    op = _QwenAttentionMMRS(proj, attention_layer_name=name, min_tokens=lower, max_tokens=upper + 1)
    if not op.enabled:
        return False
    # Both the fused and ordinary MMRS paths now return a token shard.
    proj.custom_op = op
    return True


_QWEN3_5_LAYER_ORIGINAL_INIT = Qwen3_5DecoderLayer.__init__


def _qwen3_5_decoder_layer_init_with_dense_sp(
    self,
    vllm_config: VllmConfig,
    layer_type: str,
    prefix: str = "",
) -> None:
    _QWEN3_5_LAYER_ORIGINAL_INIT(self, vllm_config, layer_type, prefix=prefix)
    self._attention_owns_reduce_scatter = _install_attention_mmrs(self, vllm_config)
    dense_sp = enable_dense_sp(vllm_config)
    self._agmm_tokens = range(0)
    if (
        layer_type == "linear_attention"
        and (self.use_attn_reduce_scatter_for_moe or dense_sp)
        and getattr(type(self.linear_attn), "forward", None) is AscendGatedDeltaNetAttention.forward_with_projection
        and supports_gdn_agmm(self.linear_attn, vllm_config)
    ):
        lower, upper = get_ascend_config().ascend_fusion_config.qwen_agmm_tokens
        self._agmm_tokens = range(lower, upper + 1)
    if not dense_sp or self.use_attn_reduce_scatter_for_moe:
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
    _GDN_PATCH_TARGET.forward = AscendGatedDeltaNetAttention.forward_with_projection
    _GDN_PATCH_TARGET._forward_core = AscendGatedDeltaNetAttention._forward_core
    _GDN_PATCH_TARGET._warmup_prefill_kernels = AscendGatedDeltaNetAttention._warmup_prefill_kernels
