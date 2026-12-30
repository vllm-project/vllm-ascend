# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend decoder layout and MRoPE for Qwen3.5 text and multimodal models."""

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention, Qwen3NextForCausalLM, Qwen3NextSparseMoeBlock

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.fused_norm_quant import maybe_fused_add_norm_quant
from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter
from vllm_ascend.models.qwen_gdn_recoverssm import gdn_mamba_state_dtype_from_config, gdn_mamba_state_shape_from_config

from .sp_config import enable_dense_sp


def _uses_multimodal_rope(attention: Qwen3NextAttention) -> bool:
    """Return whether a Qwen3.5 attention layer exposes multimodal RoPE."""
    return "qwen3_5" in attention.config.model_type and hasattr(attention.rotary_emb, "mrope_section")


class AscendQwen3NextAttention(Qwen3NextAttention):
    """Leave projection, attention, output gating and output projection to vLLM."""

    def _project_qkv_gate(
        self, qkv: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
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
        # vLLM skips sigmoid for None. The split kernel returns an empty tensor.
        return q, k, v, gate if self.attn_output_gate else None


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
    """Keep TP partial sums on the SP path and fuse norm + quant off it."""

    use_attn_reduce_scatter_for_moe: bool

    def configure_dense_sp(self) -> None:
        if self.use_attn_reduce_scatter_for_moe:
            return
        # Reuse the upstream entry chunk and exit gather in both target and
        # MTP. The decoder reduce-scatter completes the TP sums on this path.
        self.use_attn_reduce_scatter_for_moe = True
        if self.layer_type == "linear_attention":
            self.linear_attn.out_proj.reduce_results = False
        else:
            self.self_attn.o_proj.reduce_results = False
        if not isinstance(self.mlp, Qwen3NextSparseMoeBlock):
            self.mlp.down_proj.reduce_results = False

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


def adapt_decoder_layers(layers: torch.nn.ModuleList, vllm_config: VllmConfig) -> None:
    """Specialize local layers shared by text, multimodal and draft models."""
    if not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
        return

    dense_sp = enable_dense_sp(vllm_config)
    for index, layer in enumerate(layers):
        # Skip PP placeholders and any already-specialized decoder.
        if type(layer) is not Qwen3_5DecoderLayer:
            continue

        # TODO: Use a decoder factory when upstream exposes one in both the
        # backbone and MTP. They construct concrete layers directly today.
        # Reuse the initialized modules so weights, hooks and the Attention
        # registered in static_forward_context retain their original identity.
        decoder = AscendQwen3_5DecoderLayer.__new__(AscendQwen3_5DecoderLayer)
        decoder.__setstate__(layer.__getstate__())
        if decoder.layer_type == "full_attention" and _uses_multimodal_rope(decoder.self_attn):
            attention = AscendQwen3NextAttention.__new__(AscendQwen3NextAttention)
            attention.__setstate__(decoder.self_attn.__getstate__())
            decoder.self_attn = attention
        if dense_sp:
            decoder.configure_dense_sp()
        layers[index] = decoder


class QwenGDNStateMixin:
    @classmethod
    def get_mamba_state_shape_from_config(cls, config):
        return gdn_mamba_state_shape_from_config(config)

    @classmethod
    def get_mamba_state_dtype_from_config(cls, config):
        return gdn_mamba_state_dtype_from_config(config)


class AscendQwen3_5ForCausalLM(QwenGDNStateMixin, Qwen3_5ForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        adapt_decoder_layers(self.model.layers, vllm_config)


class AscendQwen3_5MoeForCausalLM(QwenGDNStateMixin, Qwen3_5MoeForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        adapt_decoder_layers(self.model.layers, vllm_config)


class AscendQwen3NextForCausalLM(QwenGDNStateMixin, Qwen3NextForCausalLM):
    pass
