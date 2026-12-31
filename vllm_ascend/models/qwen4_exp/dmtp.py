# SPDX-License-Identifier: Apache-2.0
"""Qwen4 DMTP draft with dual anchors, gated attention and four HC streams."""

from collections.abc import Iterable

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ColumnParallelLinear, StackedColumnParallelLinear
from vllm.model_executor.models.qwen3_dmtp import DMTPQwen3ForCausalLM
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTP_BLOCK_SIZE

from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer, DFlash2Qwen3ForCausalLM, DFlash2Qwen3Model

from .hc_fused import AscendTextGatedResidual, prepare_model_textgr_weights


def _hc_config(config, dtype: torch.dtype) -> HyperConnectionConfig:
    layout = config.dflash_config
    return HyperConnectionConfig(
        hc_count=layout["hc_count"],
        hidden_size=config.hidden_size,
        params_dtype=dtype,
        hc_lowrank=layout["hc_lowrank"],
        rms_norm_eps=config.rms_norm_eps,
        hc_per_branch_norm=True,
    )


class T1Conditioner(nn.Module):
    """The exported standard RMSNorm has learned gain and no SiLU."""

    def __init__(self, config, dtype: torch.dtype):
        super().__init__()
        layout = config.dflash_config
        rank = layout["mtp_t1_residual_rank"]
        self.norm = nn.RMSNorm(config.hidden_size, eps=layout["mtp_t1_residual_eps"], dtype=dtype)
        self.down_proj = nn.Linear(config.hidden_size, rank, bias=False, dtype=dtype)
        self.proj = nn.Linear(rank, config.hidden_size, bias=False, dtype=dtype)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(self.down_proj(self.norm(hidden)))


class Qwen4DMTPDecoderLayer(DFlash2Qwen3DecoderLayer):
    def __init__(self, vllm_config, *, config, prefix="", **kwargs):
        super().__init__(vllm_config, config=config, prefix=prefix, **kwargs)
        # HC normalizes each stream at the block entrance.
        del self.input_layernorm, self.post_attention_layernorm
        hc = _hc_config(config, vllm_config.model_config.dtype)
        self.attn_hc = AscendTextGatedResidual(hc, prefix=maybe_prefix(prefix, "attn_hc"))
        self.mlp_hc = AscendTextGatedResidual(hc, prefix=maybe_prefix(prefix, "mlp_hc"))
        self.clip = config.dflash_config["clip_mlp_output"]
        attn = self.self_attn
        attn.output_gate_proj = ColumnParallelLinear(
            config.hidden_size,
            attn.total_num_heads * attn.head_dim,
            bias=False,
            return_bias=False,
            prefix=maybe_prefix(prefix, "self_attn.output_gate_proj"),
        )

    def _gated_attention(self, positions: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        # The Qwen4 checkpoint gates each rank's attention heads before the
        # row-parallel output projection. Context KV is shared with DFlash2.
        attn = self.self_attn
        qkv, _ = attn.qkv_proj(hidden)
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q = attn.q_norm(q.view(*q.shape[:-1], -1, attn.head_dim)).view_as(q)
        k = attn.k_norm(k.view(*k.shape[:-1], -1, attn.head_dim)).view_as(k)
        q, k = attn.rotary_emb(positions, q, k)
        if attn.v_scale is not None:
            v = v * attn.v_scale
        gated = attn.attn(q, k, v) * attn.output_gate_proj(hidden).sigmoid()
        return attn.o_proj(gated)[0]

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        residual, mixed, injection = self.attn_hc.mix(hidden_states)
        mixed, kernel = self.attention_conv.prepare(mixed)
        output = self.attention_conv.finish(self._gated_attention(positions, mixed), kernel)
        residual, mixed, injection = self.mlp_hc.combine_and_mix(residual, output, injection)
        mixed, kernel = self.mlp_conv.prepare(mixed)
        output = self.mlp_conv.finish(self.mlp(mixed), kernel)
        return self.mlp_hc.combine(residual, output.clamp(-self.clip, self.clip), injection)


class Qwen4DMTPModel(DFlash2Qwen3Model):
    decoder_layer_cls = Qwen4DMTPDecoderLayer
    hf_to_vllm_mapper = DFlash2Qwen3Model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_stacked={
            "_hc.input_mix_weight_down.weight": ("_hc.input_mix_weight_down_block_inject.weight", 0),
            "_hc.block_inject_weight.weight": ("_hc.input_mix_weight_down_block_inject.weight", 1),
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, start_layer_id: int = 0, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix)
        del self.norm
        dtype = vllm_config.model_config.dtype
        hc = _hc_config(self.config, dtype)
        self.hc_count = hc.hc_count
        self.hc_mixer = AscendTextGatedResidual(hc, use_combine=False, prefix=maybe_prefix(prefix, "hc_mixer"))
        self.mtp_prefix_conditioner = T1Conditioner(self.config, dtype)

    def forward(self, input_ids, positions, input_embeds=None):
        if input_embeds is None:
            raise ValueError("Qwen4 DMTP requires T1-conditioned input embeddings.")
        hidden = input_embeds.repeat(1, self.hc_count)
        for layer in self.layers:
            hidden = layer(positions, hidden)
        return self.hc_mixer.mix(hidden)[1]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # Context and Q/K use ordinary vLLM RMSNorm kernels. Fold the Gemma
        # offset on load. TextGR already handles the HC offset internally.
        def converted():
            for name, weight in weights:
                if name == "hidden_norm.weight" or name.endswith((".q_norm.weight", ".k_norm.weight")):
                    weight = (weight.float() + 1).to(weight.dtype)
                yield name, weight

        try:
            loaded = super().load_weights(converted())
        finally:
            missing = {
                f"{name}.{shard}"
                for name, module in self.named_modules()
                if isinstance(module, StackedColumnParallelLinear)
                for shard in module.pop_missing_shards()
            }
        missing.update(set(dict(self.named_parameters())) - {"embed_tokens.weight", "mask_embedding"} - loaded)
        if missing:
            raise ValueError(f"Incomplete Qwen4 DMTP checkpoint: {sorted(missing)}")
        return loaded


class Qwen4DMTPForCausalLM(DFlash2Qwen3ForCausalLM, DMTPQwen3ForCausalLM):
    model_cls = Qwen4DMTPModel
    speculator_config_class = DMTPQwen3ForCausalLM.speculator_config_class

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # The consecutive mask at offset 1 was replaced by T1, so the six
        # remaining mask embeddings start at mask_token_id + 1.
        base = self.config.dflash_config["mask_token_id"]
        self.register_buffer("mask_ids", torch.arange(base + 1, base + DMTP_BLOCK_SIZE - 1), persistent=False)

    def embed_dmtp_inputs(self, input_ids, mtp_hidden):
        input_ids.view(-1, DMTP_BLOCK_SIZE)[:, 2:] = self.mask_ids
        return super().embed_dmtp_inputs(input_ids, mtp_hidden)

    def process_weights_after_loading(self):
        super().process_weights_after_loading()
        prepare_model_textgr_weights(self.model)
