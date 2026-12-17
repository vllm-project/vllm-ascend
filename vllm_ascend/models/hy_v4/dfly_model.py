# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from copy import deepcopy

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import maybe_prefix
from vllm.transformers_utils.configs.hy_v4 import HYV4Config
from vllm.utils.math_utils import round_up

from vllm_ascend.quantization.configs.compressed_tensors_config import (
    AscendCompressedTensorsConfig as CompressedTensorsConfig,
)

from .dfly_config import HYV4DFlySpeculatorConfig, _validate_block_fp8_config
from .model import HYV4DecoderLayer
from .weights import load_hy4_weights, skip_draft_weight


class HYV4DFlyQuantizationConfig(CompressedTensorsConfig):
    """Match draft linears against their checkpoint paths, without rewriting regexes."""

    model_prefix: str
    weight_block_size: list[int]

    @classmethod
    def for_model(cls, source: CompressedTensorsConfig, model_prefix: str) -> "HYV4DFlyQuantizationConfig":
        if source.quant_description is None:
            raise ValueError("DFly requires serialized compressed-tensors metadata")
        block_shape = _validate_block_fp8_config(source.quant_description)
        config = cls.from_config(deepcopy(source.quant_description))
        assert isinstance(config, cls)
        # ColumnParallelLinear reads this before allocating scales. Native FP8
        # still rejects interior or sharded partial tiles. Only the replicated
        # KV-A tail of the fused Q-A/KV-A projection needs the allowance.
        config.weight_block_size = block_shape
        config.model_prefix = f"{model_prefix}."
        config.packed_modules_mapping = HYV4DFlyForCausalLM.packed_modules_mapping.copy()
        return config

    def get_scheme_dict(self, layer: nn.Module, layer_name: str | None = None):
        if layer_name is not None and layer_name.startswith(self.model_prefix):
            local_name = layer_name.removeprefix(self.model_prefix)
            local_name = local_name.removeprefix("layers.")
            layer_name = f"model.dfly_layers.{local_name}"
        return super().get_scheme_dict(layer, layer_name)


class HYV4DFlyFusion(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        self.enorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(d, eps=config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(2 * d, d, bias=False, prefix=f"{prefix}.eh_proj", quant_config=quant_config)
        self.gate = nn.Parameter(torch.empty(d), requires_grad=False)

    def forward(self, anchors: torch.Tensor, target_hidden: torch.Tensor) -> torch.Tensor:
        fused, _ = self.eh_proj(torch.cat((self.enorm(anchors), self.hnorm(target_hidden)), -1))
        return anchors + self.gate * fused


class HYV4DFlyHiddenCorrection(nn.Module):
    def __init__(
        self,
        config: HYV4Config,
        prefix: str,
        quant_config: QuantizationConfig | None = None,
    ):
        super().__init__()
        d = config.hidden_size
        intermediate = config.hidden_correction_intermediate_size
        self.hidden_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.embed_norm = RMSNorm(d, eps=config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * d,
            [intermediate, intermediate],
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            quant_config=quant_config,
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate,
            d,
            bias=False,
            prefix=f"{prefix}.down_proj",
            quant_config=quant_config,
        )

    def forward(self, hidden: torch.Tensor, previous_embed: torch.Tensor) -> torch.Tensor:
        combined = torch.cat((self.hidden_norm(hidden), self.embed_norm(previous_embed)), -1)
        gate_up, _ = self.gate_up_proj(combined)
        delta, _ = self.down_proj(self.act(gate_up))
        return hidden + delta


class HYV4DFlyModel(nn.Module):
    def __init__(self, vllm_config: VllmConfig, prefix: str):
        super().__init__()
        spec = vllm_config.speculative_config
        assert spec is not None
        config = deepcopy(spec.draft_model_config.hf_config)
        if not getattr(config, "ascend_dfly", False):
            raise ValueError("Expected a derived hy_v4_dfly configuration")
        self.config = config
        quant_config = vllm_config.quant_config
        if isinstance(quant_config, CompressedTensorsConfig):
            quant_config = HYV4DFlyQuantizationConfig.for_model(quant_config, prefix)
        self.quant_config = quant_config
        self.query_width = spec.num_speculative_tokens + 1
        config.index_topk = round_up(
            config.target_index_topk + (config.context_local_window or 0) + self.query_width,
            128,
        )
        config.dfly_external_topk = True
        self.embed_tokens: VocabParallelEmbedding | None = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        max_rows = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices",
            torch.full(
                (config.num_hidden_layers, max_rows, config.index_topk),
                -1,
                dtype=torch.int32,
            ),
            persistent=False,
        )
        self.layers = nn.ModuleList(
            [
                HYV4DecoderLayer(
                    config,
                    vllm_config,
                    cache_config=vllm_config.cache_config,
                    quant_config=quant_config,
                    prefix=f"{prefix}.layers.{i}",
                    topk_indices_buffer=self.topk_indices[i],
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        for layer in self.layers:
            attn = layer.self_attn
            attn.use_hpc_gated_mla = False
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mtp_fusion = HYV4DFlyFusion(config, f"{prefix}.mtp_fusion", quant_config=quant_config)
        self.hidden_correction = HYV4DFlyHiddenCorrection(
            config, f"{prefix}.hidden_correction", quant_config=quant_config
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert self.embed_tokens is not None, "DFly embedding is not bound"
            inputs_embeds = self.embed_tokens(input_ids)
        hidden = inputs_embeds
        residual = None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        return self.norm(hidden + residual)


class HYV4DFlyForCausalLM(nn.Module):
    speculator_config_class = HYV4DFlySpeculatorConfig
    has_own_lm_head = False
    has_own_embed_tokens = False
    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.model = HYV4DFlyModel(vllm_config, maybe_prefix(prefix, "model"))
        self.config = self.model.config
        self.anchor_hidden = None
        self.has_own_embed_tokens = False
        self.lm_head: ParallelLMHead | None = None
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.logits_processor.use_all_gather = True

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        assert self.model.embed_tokens is not None, "DFly embedding is not bound"
        return self.model.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        inputs_embeds = inputs_embeds.clone()
        anchors = inputs_embeds[:: self.model.query_width]
        if self.anchor_hidden is not None:
            inputs_embeds[:: self.model.query_width] = self.model.mtp_fusion(
                anchors, self.anchor_hidden[: anchors.shape[0]]
            )
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        return self.model(input_ids, positions, inputs_embeds)

    def apply_hidden_correction(self, hidden: torch.Tensor, previous_ids: torch.Tensor) -> torch.Tensor:
        return self.model.hidden_correction(hidden, self.embed_input_ids(previous_ids))

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError("DFly requires the target LM head before computing logits")
        return self.logits_processor(self.lm_head, hidden_states)

    def precompute_and_store_context_kv(self, *args, **kwargs) -> None:
        # DFly aliases target KV; recomputing context would destroy trained KV.
        return

    def get_draft_attn_causal(self) -> list[bool]:
        return [True] * len(self.model.layers)

    def get_draft_kv_cache_layer_names(self) -> list[str]:
        return [layer.self_attn.mla_attn.mla_attn.layer_name for layer in self.model.layers]

    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["*.safetensors"]
    is_unused_checkpoint_weight = staticmethod(skip_draft_weight)

    def load_weights(self, weights) -> set[str]:
        return load_hy4_weights(self, weights, draft=True)
