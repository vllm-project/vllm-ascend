# SPDX-License-Identifier: Apache-2.0
"""Mistral 5 Nano BF16 text decoder."""

import torch
from torch import nn
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import StackedColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.utils import AutoWeightsLoader, maybe_prefix

# The registry only enables this module on vLLM builds with #75326.
from vllm.models.mistral.common.layer_pattern import (  # type: ignore[import-not-found]
    blocks_of_sublayers,
    get_ml5_layer_specs,
)
from vllm.models.mistral.mistral_large5.nvidia.model import (  # type: ignore[import-not-found]
    MistralLarge5ForCausalLM,
    _make_empty_wide_residual_intermediate_tensors_factory,
    map_ml5_weight_name,
)
from vllm.models.mistral.mistral_large5.nvidia.wide_residual import (  # type: ignore[import-not-found]
    WideResidualConnection,
    WideResidualReadout,
)

from .attention import NanoGDP, NanoMQA
from .moe import NanoFFN, NanoMoE
from .ops import copy_expert_shard, dequantize_expert_shard

_MAX_PENDING_EXPERT_BYTES = 64 * 1024 * 1024


class NanoBlock(nn.Module):
    def __init__(self, vllm_config, spec, prefix):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        residual_args = (config.num_residual_streams, config.wide_residual_max_forget)
        self.attention_wide_residual = WideResidualConnection(*residual_args)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if spec.is_linear_attention:
            self.self_attn = NanoGDP(vllm_config=vllm_config, prefix=f"{prefix}.self_attn", reduce_results=True)
        else:
            self.self_attn = NanoMQA(vllm_config, f"{prefix}.self_attn")
        self.mlp = None
        if spec.has_ffn:
            self.ffn_wide_residual = WideResidualConnection(*residual_args)
            self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if spec.is_moe:
                self.mlp = NanoMoE(config, f"{prefix}.mlp")
            else:
                self.mlp = NanoFFN(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    clamp_scale=config.activation_tanh_clamp_scale,
                    quant_config=None,
                    prefix=f"{prefix}.mlp",
                )

    def forward(self, positions, streams):
        # The routed branch reads the pre-mixer streams. The shared branch reads
        # the post-mixer streams after the first residual write.
        shortcut = None
        if isinstance(self.mlp, NanoMoE):
            shortcut = self.mlp.shortcut_wide_residual.read_normed(streams, self.mlp.shortcut_norm)
        x = self.attention_wide_residual.read_normed(streams, self.input_layernorm)
        streams = self.attention_wide_residual.write(streams, self.self_attn(positions, x))
        if self.mlp is None:
            return streams
        x = self.ffn_wide_residual.read_normed(streams, self.post_attention_layernorm)
        update = self.mlp(x, shortcut) if shortcut is not None else self.mlp(x)
        return self.ffn_wide_residual.write(streams, update)


class NanoModel(nn.Module):
    def __init__(self, vllm_config, prefix):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.layer_specs = get_ml5_layer_specs(config)
        self.num_residual_streams = config.num_residual_streams
        self.residual_in_fp32 = getattr(config, "residual_in_fp32", False)
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size, prefix=f"{prefix}.embed_tokens"
        )
        self.layers = nn.ModuleList(
            NanoBlock(vllm_config, spec, f"{prefix}.layers.{i}") for i, spec in enumerate(self.layer_specs)
        )
        self.wide_residual_readout = WideResidualReadout(self.num_residual_streams)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        hidden = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        if self.residual_in_fp32:
            hidden = hidden.float()
        streams = hidden.repeat(1, self.num_residual_streams)
        for layer in self.layers:
            streams = layer(positions, streams)
        return self.wide_residual_readout.read_normed(streams, self.norm)


class AscendNanoForCausalLM(MistralLarge5ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        # The upstream constructor hardwires sparse MQA and GPU routed experts.
        nn.Module.__init__(self)
        self.config = config = vllm_config.model_config.hf_text_config
        self.quant_config = None
        self.model = NanoModel(vllm_config, maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "lm_head"))
        self.logits_processor = LogitsProcessor(
            config.vocab_size, soft_cap=getattr(config, "softmax_tanh_gating", None)
        )
        self.make_empty_intermediate_tensors = _make_empty_wide_residual_intermediate_tensors_factory(
            config.hidden_size, config.num_residual_streams, self.model.residual_in_fp32
        )
        # The upstream Pixtral wrapper mirrors this metadata from the language model.
        self.expert_weights = []
        self.moe_layers = [layer.mlp.experts for layer in self.model.layers if isinstance(layer.mlp, NanoMoE)]
        self.num_moe_layers = len(self.moe_layers)
        self.num_expert_groups = config.n_group
        self.num_shared_experts = config.n_shared_experts
        self.num_routed_experts = self.num_logical_experts = config.n_routed_experts
        self.num_physical_experts = self.num_local_physical_experts = config.n_routed_experts
        self.num_redundant_experts = 0

    @torch.no_grad()
    def load_weights(self, weights):
        blocks = blocks_of_sublayers(self.config.hybrid_layer_pattern)
        rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()
        loaded_experts = set()
        pending: dict[tuple[str, int], tuple[str, torch.Tensor | torch.Size]] = {}
        pending_bytes = 0
        params = dict(self.named_parameters())

        def text_weights():
            nonlocal pending_bytes
            seen = set()
            for raw_name, tensor in weights:
                name = map_ml5_weight_name(raw_name, blocks)
                if name is None or ".indexer." in name or name.endswith((".qscale_weight", ".qscale_act")):
                    continue
                if ".experts." not in name:
                    if name in seen:
                        raise ValueError(f"Duplicate Nano text weight {raw_name}")
                    seen.add(name)
                    if tensor.dtype not in (torch.bfloat16, torch.float32):
                        raise ValueError(f"Expected BF16 or FP32 text weight for {raw_name}, got {tensor.dtype}")
                    yield name, tensor
                    continue

                prefix, suffix = name.split(".experts.")
                expert, projection, leaf = suffix.split(".")
                destination = f"{prefix}.experts.{projection}"
                index = int(expert)
                if not 0 <= index < self.num_routed_experts:
                    raise ValueError(f"Invalid expert index in {raw_name}")
                key = (destination, index)
                previous = pending.get(key)
                if (
                    key in loaded_experts
                    or leaf not in ("weight", "weight_scale")
                    or (previous and previous[0] == leaf)
                ):
                    raise ValueError(f"Unexpected or duplicate expert tensor {raw_name}")
                shard = copy_expert_shard(tensor, projection, rank, tp_size)
                target = params[destination][index]
                rows, packed_cols = shard.shape
                expanded_cols = packed_cols * (2 if leaf == "weight" else 32)
                if target.shape != (expanded_cols, rows):
                    raise ValueError(f"Unexpected {leaf} shape for {raw_name}: {shard.shape}")

                if previous is None:
                    if pending_bytes + shard.nbytes <= _MAX_PENDING_EXPERT_BYTES:
                        pending[key] = (leaf, shard)
                        pending_bytes += shard.nbytes
                    else:
                        # The final BF16 parameter already owns storage for this
                        # projection. BF16 represents every packed byte exactly.
                        target.view(-1)[: shard.numel()].copy_(shard.view(-1))
                        pending[key] = (leaf, shard.shape)
                    continue

                _, other = pending.pop(key)
                if isinstance(other, torch.Size):
                    other = target.view(-1)[: other.numel()].to(device="cpu", dtype=torch.uint8).view(other)
                else:
                    pending_bytes -= other.nbytes
                weight, scale = (shard, other) if leaf == "weight" else (other, shard)
                target.copy_(dequantize_expert_shard(weight, scale))
                loaded_experts.add(key)

        loaded = AutoWeightsLoader(self).load_weights(text_weights(), mapper=self._packed_weights_mapper())
        expected = self.num_moe_layers * self.num_routed_experts * 2
        if pending or len(loaded_experts) != expected:
            raise ValueError(
                f"Incomplete Nano expert checkpoint: loaded {len(loaded_experts)} of {expected} projections"
            )
        loaded.update(name for name, _ in loaded_experts)
        # Pixtral consumes the inner loader's result, so the outer default loader
        # cannot detect missing parameters or a partially filled QKV/conv stack.
        missing = params.keys() - loaded
        for name, module in self.named_modules():
            if isinstance(module, StackedColumnParallelLinear):
                missing.update(f"{name}.{shard}" for shard in module.pop_missing_shards())
        if missing:
            raise ValueError(f"Incomplete Nano text checkpoint, missing {sorted(missing)[:8]}")
        return loaded
