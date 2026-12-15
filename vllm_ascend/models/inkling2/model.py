# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from itertools import groupby
from pathlib import Path

import torch
from torch import nn
from vllm.distributed import get_tp_group
from vllm.ir.ops import rms_norm
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

from .attention import AscendInkling2Attention, shard_attention_weight
from .moe import AscendInkling2MoE, unpack_inkling2_experts
from .sconv import AscendInklingConvState
from .weights import layer_weights, shared_weights


class AscendInkling2AttentionBackend(AscendAttentionBackend):
    supports_unified_kv_cache = True

    @classmethod
    def get_runtime_shapes_and_dtypes(cls, *args, **kwargs):
        return AscendAttentionBackend.get_runtime_shapes_and_dtypes(*args, **kwargs)


class AscendInkling2DecoderLayer(nn.Module):
    def __init__(self, cfg, layer_id, quant_config):
        super().__init__()
        self.is_local = layer_id in cfg["local_layer_ids"]
        self.attn = AscendInkling2Attention(cfg, self.is_local)
        self.weights = layer_weights(cfg, layer_id, self.attn)
        self.mlp = AscendInkling2MoE(cfg, quant_config, layer_id)
        self.conv_states = nn.ModuleList()

    def register_visit(self, config, visit_id):
        prefix = "swa_" if self.is_local else ""
        kv_heads = getattr(config, prefix + "num_key_value_heads")
        head_dim = getattr(config, prefix + "head_dim")
        name = f"inkling_visits.{visit_id}"
        self.conv_states.append(
            AscendInklingConvState(
                num_kv_heads=kv_heads,
                head_dim=head_dim,
                hidden_size=config.hidden_size,
                kernel_size=config.sconv_kernel_size,
                prefix=f"{name}.inkling_conv_state",
                replicate_hidden=True,
            )
        )
        self.attn.cache_layers.append(
            Attention(
                num_heads=self.attn.num_heads,
                num_kv_heads=self.attn.num_kv_heads,
                head_size=head_dim,
                scale=head_dim**-0.5,
                prefix=f"{name}.attn",
                attn_backend=AscendInkling2AttentionBackend,
            )
        )


class AscendInkling2Model(nn.Module):
    def __init__(self, config, quant_config):
        super().__init__()
        self.cfg = config.to_dict()
        self.common = shared_weights(config)
        self.embed_tokens = VocabParallelEmbedding(config.padded_vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            AscendInkling2DecoderLayer(self.cfg, i, quant_config) for i in range(config.num_hidden_layers)
        )

    def embed_input_ids(self, input_ids):
        return rms_norm(
            self.embed_tokens(input_ids).float(), self.common["embed_norm.weight"].float(), self.cfg["rms_norm_eps"]
        ).bfloat16()


class AscendInkling2ForConditionalGeneration(nn.Module):
    model_cls: type[AscendInkling2Model]

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        self.model = self.model_cls(config, self.quant_config)
        self.lm_head = ParallelLMHead(config.padded_vocab_size, config.hidden_size, params_dtype=torch.float32)
        self.logits_processor = LogitsProcessor(
            config.padded_vocab_size, org_vocab_size=config.vocab_size, soft_cap=config.final_logit_softcapping
        )
        root = Path(vllm_config.model_config.model)
        index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        self.required_keys = {k for k in index if k.startswith("model.llm.")}

    def embed_input_ids(self, input_ids):
        return self.model.embed_input_ids(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_input_ids(input_ids)
        return self.model(positions, inputs_embeds)

    def compute_logits(self, hidden_states):
        return self.logits_processor(self.lm_head, hidden_states.float())

    def load_weights(self, weights):
        seen = set()
        tp = get_tp_group()
        names = {id(param): name for name, param in self.named_parameters()}
        loaded = set()

        def text_weights():
            for key, tensor in weights:
                if key in self.required_keys:
                    if key in seen:
                        raise ValueError(f"Duplicate weight {key}")
                    seen.add(key)
                    yield key, tensor

        tensors = unpack_inkling2_experts(text_weights(), self.quant_config, self.model.cfg["n_routed_experts"])
        for key, group in groupby(tensors, key=lambda item: item[0].partition(".mlp.experts.")[0]):
            if key not in self.required_keys:
                layer = self.model.layers[int(key.rsplit(".", 1)[-1])].mlp.layer
                expected = 0

                def expert_weights(group=group):
                    nonlocal expected
                    for name, tensor in group:
                        expected += 1
                        yield name.partition(".mlp.experts.")[2], tensor

                count = 0
                for param_name in layer.load_weights(expert_weights()):
                    loaded.add(names[id(layer.get_parameter(param_name))])
                    count += 1
                if count != expected:
                    raise ValueError(f"Loaded {count} of {expected} expert tensors for {key}")
                continue
            _, tensor = next(group)
            name = key.removeprefix("model.llm.")
            if name in ("embed.weight", "unembed.weight"):
                param = self.model.embed_tokens.weight if name == "embed.weight" else self.lm_head.weight
                param.weight_loader(param, tensor)
                loaded.add(names[id(param)])
                continue
            target = self.model.common
            if name.startswith("layers."):
                _, layer, name = name.split(".", 2)
                target = self.model.layers[int(layer)].weights
                if tp.world_size > 1 and name.startswith("attn."):
                    tensor = shard_attention_weight(name, tensor, tp.rank_in_group, tp.world_size)
            param = target[name]
            default_weight_loader(param, tensor)
            loaded.add(names[id(param)])
        missing = self.required_keys - seen
        if missing:
            raise ValueError(f"Missing text weights: {sorted(missing)[:6]}")
        return loaded
