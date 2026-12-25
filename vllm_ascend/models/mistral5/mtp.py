# SPDX-License-Identifier: Apache-2.0
"""Native sequential MTP for the Nano checkpoint."""

from copy import copy
from functools import partial

from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
from vllm.model_executor.models.utils import maybe_prefix
from vllm.models.mistral.mistral5.nvidia import mtp  # type: ignore[import-not-found]

from vllm_ascend.ascend_config import get_ascend_config

from .attention import NanoMQA
from .model import NanoMoE, load_nano_weights


class NanoMTPBlock(mtp.Mistral5MTPDecoderLayer):
    def __init__(self, draft, prefix, sparse):
        nn.Module.__init__(self)
        config = draft.model_config.hf_text_config
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = NanoMQA(draft, f"{prefix}.self_attn", sparse, has_indexer=True)
        self.has_shortcut = True
        self.mlp = NanoMoE(config, f"{prefix}.mlp", wide_residual=False)


class NanoMTPModel(mtp.Mistral5MTPModel):
    def __init__(self, draft, layer_offset, prefix, sparse):
        nn.Module.__init__(self)
        self.do_not_compile = True
        self.config = config = draft.model_config.hf_text_config
        self.layer_offset = layer_offset
        hidden = config.hidden_size
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, hidden, prefix=f"{prefix}.embed_tokens")
        self.norm_e = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.norm_h = RMSNorm(hidden, eps=config.rms_norm_eps)
        self.eagle_linear = mtp.Mistral5MTPInputProjection(
            2 * hidden, hidden, bias=False, input_is_parallel=True, prefix=f"{prefix}.eagle_linear"
        )
        self.layers = nn.ModuleDict({str(layer_offset): NanoMTPBlock(draft, f"{prefix}.layers.{layer_offset}", sparse)})
        self.norm = RMSNorm(hidden, eps=config.rms_norm_eps)


class AscendMistral5NanoMTP(mtp.Mistral5MTP):
    """Keep Core's MTP forward, TP input projection, weight mapping and target sharing."""

    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        draft = copy(vllm_config)
        draft.model_config = vllm_config.speculative_config.draft_model_config
        self.config = config = draft.model_config.hf_text_config
        if not (
            config.num_hidden_layers == 1
            and config.mtp_norm_strategy == "megatron"
            and config.latent_moe_shortcut
            and config.ffn_layer_types == ["moe"]
        ):
            raise ValueError("Expected Nano's single-layer shortcut MoE draft with Megatron norms")
        self.quant_config = draft.quant_config = None
        self.layer_offset = vllm_config.model_config.get_total_num_hidden_layers()
        self.sparse = vllm_config.model_config.max_model_len > config.nano_topk
        self.model = NanoMTPModel(draft, self.layer_offset, maybe_prefix(prefix, "model"), self.sparse)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size, prefix=maybe_prefix(prefix, "lm_head"))
        self.logits_processor = LogitsProcessor(
            config.vocab_size, soft_cap=getattr(config, "softmax_tanh_gating", None)
        )
        self.packed_mxfp4 = get_ascend_config().enable_mxfp4_expert_gmm
        self._packed_experts_ready = False
        self.num_moe_layers = 1
        self.num_routed_experts = config.n_routed_experts

    def load_weights(self, weights):
        mapper = partial(mtp.map_mistral5_mtp_weight_name, layer_offset=self.layer_offset, latent_moe_shortcut=True)
        # Core replaces these placeholders with the target's modules after loading.
        return load_nano_weights(self, weights, mapper, self.sparse, ("model.embed_tokens.weight", "lm_head.weight"))
