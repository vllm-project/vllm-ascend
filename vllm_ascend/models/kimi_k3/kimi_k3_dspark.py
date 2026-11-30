# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 MLA DSpark draft model for Ascend."""

from collections.abc import Iterable
from dataclasses import replace

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    _merge_multimodal_embeddings,
    get_draft_quant_config,
    maybe_prefix,
)
from vllm.models.kimi_k3.amd.linear import KimiMLP
from vllm.models.kimi_k3.nvidia.dspark_mla import (
    K3DSparkDecoderLayer as UpstreamK3DSparkDecoderLayer,
)
from vllm.models.kimi_k3.nvidia.dspark_mla import (
    K3DSparkForCausalLM as UpstreamK3DSparkForCausalLM,
)
from vllm.models.kimi_k3.nvidia.dspark_mla import (
    K3DSparkModel as UpstreamK3DSparkModel,
)

from vllm_ascend.ascend_config import is_kimi_c8_config
from vllm_ascend.models.kimi_k3.kimi_k3 import (
    AscendKimiMLAAttention,
)
from vllm_ascend.models.qwen3_dspark import align_draft_weights
from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla


def _uses_causal_draft_attention(config) -> bool:
    dflash_config = getattr(config, "dflash_config", None)
    if isinstance(dflash_config, dict) and "causal" in dflash_config:
        return bool(dflash_config["causal"])
    return bool(getattr(config, "full_attention_causal", False))


def _normalize_dspark_mla_cache(
    kv_cache: object,
    kv_lora_rank: int,
) -> tuple[torch.Tensor, ...] | object:
    """Expose the NoPE/RoPE logical views consumed by MLA writers."""
    if isinstance(kv_cache, torch.Tensor):
        return (
            kv_cache[..., :kv_lora_rank],
            kv_cache[..., kv_lora_rank:],
        )
    return kv_cache


class AscendK3DSparkDecoderLayer(UpstreamK3DSparkDecoderLayer):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config,
        layer_idx: int,
        start_layer_id: int,
        prefix: str,
    ) -> None:
        # The upstream constructor hard-codes NVIDIA attention and MLP
        # components. Keep its class contract while constructing the Ascend
        # equivalents below.
        nn.Module.__init__(self)
        quant_config = get_draft_quant_config(vllm_config)
        layer_prefix = maybe_prefix(
            prefix,
            f"layers.{start_layer_id + layer_idx}",
        )
        if is_kimi_c8_config(vllm_config):
            # DSpark retains the target VllmConfig while using independent draft
            # quantization. Register this role before the upstream NoPE-first
            # constructor creates the attention impl; RoPE is installed only later.
            draft_prefix = f"{layer_prefix}.self_attn"
            draft_prefixes = getattr(vllm_config, "_kimi_c8_draft_layer_prefixes", ())
            if draft_prefix not in draft_prefixes:
                vllm_config._kimi_c8_draft_layer_prefixes = (*draft_prefixes, draft_prefix)
        self.self_attn = AscendKimiMLAAttention(
            config=config,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            use_output_gate=False,
            use_rope=True,
            cache_config=vllm_config.cache_config,
            quant_config=quant_config,
            prefix=f"{layer_prefix}.self_attn",
            non_causal_multi_token_decode=not _uses_causal_draft_attention(config),
            disable_mlapo=True,
        )
        self.mlp = KimiMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{layer_prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(
                hidden_states,
                residual,
            )
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )
        hidden_states, residual = self.post_attention_layernorm(
            hidden_states,
            residual,
        )
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class AscendK3DSparkModel(UpstreamK3DSparkModel):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int,
        prefix: str,
    ) -> None:
        # The upstream constructor hard-codes CUDA/NVIDIA attention and decoder
        # classes.  Initialize only the module base, then keep the upstream
        # model methods while constructing the Ascend-specific components.
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        draft_model_config = vllm_config.speculative_config.draft_model_config
        assert draft_model_config is not None
        self.config = draft_model_config.hf_config
        self.quant_config = get_draft_quant_config(vllm_config)
        self.embed_tokens: nn.Module | None = None
        # The draft config used for construction reports PP=1; query the real
        # PP group, the same signal maybe_share_target_embed uses.
        if get_pp_group().world_size > 1:
            # PP stages after the first cannot alias the target's stage-0
            # embedding; own the frozen copy shipped in the draft checkpoint.
            self.embed_tokens = VocabParallelEmbedding(
                self.config.vocab_size,
                self.config.target_hidden_size,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )

        self.context_proj = ColumnParallelLinear(
            self.config.target_hidden_size * self.config.num_target_layers,
            self.config.hidden_size,
            bias=False,
            return_bias=False,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "context_proj"),
            gather_output=True,
        )
        self.context_norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )
        self.layers = nn.ModuleList(
            [
                AscendK3DSparkDecoderLayer(
                    vllm_config=vllm_config,
                    config=self.config,
                    layer_idx=layer_idx,
                    start_layer_id=start_layer_id,
                    prefix=prefix,
                )
                for layer_idx in range(self.config.num_hidden_layers)
            ]
        )
        self.final_norm = RMSNorm(
            self.config.hidden_size,
            eps=self.config.rms_norm_eps,
        )
        self.markov_head = DSparkMarkovHead(
            self.config.vocab_size,
            self.config.draft_vocab_size,
            self.config.markov_rank,
            prefix=maybe_prefix(prefix, "markov_head"),
        )

    def _start_flash_mla_metadata(self) -> None:
        """Start draft FlashMLA metadata before the draft layer loop."""
        if not is_forward_context_available():
            return
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return
        started = set()
        for layer in self.layers:
            self_attn = getattr(layer, "self_attn", None)
            impl = getattr(self_attn, "impl", None)
            if impl is None or not hasattr(impl, "start_flash_mla_metadata"):
                continue
            layer_name = getattr(self_attn, "layer_name", None) or getattr(impl, "layer_name", None)
            layer_metadata = attn_metadata.get(layer_name)
            flash = (
                layer_metadata.get_external_flashmla(getattr(impl, "flash_mla_layout", None))
                if layer_metadata is not None
                else None
            )
            if (
                flash is None
                or not getattr(flash, "metadata_async", False)
                or getattr(layer_metadata, "num_decode_tokens", 0) <= 0
                or id(flash) in started
            ):
                continue
            impl.start_flash_mla_metadata(layer_metadata)
            started.add(id(flash))

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: (
            torch.Tensor | list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None
        ) = None,
    ) -> None:
        if context_slot_mapping is None or context_states.numel() == 0:
            return
        per_layer_slot_mapping = isinstance(context_slot_mapping, (list, tuple))
        cos, sin = get_cos_and_sin_mla(context_positions)
        for layer_idx, layer in enumerate(self.layers):
            attn = layer.self_attn
            slots = context_slot_mapping[layer_idx] if per_layer_slot_mapping else context_slot_mapping
            if slots is None:
                continue
            kv_cache = attn.kv_cache
            assert attn.impl.kv_lora_rank is not None
            normalized_cache = _normalize_dspark_mla_cache(kv_cache, attn.impl.kv_lora_rank)
            if attn.impl._cache_requires_prolog_v3_writer(normalized_cache):
                attn.impl.exec_context_kv_prolog_v3(
                    context_states,
                    cos,
                    sin,
                    normalized_cache,
                    slots,
                )
                continue

            assert attn.fused_qkv_a_proj is not None
            assert attn.q_lora_rank is not None
            qkv_lora = attn.fused_qkv_a_proj(context_states)[0]
            kv_no_split = qkv_lora[..., attn.q_lora_rank :].contiguous()
            # Context writes bypass MLA forward's fused-cache view split.
            kv_cache = normalized_cache
            attn.impl.exec_kv_prefill(
                kv_no_split,
                cos,
                sin,
                kv_cache,
                slots,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Keep draft metadata on its private side stream from the beginning of
        # every step, allowing embedding and the rest of the draft pipeline to
        # overlap with schedule construction.
        self._start_flash_mla_metadata()
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        hidden_states = inputs_embeds
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
        hidden_states, _ = self.final_norm(hidden_states, residual)
        return hidden_states


class AscendK3DSparkForCausalLM(UpstreamK3DSparkForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        nn.Module.__init__(self)
        assert vllm_config.speculative_config is not None
        self.draft_model_config = vllm_config.speculative_config.draft_model_config
        assert self.draft_model_config is not None
        self.config = self.draft_model_config.hf_config
        target_layer_num = vllm_config.model_config.get_num_layers(vllm_config.parallel_config)
        self.model = AscendK3DSparkModel(
            vllm_config=vllm_config,
            start_layer_id=target_layer_num,
            prefix=maybe_prefix(prefix, "model"),
        )
        self.lm_head: nn.Module | None = None
        self._owns_embed_tokens = get_pp_group().world_size > 1
        if self._owns_embed_tokens:
            # The draft runs on the last PP stage, where the target embedding
            # (stage 0) cannot be aliased. Declare ownership so the loader's
            # share check keeps the checkpoint copy instead of raising.
            self.has_own_embed_tokens = True
        self.logits_processor = LogitsProcessor(
            self.config.draft_vocab_size,
            scale=getattr(self.config, "logit_scale", 1.0),
        )

    def post_process(self, vllm_config: VllmConfig) -> None:
        align_draft_weights(self, self.model.context_proj, vllm_config)

    def configure_target_aux_hidden_capture(self, target_model: nn.Module) -> None:
        """Select the raw-prefix-sum inputs required by this MLA checkpoint."""
        target = target_model.get_language_model() if hasattr(target_model, "get_language_model") else target_model
        setter = getattr(target, "set_dspark_aux_capture_materialized", None)
        if setter is None:
            raise ValueError("K3 MLA DSpark requires a target supporting raw-prefix-sum auxiliary capture.")
        config = self.config
        target_layers = getattr(config, "dspark_target_layer_ids", None) or getattr(config, "target_layer_ids", None)
        boundaries = tuple(int(layer) + 1 for layer in (target_layers or ()))
        aux_layers = getattr(target.model, "aux_hidden_state_layers", None)
        if (
            aux_layers is None
            or tuple(aux_layers) != boundaries
            or target.model.config.hidden_size != config.target_hidden_size
        ):
            raise ValueError("K3 MLA draft and target auxiliary states are incompatible.")
        setter(False)

    def get_draft_attn_causal(self) -> list[bool]:
        causal = _uses_causal_draft_attention(self.config)
        return [causal] * len(self.model.layers)

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        """Load the per-layer KV projections used by the Ascend draft model.

        Upstream additionally duplicates these weights into a CUDA-specific
        cross-layer ``context_kv_proj``.  Ascend deliberately retains the
        quantization-aware per-layer projections, so use vLLM's public loader
        interface without creating that extra packed parameter.
        """
        loader = AutoWeightsLoader(self)
        mapper = self.hf_to_vllm_mapper
        if self._owns_embed_tokens:
            # Keep the frozen embedding without duplicating upstream mappings.
            mapper = replace(
                mapper,
                orig_to_new_substr={
                    key: value for key, value in mapper.orig_to_new_substr.items() if key != "embed_tokens"
                },
            )
        checkpoint_lm_head = None

        def weights_without_lm_head():
            nonlocal checkpoint_lm_head
            for name, weight in weights:
                # Intercept before the inherited mapper discards lm_head.
                if name == "lm_head.weight" or name.endswith(".lm_head.weight"):
                    if checkpoint_lm_head is not None:
                        raise ValueError("Multiple K3 DSpark checkpoint LM heads were found.")
                    checkpoint_lm_head = weight
                else:
                    yield name, weight

        loaded_weights = loader.load_weights(weights_without_lm_head(), mapper=mapper)
        if checkpoint_lm_head is None:
            logger.debug("No K3 DSpark checkpoint LM head; using target sharing/alignment.")
            return loaded_weights

        expected_shape = (self.config.vocab_size, self.config.hidden_size)
        if tuple(checkpoint_lm_head.shape) != expected_shape:
            raise ValueError(
                f"K3 DSpark checkpoint LM head shape {tuple(checkpoint_lm_head.shape)} does not match {expected_shape}."
            )
        # load_weights runs outside BaseModelLoader's device context.
        with torch.device(self.model.context_proj.weight.device):
            lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                params_dtype=self.draft_model_config.dtype,
                prefix="lm_head",
            )
        weight_loader = getattr(lm_head.weight, "weight_loader", default_weight_loader)
        weight_loader(lm_head.weight, checkpoint_lm_head)
        self.lm_head = lm_head
        # The checkpoint head already consumes draft hidden states. Ownership
        # prevents target sharing/alignment from replacing or rotating it.
        self.has_own_lm_head = True
        loaded_weights.add("lm_head.weight")
        logger.info("Loaded K3 DSpark checkpoint LM head, local shape: %s", tuple(lm_head.weight.shape))
        return loaded_weights

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Embed draft tokens and replace multimodal placeholder positions.

        vLLM 0.27 passes the target model's precomputed multimodal embeddings
        through the speculative proposer.  K3 DSpark shares the target token
        embedding but upstream still exposes the older text-only method
        signature, so adapt that interface without duplicating the vision
        tower in the draft model.
        """
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0 or is_multimodal is None:
            return self.model.embed_input_ids(input_ids)

        # Placeholder ids are overwritten below.  Mask them before the shared
        # vocabulary lookup so out-of-vocabulary multimodal ids are safe too.
        text_input_ids = input_ids.masked_fill(
            is_multimodal.to(device=input_ids.device, non_blocking=True),
            0,
        )
        inputs_embeds = self.model.embed_input_ids(text_input_ids)
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )
