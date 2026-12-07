# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 MLA DSpark draft model for Ascend."""

from collections.abc import Iterable
from copy import copy
from dataclasses import replace

import torch
import torch_npu
from torch import nn
from vllm.config import CacheConfig, VllmConfig
from vllm.distributed import get_pp_group
from vllm.logger import logger
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.qwen3_dspark import DSparkMarkovHead
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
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

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.kimi_k3.kimi_k3 import (
    AscendKimiMLAAttention,
    store_mla_draft_context_kv,
)
from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla
from vllm_ascend.quantization.configs.modelslim_config import AscendModelSlimConfig
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


def _uses_causal_draft_attention(config) -> bool:
    dflash_config = getattr(config, "dflash_config", None)
    if isinstance(dflash_config, dict) and "causal" in dflash_config:
        return bool(dflash_config["causal"])
    return bool(getattr(config, "full_attention_causal", False))


class AscendK3DSparkDecoderLayer(UpstreamK3DSparkDecoderLayer):
    def __init__(
        self,
        *,
        config,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        layer_idx: int,
        start_layer_id: int,
        prefix: str,
    ) -> None:
        # The upstream constructor hard-codes NVIDIA attention and MLP
        # components. Keep its class contract while constructing the Ascend
        # equivalents below.
        nn.Module.__init__(self)
        layer_prefix = maybe_prefix(
            prefix,
            f"layers.{start_layer_id + layer_idx}",
        )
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
            cache_config=cache_config,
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
        if (
            vllm_config.speculative_config.method == "dspark"
            and self.config.model_type == "k3_dspark"
            and isinstance(self.quant_config, AscendModelSlimConfig)
        ):
            # ModelSlim describes a standalone draft. Align its recipe with the
            # names used by this model's projections and attention backend.
            self.quant_config = copy(self.quant_config)
            self.quant_config.packed_modules_mapping = self.quant_config.packed_modules_mapping.copy()
            self.quant_config.apply_vllm_mapper(
                WeightsMapper(
                    orig_to_new_prefix={
                        f"layers.{idx}.": maybe_prefix(prefix, f"layers.{start_layer_id + idx}.")
                        for idx in range(self.config.num_hidden_layers)
                    }
                )
            )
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
                    config=self.config,
                    cache_config=vllm_config.cache_config,
                    quant_config=self.quant_config,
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

    @torch.no_grad()
    def _prepare_context_kv_prolog(self) -> None:
        """Pack all draft layers' KV-only projections into a single BF16 KN_NZ weight."""
        self._ctx_kv_prolog_ready = False
        num_layers = len(self.layers)
        if not is_950() or not (1 <= num_layers <= 5):
            return
        w_slices: list[torch.Tensor] = []
        for layer in self.layers:
            attn = layer.self_attn
            proj = getattr(attn, "fused_qkv_a_proj", None)
            ln = getattr(attn.impl, "kv_a_layernorm", None)
            if (
                not getattr(attn.impl, "use_quant_flashmla", False)
                or proj is None
                or ln is None
                or not isinstance(getattr(proj, "quant_method", None), UnquantizedLinearMethod)
                or getattr(proj, "bias", None) is not None
                or proj.weight.is_meta
                or proj.weight.data.ndim != 2
                or proj.weight.data.dtype != torch.bfloat16
                or proj.weight.data.device.type != "npu"
                or attn.q_lora_rank is None
                or attn.impl.kv_lora_rank != 512
                or attn.impl.qk_rope_head_dim != 64
                or ln.weight.data.dtype != torch.bfloat16
                or ln.weight.data.shape != (512,)
            ):
                return
            w_raw = proj.weight.data
            w_nd = (
                torch_npu.npu_format_cast(w_raw.t(), ACL_FORMAT_FRACTAL_ND).t()
                if w_raw.ndim == 2 and not w_raw.is_contiguous() and w_raw.stride(0) == 1
                else torch_npu.npu_format_cast(w_raw, ACL_FORMAT_FRACTAL_ND)
            )
            if w_nd.shape[0] != attn.q_lora_rank + 576:
                return
            w_slices.append(w_nd[attn.q_lora_rank :, :].t().contiguous())

        w_5l_kn_nz = torch_npu.npu_format_cast(torch.cat(w_slices, dim=1).contiguous(), ACL_FORMAT_FRACTAL_NZ)
        if hasattr(self, "_ctx_kv_w_kn_nz") and self._ctx_kv_w_kn_nz.shape == w_5l_kn_nz.shape:
            self._ctx_kv_w_kn_nz.copy_(w_5l_kn_nz)
        else:
            self._ctx_kv_w_kn_nz = w_5l_kn_nz
        self._ctx_kv_prolog_ready = True

    @torch.inference_mode()
    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: (
            torch.Tensor | list[torch.Tensor | None] | tuple[torch.Tensor | None, ...] | None
        ) = None,
    ) -> None:
        if context_states.numel() == 0:
            return
        cos, sin = get_cos_and_sin_mla(context_positions)
        if not hasattr(self, "_ctx_kv_prolog_ready"):
            self._prepare_context_kv_prolog()

        # Project all layers in one GEMM. Each layer retains its own normalization and scale.
        if (
            getattr(self, "_ctx_kv_prolog_ready", False)
            and context_states.dtype == torch.bfloat16
            and context_states.dim() == 2
            and context_slot_mapping is not None
        ):
            num_layers = len(self.layers)
            shared_slots: torch.Tensor | None = None
            if isinstance(context_slot_mapping, torch.Tensor):
                shared_slots = context_slot_mapping
            elif (
                isinstance(context_slot_mapping, (list, tuple))
                and len(context_slot_mapping) == num_layers
                and context_slot_mapping[0] is not None
                and all(
                    s is not None
                    and (
                        s is context_slot_mapping[0]
                        or (
                            s.data_ptr() == context_slot_mapping[0].data_ptr()
                            and s.shape == context_slot_mapping[0].shape
                            and s.stride() == context_slot_mapping[0].stride()
                            and s.dtype == context_slot_mapping[0].dtype
                        )
                    )
                    for s in context_slot_mapping
                )
            ):
                shared_slots = context_slot_mapping[0]
            if shared_slots is not None and shared_slots.dim() == 1 and shared_slots.numel() == context_states.shape[0]:
                raw_caches = [layer.self_attn.kv_cache for layer in self.layers]
                if all(
                    isinstance(cache, torch.Tensor)
                    and cache.dtype == torch.float8_e4m3fn
                    and cache.shape[1:] in ((128, 1, 576), (1, 18, 128, 32))
                    and layer.self_attn.impl.use_quant_flashmla
                    and layer.self_attn.impl.use_mla_rope
                    and not layer.self_attn.impl.use_pcp
                    and layer.self_attn.impl._flashmla_writer_buffers is not None
                    and layer.self_attn.impl._flashmla_writer_buffers[2].numel() >= context_states.shape[0]
                    and layer.self_attn.impl._quant_flashmla_writer_scales is not None
                    for cache, layer in zip(raw_caches, self.layers)
                ):
                    packed_kv = torch.matmul(context_states, self._ctx_kv_w_kn_nz)
                    for layer, cache, kv in zip(self.layers, raw_caches, packed_kv.split(576, dim=-1)):
                        # Split the admitted FP8 page layout into latent and rotary views.
                        cache_views = cache.split((16, 2), dim=2) if cache.ndim == 5 else cache.split((512, 64), dim=-1)
                        layer.self_attn.impl.exec_kv_prefill(
                            kv.contiguous(),
                            cos,
                            sin,
                            cache_views,
                            shared_slots,
                            return_bf16_kv=False,
                        )
                    return

        store_mla_draft_context_kv(self.layers, context_states, cos, sin, context_slot_mapping)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        self.model._prepare_context_kv_prolog()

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
