# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash text execution with upstream model/loading logic."""

from contextlib import contextmanager
from dataclasses import replace
from itertools import chain

import torch
from torch import nn
from vllm.config import CUDAGraphMode
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.hy_v4.common.mm_preprocess import HYV4VLDummyInputsBuilder, HYV4VLMultiModalProcessor
from vllm.models.hy_v4.common.vl_model import HYV4VLForConditionalGeneration
from vllm.models.hy_v4.nvidia.hc import HYV4HCLayer
from vllm.models.hy_v4.nvidia.model import HYV4DecoderLayer, HYV4ForCausalLM, HYV4Model
from vllm.models.hy_v4.weight_utils import remap_block_fp8_scale
from vllm.models.hy_v4_flash.amd.moe import HYV4FlashFeedForward, HYV4FlashMoE
from vllm.models.hy_v4_flash.common.engram import loads_dummy_weights
from vllm.models.hy_v4_flash.common.vl_model import HYV4FlashVLForConditionalGeneration as UpstreamFlashVL
from vllm.models.hy_v4_flash.common.vl_model import HYV4FlashVLProcessingInfo
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM, HYV4FlashModel
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_ascend.ascend_config import get_ascend_config, is_local_uva_engram
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod
from vllm_ascend.utils import vllm_version_is

from .attention import AscendHYV4FlashAttention
from .attention_backend import FlashAttentionBackend
from .config import group_hy4_packed_cache
from .dfly_config import DFLY_CHECKPOINT_PREFIX, extra_target_ignored_prefixes
from .engram import FlashEngram, FlashModelState, FlashNgramHashState, attach_flash_tables


def validate_runtime(config):
    model = config.model_config
    parallel = config.parallel_config
    if config.compilation_config.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
        raise ValueError("HY4 Flash supports eager or FULL_DECODE_ONLY ACLGraph execution")
    if config.speculative_config is not None and getattr(config.speculative_config, "method", None) != "dfly":
        raise ValueError("HY4 Flash speculative decoding requires DFly")
    if get_ascend_config().enable_fused_mc2:
        raise ValueError("HY4 Flash minimal serving requires additional_config.enable_fused_mc2=0")
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
    ):
        raise ValueError("HY4 Flash minimal serving requires PP=PCP=DCP=1")
    if parallel.use_sequence_parallel_moe or parallel.enable_eplb or parallel.enable_dbo:
        raise ValueError("HY4 Flash minimal serving does not enable sequence parallelism, EPLB or DBO")
    if model.dtype != torch.bfloat16 or model.quantization not in (None, "fp8", "ascend"):
        raise ValueError("HY4 Flash requires BF16 compute with BF16, block-FP8 or ModelSlim MXFP4 weights")
    if model.quantization == "fp8" and tuple(config.quant_config.weight_block_size or ()) != (128, 128):
        raise ValueError("HY4 Flash requires 128x128 block-FP8 checkpoint scales")
    if model.quantization == "ascend":
        description = config.quant_config.quant_description
        if (
            description.get("model_quant_type") not in ("W4A8_MXFP", "W4A4_MXFP4")
            or description.get("group_size", 32) != 32
        ):
            raise ValueError("HY4 Flash ModelSlim requires W4A8_MXFP or W4A4_MXFP4 with group size 32")
    if not FlashAttentionBackend.supports_kv_cache_dtype(config.cache_config.cache_dtype):
        raise ValueError("HY4 Flash requires BF16 or FP8 KV cache")
    if not model.enforce_eager and config.cache_config.cache_dtype != "fp8":
        raise ValueError("HY4 Flash target ACLGraph requires FP8 KV cache")
    storage = config.engram_config
    if storage.disk_offload or storage.embedding_across_dp:
        raise ValueError("HY4 Flash Engram does not support disk offload or DP head sharding")
    if config.lora_config is not None:
        raise ValueError("HY4 Flash minimal serving does not support LoRA")
    if getattr(model, "is_multimodal_model", False):
        mm = model.get_multimodal_config()
        if any(mm.get_limit_per_prompt(kind) for kind in ("image", "video")):
            raise ValueError("HY4 Flash minimal serving requires image and video limits of zero")


class _ClampedMXFP8MoE(AscendW8A8MXFP8DynamicFusedMoEMethod):
    def supports_fused_activation(self, activation):
        # Use the shared explicit activation/clamp path. The fused MXFP8 SiLU
        # path has no pre-SiLU clamp argument, which changes this model's math.
        return False


class _ClampedW4A8MoE(AscendW4A8MXFPDynamicFusedMoEMethod):
    # Keep the public GMM/quantization methods, with explicit pre-SiLU clamp.
    fused_activations: frozenset[str] = frozenset()


class _ClampedW4A4MoE(AscendW4A4MXFP4DynamicFusedMoEMethod):
    fused_activations: frozenset[str] = frozenset()


def preserve_expert_clamp(mlp):
    method = mlp.experts.routed_experts.quant_method
    scheme = getattr(method, "quant_method", None)
    if isinstance(scheme, AscendFp8BlockFusedMoEMethod):
        scheme.mxfp8_method = _ClampedMXFP8MoE()
    elif isinstance(scheme, AscendW4A8MXFPDynamicFusedMoEMethod):
        method.quant_method = _ClampedW4A8MoE()
    elif isinstance(scheme, AscendW4A4MXFP4DynamicFusedMoEMethod):
        method.quant_method = _ClampedW4A4MoE()


class AscendFlashDecoderLayer(HYV4DecoderLayer):
    def __init__(
        self,
        config,
        vllm_config,
        cache_config=None,
        quant_config=None,
        prefix="",
        topk_indices_buffer=None,
        ihc_sequence_parallel=False,
    ):
        nn.Module.__init__(self)
        self.config, self.hidden_size = config, config.hidden_size
        self.layer_idx = int(prefix.rsplit(".", 1)[1])
        self.enable_ihc = config.enable_ihc
        self.defer_reduction = False
        self.self_attn = AscendHYV4FlashAttention(vllm_config, config, self.layer_idx, f"{prefix}.self_attn")
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        dense = config.mlp_layer_types[self.layer_idx] == "dense"
        self.mlp = (HYV4FlashFeedForward if dense else HYV4FlashMoE)(config, quant_config, f"{prefix}.mlp")
        self.block_type = "feedforward" if dense else "moe"
        if not dense and config.swiglu_limit > 0:
            preserve_expert_clamp(self.mlp)
        self.hc_attn_layer = HYV4HCLayer(config, self.layer_idx, prefix=f"{prefix}.hc_attn_layer")
        self.hc_mlp_layer = HYV4HCLayer(config, self.layer_idx, prefix=f"{prefix}.hc_mlp_layer")
        self.ihc_attn_boundary = self.ihc_mlp_boundary = None


class AscendFlashModel(HYV4FlashModel):
    decoder_layer_cls = AscendFlashDecoderLayer

    def __init__(self, *, vllm_config, prefix=""):
        # The native attention layer owns registration and packed-cache geometry.
        HYV4Model.__init__(self, vllm_config=vllm_config, prefix=prefix)
        self.init_engram(vllm_config, prefix)
        self.engram_hash_indices = {layer_id - 1: index for index, layer_id in enumerate(self.local_engram_layer_ids)}

    def init_engram(self, vllm_config, prefix):
        self.uses_dfly = vllm_config.speculative_config is not None
        self.loaded_parts = {}
        self.engram_hash = None
        self.local_engram_layer_ids = list(self.config.engram_layer_ids or ())
        if self.local_engram_layer_ids:
            self.engram_hash = FlashNgramHashState(self.config, dummy=loads_dummy_weights(vllm_config))
            self.engram_hash.use_fused_prefill = True
            for layer_id in self.local_engram_layer_ids:
                self.layers[layer_id - 1].engram_layer = FlashEngram(
                    vllm_config, self.engram_hash.layout, layer_id, f"{prefix}.layers.{layer_id - 1}.engram_layer"
                )
                layer = self.layers[layer_id - 1]
                layer.engram_layer.metadata_layer_name = layer.self_attn.layer_name
        self.token_lookback_depth = self.config.engram_max_ngram_size - 1 if self.local_engram_layer_ids else 0

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        prepared_engram=None,
    ):
        hidden = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        hashes = rows = None
        if prepared_engram is not None:
            hashes, rows = prepared_engram
        elif self.engram_hash is not None:
            if input_ids is None:
                raise ValueError("Flash Engram requires original input token IDs")
            hashes = input_ids.new_empty(
                (len(self.local_engram_layer_ids), input_ids.numel(), self.engram_hash.offsets.shape[1]),
                dtype=torch.int32,
            )
            layer_name = self.layers[self.start_layer].self_attn.layer_name
            self.engram_hash.prepare_hashes_with_output(input_ids, lookback_token_ids, layer_name, hashes)
        for index in range(self.start_layer, self.end_layer):
            layer = self.layers[index]
            if index in self.engram_hash_indices:
                assert hashes is not None
                slot = self.engram_hash_indices[index]
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                hidden = layer.engram_layer(hidden, hashes[slot], embedding_rows=None if rows is None else rows[slot])
            hidden, _ = layer(positions, hidden, None)
        return self.norm(self.hc_head(hidden))

    def embed_input_ids(self, input_ids):
        # Async verification can put -1 in discarded speculative query slots.
        return super().embed_input_ids(input_ids.clamp_min(0) if self.uses_dfly else input_ids)


class _FlashModelHooks:
    @classmethod
    def get_kv_cache_groups(cls, vllm_config, layer_configs):
        if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
            from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

            return get_kv_cache_groups(vllm_config, layer_configs)
        parallel = getattr(vllm_config, "parallel_config", None)
        return group_hy4_packed_cache(
            layer_configs,
            interleave=getattr(parallel, "pipeline_parallel_size", 1) > 1,
        )

    @staticmethod
    def get_model_state_cls():
        return FlashModelState


class AscendHYV4FlashForCausalLM(_FlashModelHooks, HYV4FlashForCausalLM):
    model_cls = AscendFlashModel
    supports_pp = False
    filter_unused_checkpoint_weights = False
    hf_to_vllm_mapper = replace(
        HYV4FlashForCausalLM.hf_to_vllm_mapper,
        orig_to_new_stacked={
            name: target
            for name, target in HYV4FlashForCausalLM.hf_to_vllm_mapper.orig_to_new_stacked.items()
            if name not in (".self_attn.q_a_proj.", ".self_attn.kv_a_proj_with_mqa.")
        },
    )

    def __init__(self, *, vllm_config, prefix=""):
        validate_runtime(vllm_config)
        HYV4ForCausalLM.__init__(self, vllm_config=vllm_config, prefix=prefix)
        self.init_weight_loading(vllm_config)

    def init_weight_loading(self, vllm_config):
        super().init_weight_loading(vllm_config)
        shared = get_ascend_config().shared_engram
        if is_local_uva_engram(shared):
            self._attached_engram = attach_flash_tables(self.model, vllm_config.model_config.model, shared)
            self._skipped_engram: set[str] = set()
            self.filter_unused_checkpoint_weights = True

    @property
    def is_unused_checkpoint_weight(self):
        # Even a predicate that always returns False triggers a shard scan.
        return self._skip_attached_engram if self.filter_unused_checkpoint_weights else None

    def _skip_attached_engram(self, name):
        if name not in self._attached_engram:
            return False
        if name in self._skipped_engram:
            raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
        self._skipped_engram.add(name)
        return True

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        prepared_engram=None,
    ):
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids,
            prepared_engram,
        )

    def _target_weights(self, weights):
        # Feed the actual attached parameters through the upstream shard audit
        # once per session, even when vision weights split the text stream.
        if self.filter_unused_checkpoint_weights and not self._seen_weights:
            weights = chain(((name, self.get_parameter(name)) for name in self._attached_engram.values()), weights)
        ignored = extra_target_ignored_prefixes(self.config)
        undeclared: tuple[str, ...] = ()
        if not ignored and not vllm_version_is("0.36.0"):
            # Main declares logit-correction weights for any dfly layer count;
            # keep Ascend's config-driven declaration authoritative.
            undeclared = (f"{DFLY_CHECKPOINT_PREFIX}logit_correction.",)

        def filtered():
            for name, value in weights:
                if name.startswith(undeclared):
                    raise ValueError(f"Undeclared auxiliary Flash weight: {name}")
                if not name.startswith(ignored):
                    yield name, value
                    continue
                if name in self._seen_weights:
                    raise ValueError(f"Duplicate Flash checkpoint weight: {name}")
                self._seen_weights.add(name)

        return super()._target_weights(filtered() if (ignored or undeclared) else weights)

    def load_weights(self, weights):
        return super().load_weights(remap_block_fp8_scale(name, value, self.quant_config) for name, value in weights)

    @contextmanager
    def weight_loading_session(self):
        if self.filter_unused_checkpoint_weights and not self._weight_loading_depth:
            self._skipped_engram.clear()
        with super().weight_loading_session():
            yield
        if not self._weight_loading_depth:
            for module in self.model.modules():
                if isinstance(module, FlashEngram):
                    module.pack_prefill_weights()
                    module.pack_decode_weights()


@MULTIMODAL_REGISTRY.register_processor(
    HYV4VLMultiModalProcessor, info=HYV4FlashVLProcessingInfo, dummy_inputs=HYV4VLDummyInputsBuilder
)
class AscendHYV4FlashVLForConditionalGeneration(_FlashModelHooks, UpstreamFlashVL):
    """Accept the published VL checkpoint architecture for text-only serving."""

    supports_pp = False

    @property
    def filter_unused_checkpoint_weights(self):
        return self.language_model.filter_unused_checkpoint_weights

    @property
    def is_unused_checkpoint_weight(self):
        return self.language_model.is_unused_checkpoint_weight

    hf_to_vllm_mapper = UpstreamFlashVL.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={".compressed_indexer.": ".indexer."}
    )

    def __init__(self, *, vllm_config, prefix=""):
        validate_runtime(vllm_config)
        # The parent skips the vision tower when its modality limits are zero
        # and constructs the language model through the public model registry.
        HYV4VLForConditionalGeneration.__init__(self, vllm_config=vllm_config, prefix=prefix)
        self.token_lookback_depth = self.language_model.token_lookback_depth

    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        lookback_token_ids=None,
        prepared_engram=None,
        **kwargs,
    ):
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds=inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            prepared_engram=prepared_engram,
        )
