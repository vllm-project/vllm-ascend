# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Minimal eager HY4 Flash text execution with upstream model/loading logic."""

from contextlib import contextmanager

import torch
from torch import nn
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.utils import WeightsMapper
from vllm.models.hy_v4.common.mm_preprocess import HYV4VLDummyInputsBuilder, HYV4VLMultiModalProcessor
from vllm.models.hy_v4.common.vl_model import HYV4VLForConditionalGeneration
from vllm.models.hy_v4.nvidia.hc import HYV4HCLayer
from vllm.models.hy_v4.nvidia.model import HYV4DecoderLayer, HYV4ForCausalLM
from vllm.models.hy_v4.weight_utils import remap_block_fp8_scale
from vllm.models.hy_v4_flash.amd.moe import HYV4FlashFeedForward, HYV4FlashMoE
from vllm.models.hy_v4_flash.common.engram import loads_dummy_weights
from vllm.models.hy_v4_flash.common.vl_model import HYV4FlashVLForConditionalGeneration as UpstreamFlashVL
from vllm.models.hy_v4_flash.common.vl_model import HYV4FlashVLProcessingInfo
from vllm.models.hy_v4_flash.nvidia.model import HYV4FlashForCausalLM, HYV4FlashModel
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.quantization.methods.w4a4.w4a4_mxfp4 import AscendW4A4MXFP4DynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDynamicFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.fp8_block import AscendFp8BlockFusedMoEMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicFusedMoEMethod

from .attention import AscendHYV4FlashAttention
from .engram import FlashEngram, FlashModelState, FlashNgramHashState


def validate_runtime(config):
    model = config.model_config
    parallel = config.parallel_config
    if not model.enforce_eager:
        raise ValueError("The minimal HY4 Flash implementation requires --enforce-eager")
    if config.kv_transfer_config is not None:
        raise ValueError("This HY4 Flash implementation supports colocated serving only")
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
    if config.cache_config.cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("HY4 Flash minimal serving uses BF16 KV cache")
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
                layer.engram_layer.metadata_layer_name = layer.self_attn.mla_attn.layer_name
        self.token_lookback_depth = self.config.engram_max_ngram_size - 1 if self.local_engram_layer_ids else 0

    def embed_input_ids(self, input_ids):
        # Async verification can put -1 in discarded speculative query slots.
        return super().embed_input_ids(input_ids.clamp_min(0) if self.uses_dfly else input_ids)


class AscendHYV4FlashForCausalLM(HYV4FlashForCausalLM):
    model_cls = AscendFlashModel
    supports_pp = False

    def __init__(self, *, vllm_config, prefix=""):
        validate_runtime(vllm_config)
        HYV4ForCausalLM.__init__(self, vllm_config=vllm_config, prefix=prefix)
        self.init_weight_loading(vllm_config)

    @staticmethod
    def get_model_state_cls():
        return FlashModelState

    def load_weights(self, weights):
        return super().load_weights(remap_block_fp8_scale(name, value, self.quant_config) for name, value in weights)

    @contextmanager
    def weight_loading_session(self):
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
class AscendHYV4FlashVLForConditionalGeneration(UpstreamFlashVL):
    """Accept the published VL checkpoint architecture for text-only serving."""

    supports_pp = False
    hf_to_vllm_mapper = UpstreamFlashVL.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={".compressed_indexer.": ".indexer."}
    )

    def __init__(self, *, vllm_config, prefix=""):
        validate_runtime(vllm_config)
        # The parent skips the vision tower when its modality limits are zero
        # and constructs the language model through the public model registry.
        HYV4VLForConditionalGeneration.__init__(self, vllm_config=vllm_config, prefix=prefix)
        self.token_lookback_depth = self.language_model.token_lookback_depth

    @staticmethod
    def get_model_state_cls():
        return FlashModelState
