# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence

import torch
from torch import nn
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_pp_group, get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3LLMForCausalLM,
    Qwen3LLMModel,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
    mrope_positions_factor,
    pos_embed_interpolate_native,
)
from vllm.model_executor.models.qwen3_vl_moe import (
    Qwen3MoeLLMForCausalLM,
    Qwen3MoeLLMModel,
    Qwen3VLMoeForConditionalGeneration,
    Qwen3VLMoeProcessingInfo,
)
from vllm.model_executor.models.utils import PPMissingLayer, StageMissingLayer, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.tokenizers.registry import cached_tokenizer_from_config

from vllm_ascend.models.qwen3 import AscendQwen3DecoderLayer, AscendQwen3MoeDecoderLayer
from vllm_ascend.utils import enable_sp, vllm_version_is


class _AscendQwen3VisionTransformer(Qwen3_VisionTransformer):
    def fast_pos_embed_interpolate(self, grid_thw: Sequence[Sequence[int]]) -> torch.Tensor:
        outputs = []
        for t, h, w in grid_thw:
            outputs.append(
                pos_embed_interpolate_native(
                    self.pos_embed.weight,
                    t,
                    h,
                    w,
                    self.num_grid_per_side,
                    self.spatial_merge_size,
                    self.dtype,
                )
            )
        return torch.cat(outputs, dim=0)


class _AscendQwen3VLDecoderLayer(AscendQwen3DecoderLayer):
    def __init__(self, **kwargs) -> None:
        factor = mrope_positions_factor(get_current_vllm_config())
        super().__init__(**kwargs, mrope_positions_factor=factor)


class _AscendQwen3VLMoeDecoderLayer(AscendQwen3MoeDecoderLayer):
    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            is_fused_checkpoint_transposed=True,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )


class _AscendQwen3LLMModel(Qwen3LLMModel):
    decoder_layer_type = _AscendQwen3VLDecoderLayer


class _AscendQwen3MoeLLMModel(Qwen3MoeLLMModel):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            decoder_layer_type=_AscendQwen3VLMoeDecoderLayer,
        )


class _AscendQwen3LLMForCausalLM(Qwen3LLMForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config

        self.quant_config = quant_config
        self.model = _AscendQwen3LLMModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))

        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix="lm_head",
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)

        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors


class _AscendQwen3MoeLLMForCausalLM(Qwen3MoeLLMForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        nn.Module.__init__(self)
        self.config = vllm_config.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = _AscendQwen3MoeLLMModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if vllm_version_is("0.34.0") or get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=self.quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if self.config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors


class _AscendQwen3VLMixin:
    def _init_ascend_model(
        self,
        vllm_config: VllmConfig,
        prefix: str,
        language_model_type: type[nn.Module],
        language_model_architecture: str,
    ) -> None:
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        multimodal_config = vllm_config.model_config.get_multimodal_config()

        self.config = config
        self.model_config = vllm_config.model_config
        self._tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        self.multimodal_config = multimodal_config
        self.use_data_parallel = multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(multimodal_config)

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = _AscendQwen3VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        self.use_deepstack = hasattr(config.vision_config, "deepstack_visual_indexes") and not isinstance(
            self.visual, StageMissingLayer
        )
        self.deepstack_num_level = len(config.vision_config.deepstack_visual_indexes) if self.use_deepstack else 0
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = self.visual_dim * self.deepstack_num_level

        if self.use_deepstack:
            self.deepstack_input_embeds = [
                torch.zeros(
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    config.text_config.hidden_size,
                )
                for _ in range(self.deepstack_num_level)
            ]
            # Tracks the valid token span currently stored in the buffer.
            # Zero means there is no active deepstack payload to consume.
            self.deepstack_input_embeds_num_tokens = 0

        with self._mark_language_model(vllm_config):
            self.language_model = language_model_type(
                vllm_config=vllm_config.with_hf_config(
                    config.text_config,
                    architectures=[language_model_architecture],
                ),
                prefix=maybe_prefix(prefix, "language_model"),
            )
        if not vllm_version_is("0.34.0"):
            self._init_marker_embed_tokens(vllm_config, prefix)

        if not get_pp_group().is_first_rank and hasattr(config.vision_config, "deepstack_visual_indexes"):
            assert self.language_model.model.start_layer >= len(config.vision_config.deepstack_visual_indexes), (
                "start_layer should be greater than or equal to len(deepstack_visual_indexes)"
            )

        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors

    def _get_deepstack_input_embeds(self, num_tokens: int) -> IntermediateTensors | None:
        embeds = super()._get_deepstack_input_embeds(num_tokens)
        if embeds is None or not enable_sp():
            return embeds
        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        embeds.tensors = {name: tensor.chunk(tp_size)[tp_rank] for name, tensor in embeds.tensors.items()}
        return embeds


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3VLProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen3VLForConditionalGeneration(_AscendQwen3VLMixin, Qwen3VLForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        self._init_ascend_model(vllm_config, prefix, _AscendQwen3LLMForCausalLM, "Qwen3ForCausalLM")


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor,
    info=Qwen3VLMoeProcessingInfo,
    dummy_inputs=Qwen3VLDummyInputsBuilder,
)
class AscendQwen3VLMoeForConditionalGeneration(_AscendQwen3VLMixin, Qwen3VLMoeForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        self._init_ascend_model(vllm_config, prefix, _AscendQwen3MoeLLMForCausalLM, "Qwen3MoeForCausalLM")
        self.packed_modules_mapping = self.packed_modules_mapping | self.language_model.packed_modules_mapping
        self.set_moe_parameters()
