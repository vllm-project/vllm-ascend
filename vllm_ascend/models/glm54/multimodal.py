# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping

import torch
from torch import nn
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.glm4_1v import (
    _MAX_FRAMES_PER_VIDEO,
    Glm4vDummyInputsBuilder,
    Glm4vForConditionalGeneration,
)
from vllm.model_executor.models.interfaces import MixtureOfExperts
from vllm.model_executor.models.utils import WeightsMapper, init_vllm_registered_model, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_ascend.models.glm5next.multimodal import (
    Glm5NextMultiModalProcessor,
    Glm5NextProcessingInfo,
    Glm5NextVisionTransformer,
)
from vllm_ascend.models.glm54.model import Glm54ForCausalLM


class Glm54VisionTransformer(Glm5NextVisionTransformer):
    _ROPE_MAX_POSITION = 32768

    def __init__(self, text_config, vision_config, **kwargs):
        super().__init__(
            text_config,
            vision_config,
            apply_swiglu_limit=False,
            attention_bias=getattr(vision_config, "attention_bias", True),
            **kwargs,
        )

    def _rotary_cos_sin(self, max_grid_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = super()._rotary_cos_sin(max_grid_size)
        if cos.shape[0] >= max_grid_size:
            return cos, sin

        # Encoder graph capture can pack the entire budget into one long strip.
        inv_freq = self.rotary_pos_emb._compute_inv_freq(self.rotary_pos_emb.base)
        positions = torch.arange(max_grid_size, device=inv_freq.device, dtype=torch.float)
        phase = torch.outer(positions, inv_freq)
        return phase.cos().to(cos), phase.sin().to(sin)


class Glm54ProcessingInfo(Glm5NextProcessingInfo):
    @staticmethod
    def _pixels_per_token(proc) -> int:
        return proc.temporal_patch_size * (proc.patch_size * proc.merge_size) ** 2

    def _get_image_max_pixels(self) -> int:
        mm_kwargs = self.ctx.get_merged_mm_kwargs({})
        if (override := mm_kwargs.get("max_pixels")) is not None:
            return int(override)
        image_processor = self.get_hf_processor().image_processor
        image_kwargs = mm_kwargs.get("images_kwargs")
        if isinstance(image_kwargs, Mapping) and (max_tokens := image_kwargs.get("max_image_tokens")) is not None:
            return int(max_tokens) * self._pixels_per_token(image_processor)
        return self._processor_pixel_budget(image_processor)[1]

    def _get_video_max_pixels(self) -> int:
        mm_kwargs = self.ctx.get_merged_mm_kwargs({})
        if (override := mm_kwargs.get("max_pixels")) is not None:
            return int(override)
        video_processor = self.get_hf_processor().video_processor
        # Scoped call kwargs do not mutate the cached HF processor's attributes.
        video_kwargs = mm_kwargs.get("videos_kwargs")
        if isinstance(video_kwargs, Mapping) and (max_tokens := video_kwargs.get("max_image_tokens")) is not None:
            return int(max_tokens) * self._pixels_per_token(video_processor)
        return self._processor_pixel_budget(video_processor)[1]

    def _get_max_video_frames(self, max_tokens: int) -> int:
        if max_tokens <= 0:
            return 0
        video_processor = self.get_hf_processor().video_processor
        temporal_factor = video_processor.temporal_patch_size
        expand = video_processor.patch_expand_factor
        factor = video_processor.patch_size * video_processor.merge_size * expand
        max_pixels = self._get_video_max_pixels()
        pixels_per_token = self._pixels_per_token(video_processor)
        max_video_tokens = max(1, max_pixels // pixels_per_token)
        target_tokens = min(max_tokens, max_video_tokens)

        # Step by temporal_factor so smart_resize's rounded temporal count
        # matches _get_vision_info's padded temporal group count, and cap at
        # _MAX_FRAMES_PER_VIDEO to stay aligned with encoder graph sizing.
        max_frames = min(
            _MAX_FRAMES_PER_VIDEO,
            max_pixels // (factor * factor),
            target_tokens * temporal_factor // (expand * expand),
        )
        if max_frames < temporal_factor:
            return 0
        width, height = self.get_image_size_with_most_features()
        best_frames, best_tokens = 0, 0
        for num_frames in range(temporal_factor, max_frames + 1, temporal_factor):
            _, num_tokens = self._get_vision_info(
                image_width=width,
                image_height=height,
                num_frames=num_frames,
                max_image_pixels=max_pixels,
            )
            if best_tokens < num_tokens <= target_tokens:
                best_frames, best_tokens = num_frames, num_tokens
                if best_tokens == target_tokens:
                    break
        return best_frames

    def get_num_frames_with_most_features(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int] | int,
    ) -> int:
        num_videos = mm_counts.get("video", 0) if isinstance(mm_counts, Mapping) else mm_counts
        if num_videos <= 0:
            return 0
        image_tokens = mm_counts.get("image", 0) * self.get_max_image_tokens() if isinstance(mm_counts, Mapping) else 0
        return self._get_max_video_frames((seq_len - image_tokens) // num_videos)


class Glm54DummyInputsBuilder(Glm4vDummyInputsBuilder):
    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        width, height = self.info.get_image_size_with_most_features()
        num_frames = self.info.get_num_frames_with_most_features(seq_len, mm_counts)
        return {
            "image": self._get_dummy_images(
                width=width,
                height=height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": self._get_dummy_videos(
                width=width,
                height=height,
                num_frames=num_frames,
                num_videos=mm_counts.get("video", 0),
                overrides=mm_options.get("video"),
            ),
        }


@MULTIMODAL_REGISTRY.register_processor(
    Glm5NextMultiModalProcessor, info=Glm54ProcessingInfo, dummy_inputs=Glm54DummyInputsBuilder
)
class Glm54ForConditionalGeneration(Glm4vForConditionalGeneration, MixtureOfExperts):
    # Inherit supports_mm_device_do_normalize = True from Glm4vForConditionalGeneration:
    # Glm5NextProcessor emits uint8 patches when do_rescale=False/do_normalize=False,
    # matching build_mm_input_norm(self.model_config) on both image and video paths.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "model.language_model.": "language_model.model.",
            "model.": "language_model.model.",
            "lm_head.": "language_model.lm_head.",
            "loop_region_gate_": "language_model.loop_region_gate_",
        }
    )
    packed_modules_mapping = Glm54ForCausalLM.packed_modules_mapping

    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.model_config = vllm_config.model_config
        self.config = self.model_config.hf_config
        self.multimodal_config = self.model_config.multimodal_config
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self.is_multimodal_pruning_enabled = self.multimodal_config.is_multimodal_pruning_enabled()
        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Glm54VisionTransformer(
                self.config.text_config,
                self.config.vision_config,
                norm_eps=self.config.vision_config.rms_norm_eps,
                # Vision tower weights stay BF16 even in quantized checkpoints.
                quant_config=None,
                prefix=maybe_prefix(prefix, "visual"),
                input_norm=build_mm_input_norm(self.model_config),
            )
        with self._mark_language_model(vllm_config):
            self.language_model = init_vllm_registered_model(
                vllm_config=vllm_config,
                hf_config=self.config.text_config,
                prefix=maybe_prefix(prefix, "language_model"),
                architectures=["GlmLoopForCausalLM"],
            )
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        self.set_moe_parameters()

    def load_weights(self, weights):
        # The standalone rotation tensor belongs to MTP, which loads it separately.
        weights = ((name, tensor) for name, tensor in weights if name != "rot.weight")
        return super().load_weights(weights)

    def set_moe_parameters(self):
        for attribute in (
            "moe_mlp_layers",
            "moe_layers",
            "num_moe_layers",
            "num_expert_groups",
            "num_logical_experts",
            "num_physical_experts",
            "num_local_physical_experts",
            "num_routed_experts",
            "num_shared_experts",
            "num_redundant_experts",
        ):
            setattr(self, attribute, getattr(self.language_model, attribute))

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        self.language_model.update_physical_experts_metadata(
            num_physical_experts,
            num_local_physical_experts,
        )
        self.set_moe_parameters()

    def get_encoder_cudagraph_config(self):
        config = super().get_encoder_cudagraph_config()
        config.buffer_keys = [key for key in config.buffer_keys if key != "pos_embeds"]
        return config
