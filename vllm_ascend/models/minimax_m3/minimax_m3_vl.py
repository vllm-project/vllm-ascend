# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2025 The MiniMax AI team.
# Copyright 2023 The vLLM team.
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.

"""MiniMax M3 multimodal wrapper for Ascend.

The ViT implementation is reused from vLLM's common MiniMax M3 vision tower,
while the language model path remains the Ascend-native implementation in
``vllm_ascend.models.minimax_m3``.
"""

from collections.abc import Iterable
from pathlib import Path

import torch
import vllm
from torch import nn
from transformers import PretrainedConfig
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.logger import logger
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.models.interfaces import (
    MixtureOfExperts,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from vllm.model_executor.models.vision import run_dp_sharded_mrope_vision_model
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.utils.import_utils import import_from_path

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.models.common.ops.sequence_parallel import sp_shard
from vllm_ascend.models.minimax_m3.minimax_m3 import MiniMaxM3SparseForCausalLM
from vllm_ascend.utils import is_vl_model


def _load_vllm_minimax_m3_common_module(module_name: str):
    if vllm.__file__ is None:
        raise ImportError("Unable to locate the installed vLLM package.")

    module_path = Path(vllm.__file__).resolve().parent / "models" / "minimax_m3" / "common" / f"{module_name}.py"
    if not module_path.is_file():
        raise ImportError(
            "The vLLM MiniMax M3 common source was not found at "
            f"{module_path}. This vllm-ascend adapter requires a vLLM version "
            "with MiniMax M3 common modules."
        )

    # Import the hardware-neutral common module directly. Importing
    # vllm.models.minimax_m3 first would execute its NVIDIA/AMD platform
    # dispatcher, while Ascend only needs the shared VL helpers here.
    return import_from_path(
        f"vllm_ascend.models._vllm_minimax_m3_common_{module_name}",
        module_path,
    )


_mm_preprocess = _load_vllm_minimax_m3_common_module("mm_preprocess")
MiniMaxM3VLDummyInputsBuilder = _mm_preprocess.MiniMaxM3VLDummyInputsBuilder
MiniMaxM3VLMultiModalProcessor = _mm_preprocess.MiniMaxM3VLMultiModalProcessor
MiniMaxM3VLProcessingInfo = _mm_preprocess.MiniMaxM3VLProcessingInfo


def _install_fused_allreduce_norm_fallback() -> None:
    """Install the Ascend fused all-reduce implementation on vLLM's real
    module instead of shadowing it with a fake one.

    vLLM's real module keeps its optional flashinfer symbols
    (``_AR_RESIDUAL_RMS_NORM``, ``_can_use_flashinfer``,
    ``flashinfer_trtllm_fused_allreduce_norm``) and degrades them to None on
    Ascend through its own try/except, so the kimi_k3 DSpark imports succeed
    against the real module. We only replace the single public entry
    ``fused_allreduce_gemma_rms_norm`` and never mirror vLLM internal names.
    """
    import vllm.model_executor.layers.fused_allreduce_gemma_rms_norm as _real

    def fused_allreduce_gemma_rms_norm(
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm: GemmaRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if get_tensor_model_parallel_world_size() > 1:
            # The config context may be unset (e.g. profiling/dummy runs);
            # fall back to the plain all-reduce path in that case.
            try:
                sp_enabled = get_current_vllm_config().parallel_config.use_sequence_parallel_moe
            except AssertionError:
                sp_enabled = False
            if sp_enabled and not (_EXTRA_CTX.is_draft_model and is_vl_model()):
                padding = (-hidden_states.shape[0]) % get_tensor_model_parallel_world_size()
                if padding:
                    hidden_states = torch.nn.functional.pad(
                        hidden_states, (0, 0) * (hidden_states.ndim - 1) + (0, padding)
                    )
                hidden_states = tensor_model_parallel_reduce_scatter(hidden_states, 0)
                # Residual is already fully reduced and replicated on every
                # rank, so reduce-scattering it would sum the identical
                # copies and inflate it by tp_size. Shard it locally instead;
                # sp_shard applies the same padding, keeping its rows aligned
                # with the reduce-scattered hidden states for the row-wise
                # residual add inside the norm below.
                residual = sp_shard(residual)
            else:
                hidden_states = tensor_model_parallel_all_reduce(hidden_states)
        return norm(hidden_states, residual)

    _real.fused_allreduce_gemma_rms_norm = fused_allreduce_gemma_rms_norm


_install_fused_allreduce_norm_fallback()

MiniMaxVLVisionModel = _load_vllm_minimax_m3_common_module("vision_tower").MiniMaxVLVisionModel


class MiniMaxM3VLModel(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        text_config = vllm_config.model_config.hf_text_config
        vision_config = getattr(config, "vision_config", None)
        if vision_config is None:
            raise ValueError("MiniMax-M3 VL requires config.vision_config.")

        if isinstance(vision_config, dict):
            vision_config = PretrainedConfig.from_dict(vision_config)

        projector_hidden_size = getattr(config, "projector_hidden_size", None)
        self.vision_tower = MiniMaxVLVisionModel(
            config=vision_config,
            text_hidden_size=text_config.hidden_size,
            projector_hidden_size=projector_hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "vision_tower"),
        )
        self.language_model = MiniMaxM3SparseForCausalLM(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )


@MULTIMODAL_REGISTRY.register_processor(
    MiniMaxM3VLMultiModalProcessor,
    info=MiniMaxM3VLProcessingInfo,
    dummy_inputs=MiniMaxM3VLDummyInputsBuilder,
)
class MiniMaxM3SparseForConditionalGeneration(
    nn.Module,
    SupportsMultiModal,
    SupportsLoRA,
    SupportsPP,
    SupportsEagle3,
    MixtureOfExperts,
):
    supports_encoder_tp_data = True

    packed_modules_mapping = {
        **MiniMaxM3SparseForCausalLM.packed_modules_mapping,
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.": "model.language_model.model.",
            "language_model.model.": "model.language_model.model.",
            "language_model.lm_head.": "model.language_model.lm_head.",
            "model.vision_tower.": "model.vision_tower.",
            "vision_tower.": "model.vision_tower.",
            "multi_modal_projector.": ("model.vision_tower.multi_modal_projector."),
            "patch_merge_mlp.": "model.vision_tower.patch_merge_mlp.",
            "lm_head.": "model.language_model.lm_head.",
        },
        orig_to_new_substr={
            ".mlp.fc1.": ".fc1.",
            ".mlp.fc2.": ".fc2.",
        },
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality == "image":
            return "]<]image[>["
        if modality == "video":
            return "]<]video[>["
        raise ValueError(f"Unsupported modality: {modality!r}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model_config = vllm_config.model_config
        self.multimodal_config = vllm_config.model_config.multimodal_config
        self.use_data_parallel = (
            self.multimodal_config is not None and self.multimodal_config.mm_encoder_tp_mode == "data"
        )

        with (
            self._mark_language_model(
                vllm_config,
                targets=MiniMaxM3SparseForCausalLM,
            ),
            self._mark_tower_model(
                vllm_config,
                {"image", "video"},
                targets=MiniMaxVLVisionModel,
            ),
        ):
            self.model = MiniMaxM3VLModel(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "model"),
            )

        self.vision_tower = self.model.vision_tower
        self.language_model = self.model.language_model
        self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
        self._sync_moe_parameters()

    def _sync_moe_parameters(self) -> None:
        language_model = self.language_model
        self.expert_weights = language_model.expert_weights
        self.num_expert_groups = language_model.num_expert_groups
        self.moe_layers = language_model.moe_layers
        self.moe_mlp_layers = language_model.moe_mlp_layers
        self.num_moe_layers = language_model.num_moe_layers
        self.num_logical_experts = language_model.num_logical_experts
        self.num_physical_experts = language_model.num_physical_experts
        self.num_local_physical_experts = language_model.num_local_physical_experts
        self.num_routed_experts = language_model.num_routed_experts
        self.num_shared_experts = language_model.num_shared_experts
        self.num_redundant_experts = language_model.num_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        self.language_model.update_physical_experts_metadata(
            num_physical_experts,
            num_local_physical_experts,
        )
        self._sync_moe_parameters()

    @property
    def lm_head(self) -> nn.Module:
        return self.language_model.lm_head

    def _parse_and_validate_image_input(self, **kwargs: object) -> dict | None:
        pixel_values = kwargs.pop("pixel_values", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)
        image_embeds = kwargs.pop("image_embeds", None)
        if pixel_values is None and image_embeds is None:
            return None
        if pixel_values is not None:
            return {
                "type": "pixel_values",
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
            }
        return {
            "type": "image_embeds",
            "image_embeds": image_embeds,
            "image_grid_thw": image_grid_thw,
        }

    def _parse_and_validate_video_input(self, **kwargs: object) -> dict | None:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        video_embeds = kwargs.pop("video_embeds", None)
        if pixel_values_videos is None and video_embeds is None:
            return None
        if pixel_values_videos is not None:
            return {
                "type": "pixel_values_videos",
                "pixel_values_videos": pixel_values_videos,
                "video_grid_thw": video_grid_thw,
            }
        return {
            "type": "video_embeds",
            "video_embeds": video_embeds,
            "video_grid_thw": video_grid_thw,
        }

    def _process_image_input(self, image_input: dict) -> tuple[torch.Tensor, ...]:
        grid_thw = image_input["image_grid_thw"]
        assert grid_thw is not None and grid_thw.ndim == 2
        grid_thw_list = grid_thw.tolist()

        if image_input["type"] == "image_embeds":
            image_embeds = image_input["image_embeds"].type(self.vision_tower.dtype)
        else:
            pixel_values = image_input["pixel_values"].type(self.vision_tower.dtype)
            if self.use_data_parallel:
                return run_dp_sharded_mrope_vision_model(
                    self.vision_tower,
                    pixel_values,
                    grid_thw_list,
                    rope_type="rope_3d",
                )
            image_embeds = self.vision_tower(
                pixel_values=pixel_values,
                grid_thw=grid_thw_list,
            )

        merge_size = self.vision_tower.spatial_merge_size
        sizes = (grid_thw.prod(-1) // (merge_size * merge_size)).tolist()
        return image_embeds.split(sizes)

    def _process_video_input(self, video_input: dict) -> tuple[torch.Tensor, ...]:
        grid_thw = video_input["video_grid_thw"]
        assert grid_thw is not None and grid_thw.ndim == 2
        grid_thw_list = grid_thw.tolist()

        if video_input["type"] == "video_embeds":
            video_embeds = video_input["video_embeds"].type(self.vision_tower.dtype)
        else:
            pixel_values = video_input["pixel_values_videos"].type(self.vision_tower.dtype)
            if self.use_data_parallel:
                return run_dp_sharded_mrope_vision_model(
                    self.vision_tower,
                    pixel_values,
                    grid_thw_list,
                    rope_type="rope_3d",
                )
            video_embeds = self.vision_tower(
                pixel_values=pixel_values,
                grid_thw=grid_thw_list,
            )

        merge_size = self.vision_tower.spatial_merge_size
        sizes = (grid_thw.prod(-1) // (merge_size * merge_size)).tolist()
        return video_embeds.split(sizes)

    def _parse_and_validate_multimodal_inputs(self, **kwargs: object) -> dict[str, dict]:
        mm_input_by_modality: dict[str, dict] = {}
        for input_key in kwargs:
            if input_key in ("pixel_values", "image_embeds") and "image" not in mm_input_by_modality:
                image_input = self._parse_and_validate_image_input(**kwargs)
                if image_input is not None:
                    mm_input_by_modality["image"] = image_input
            if input_key in ("pixel_values_videos", "video_embeds") and "video" not in mm_input_by_modality:
                video_input = self._parse_and_validate_video_input(**kwargs)
                if video_input is not None:
                    mm_input_by_modality["video"] = video_input
        return mm_input_by_modality

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        mm_input_by_modality = self._parse_and_validate_multimodal_inputs(**kwargs)
        if not mm_input_by_modality:
            return []

        multimodal_embeddings: list[torch.Tensor] = []
        for modality, multimodal_input in mm_input_by_modality.items():
            if modality == "image":
                multimodal_embeddings.extend(self._process_image_input(multimodal_input))
            elif modality == "video":
                multimodal_embeddings.extend(self._process_video_input(multimodal_input))
        return tuple(multimodal_embeddings)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return SupportsMultiModal.embed_input_ids(
            self,
            input_ids,
            multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits_local(hidden_states)

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.language_model.set_aux_hidden_state_layers(layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.language_model.get_eagle3_default_aux_hidden_state_layers()

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        raw_tensors = 0
        prefix_counts: dict[str, int] = {}

        def counted_weights() -> Iterable[tuple[str, torch.Tensor]]:
            nonlocal raw_tensors
            for name, weight in weights:
                raw_tensors += 1
                if name.startswith("language_model."):
                    bucket = "language_model"
                elif name.startswith("vision_tower."):
                    bucket = "vision_tower"
                elif name.startswith("multi_modal_projector."):
                    bucket = "multi_modal_projector"
                elif name.startswith("patch_merge_mlp."):
                    bucket = "patch_merge_mlp"
                else:
                    bucket = name.split(".", 1)[0]
                prefix_counts[bucket] = prefix_counts.get(bucket, 0) + 1
                yield name, weight

        logger.warning("MiniMax M3 VL load_weights entered")
        loaded_params = loader.load_weights(counted_weights(), mapper=self.hf_to_vllm_mapper)
        logger.warning(
            "MiniMax M3 VL load_weights saw %d checkpoint tensors by prefix %s; returned %d loaded parameter names",
            raw_tensors,
            prefix_counts,
            len(loaded_params),
        )
        return loaded_params
