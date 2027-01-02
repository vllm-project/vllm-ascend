# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Ascend multimodal wrapper for DeepSeek V4.1."""

from collections.abc import Iterable, Iterator
from itertools import accumulate, pairwise

import torch
from torch import nn
from vllm.distributed import get_pcp_group
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.utils import is_pp_missing_parameter, maybe_prefix
from vllm.model_executor.models.vision import get_load_balance_assignment

# Upstream #56741 normalized the V4.1 model package name from deepseek_v4_1
# to deepseek_v41.
from vllm.models.deepseek_v41.common.mm_preprocess import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_PLACEHOLDER,
    IMAGE_START,
    DeepseekV4VLDummyInputsBuilder,
    DeepseekV4VLMultiModalProcessor,
    DeepseekV4VLProcessingInfo,
)
from vllm.models.deepseek_v41.common.vl_cudagraph import DeepseekV4VLEncoderCudaGraphMixin
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.v1.worker.encoder_cudagraph_defs import EncoderCudaGraphConfig

from vllm_ascend.ascend_config import get_ascend_config

from .engram.shared_pool import rollback_shared_engram
from .engram_lifecycle import close_engram_on_init_failure
from .model import AscendDeepseekV41LLMForCausalLM
from .vision import DeepseekV41Aligner, DeepseekV41ViT


def _vision_parameter_name(name: str) -> str | None:
    """Map a checkpoint vision tensor to the wrapper parameter namespace."""
    if name.startswith("model."):
        name = name.removeprefix("model.")
    if name.startswith(("vision.", "aligner.", "image_")):
        return name
    return None


@MULTIMODAL_REGISTRY.register_processor(
    DeepseekV4VLMultiModalProcessor,
    info=DeepseekV4VLProcessingInfo,
    dummy_inputs=DeepseekV4VLDummyInputsBuilder,
)
class AscendDeepseekV41ForCausalLM(
    nn.Module,
    DeepseekV4VLEncoderCudaGraphMixin,
    SupportsEncoderCudaGraph,
    SupportsMultiModal,
    SupportsPP,
    SupportsLoRA,
    SupportsEagle3,
):
    """V4.1 image-span semantics with the shared Ascend vision tower."""

    # Engram history and vision MoE routing also consume the original token IDs.
    requires_raw_input_tokens = True
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    language_model_cls = AscendDeepseekV41LLMForCausalLM

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        # With the Ascend attention custom op enabled, forward_oot uses FIA
        # even when the upstream backend marker is TORCH_SDPA. The upstream
        # CUDA backend check would reject this FIA path.
        return EncoderCudaGraphConfig(
            modalities=["image"],
            buffer_keys=["patches", "vit_cos", "vit_sin", "cu_seqlens", "max_seqlen", "merge_idx", "merge_mask"],
            out_hidden_size=self.config.hidden_size,
        )

    @property
    def filter_unused_checkpoint_weights(self) -> bool:
        return self.language_model.filter_unused_checkpoint_weights

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return self.language_model.is_unused_checkpoint_weight(name)

    def close_shared_engram(self) -> None:
        self.language_model.close_shared_engram()

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        del i
        if modality == "image":
            return IMAGE_PLACEHOLDER
        return None

    @close_engram_on_init_failure(
        ("language_model", "model", "_engram_remote_reader"), ("language_model", "model", "engram_offload_pool")
    )
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config = model_config.hf_config
        if getattr(config, "vision_n_layers", 0) > 0:
            config.is_mm_prefix_lm = True
            config.mm_prefix_clamp_sliding_window = True
        self.config = config
        self.multimodal_config = model_config.multimodal_config

        parallel_config = vllm_config.parallel_config
        self.use_pcp_vision = (
            parallel_config.prefill_context_parallel_size > 1
            and parallel_config.tensor_parallel_size == 1
            and vllm_config.ec_transfer_config is None
            and get_ascend_config().enable_pcp_image_parallel
        )

        image_enabled = config.vision_n_layers > 0 and self.multimodal_config.get_limit_per_prompt("image") > 0
        with self._mark_tower_model(vllm_config, {"image"}):
            self.vision: DeepseekV41ViT | None = None
            self.aligner: DeepseekV41Aligner | None = None
            self.image_start: nn.Parameter | None = None
            self.image_end: nn.Parameter | None = None
            self.image_newline: nn.Parameter | None = None
            if image_enabled:
                self.vision = DeepseekV41ViT(config)
                self.aligner = DeepseekV41Aligner(config)
                for name in ("image_start", "image_end", "image_newline"):
                    setattr(
                        self,
                        name,
                        nn.Parameter(torch.empty(config.hidden_size, dtype=torch.float32)),
                    )
                self.vision.to(dtype=model_config.dtype)
                self.aligner.to(dtype=model_config.dtype)

        try:
            with self._mark_language_model(vllm_config):
                self.language_model = self.language_model_cls(
                    vllm_config=vllm_config,
                    prefix=maybe_prefix(prefix, "language_model"),
                )
            self.requires_uncompiled_fallback = self.language_model.requires_uncompiled_fallback
            self.make_empty_intermediate_tensors = self.language_model.make_empty_intermediate_tensors
            self.moe_comm_methods = self.language_model.moe_comm_methods

        except BaseException:
            language_model = getattr(self, "language_model", None)
            if language_model is not None:
                for module in reversed(list(language_model.modules())):
                    if getattr(module, "_shared_pool_client", None) is not None:
                        rollback_shared_engram(module.close_host_offload)
            raise

    def _parse_and_validate_image_input(self, **kwargs: object) -> dict | None:
        patches = kwargs.pop("patches", None)
        if patches is None:
            return None
        vit_grid = kwargs.pop("vit_grid", None)
        llm_grid = kwargs.pop("llm_grid", None)
        types = kwargs.pop("types", None)
        return {
            "patches": patches,
            "vit_grid": vit_grid,
            "llm_grid": llm_grid,
            "types": types,
        }

    def _encode_image(
        self,
        patches: torch.Tensor,
        n_vit_h: int,
        n_vit_w: int,
    ) -> torch.Tensor:
        assert self.vision is not None and self.aligner is not None, "Image encoding requires an enabled vision tower"
        return self.aligner(
            self.vision(patches, n_vit_h, n_vit_w),
            n_vit_h,
            n_vit_w,
        )

    def _encode_sharded_images(
        self,
        patches: torch.Tensor,
        grids: list[list[int]],
        group: GroupCoordinator,
    ) -> list[torch.Tensor]:
        """Use upstream image assignment and pack only the images owned by this rank."""
        assert self.aligner is not None
        sizes = [h * w for h, w in grids]
        order, counts, _ = get_load_balance_assignment(sizes, group.world_size)
        offsets = list(accumulate(counts, initial=0))
        shards = [order[start:end] for start, end in pairwise(offsets)]
        r = self.aligner.downsample_ratio
        rows = [-(-h // r) * -(-w // r) for h, w in grids]
        rank_rows = [sum(rows[i] for i in shard) for shard in shards]
        max_rows = max(rank_rows)

        rank = group.rank_in_group
        indices = shards[rank]
        parts = patches.split(sizes)
        if not indices:
            local = self.aligner.w2.weight.new_zeros((max_rows, self.config.hidden_size))
        else:
            if len(indices) == 1:
                i = indices[0]
                local = self._encode_image(parts[i].to(self.aligner.w1.weight.dtype), *grids[i])
            else:
                local = self.encoder_eager_forward(
                    {"patches": torch.cat([parts[i] for i in indices]), "vit_grid": [grids[i] for i in indices]}
                )
            assert local.shape == (rank_rows[rank], self.config.hidden_size)
            if rank_rows[rank] < max_rows:
                local = torch.nn.functional.pad(local, (0, 0, 0, max_rows - rank_rows[rank]))

        # All ranks, including idle ones, gather equally padded blocks in group order.
        gathered = group.all_gather(local.contiguous(), dim=0)
        by_image: dict[int, torch.Tensor] = {}
        for g, shard in enumerate(shards):
            offset = g * max_rows
            for i in shard:
                by_image[i] = gathered[offset : offset + rows[i]]
                offset += rows[i]
        return [by_image[i] for i in range(len(grids))]

    def _build_image_span(
        self,
        image_embeds: torch.Tensor,
        types: torch.Tensor,
    ) -> torch.Tensor:
        assert self.image_start is not None and self.image_end is not None and self.image_newline is not None
        types = types.to(image_embeds.device)
        span = image_embeds.new_empty(types.numel(), image_embeds.shape[-1])
        dtype = image_embeds.dtype
        span[types == IMAGE_START] = self.image_start.to(dtype)
        span[types == IMAGE_END] = self.image_end.to(dtype)
        span[types == IMAGE_NEW_LINE] = self.image_newline.to(dtype)
        span[types == IMAGE] = image_embeds
        return span

    def _process_image_input(
        self,
        patches: torch.Tensor,
        vit_grid: torch.Tensor,
        llm_grid: torch.Tensor,
        types: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        assert self.aligner is not None, "Image processing requires an enabled vision tower"
        grids = vit_grid.tolist()
        llm_grids = llm_grid.tolist()
        # Validate pairing before running the tower (including empty input).
        image_grids = list(zip(grids, llm_grids, strict=True))
        if not image_grids:
            return ()

        image_rows: Iterable[torch.Tensor]
        if len(grids) == 1:
            h, w = grids[0]
            image_rows = (self._encode_image(patches.to(self.aligner.w1.weight.dtype), h, w),)
        elif self.use_pcp_vision:
            image_rows = self._encode_sharded_images(patches, grids, get_pcp_group())
        else:
            # Upstream encode_images() gates packing on FLASH_ATTN, but Ascend
            # can report TORCH_SDPA while its custom FIA op supports cu_seqlens.
            # Reuse the graph mixin's eager packed forward for the whole batch.
            r = self.aligner.downsample_ratio
            row_sizes = [-(-h // r) * -(-w // r) for h, w in grids]
            image_rows = self.encoder_eager_forward({"patches": patches, "vit_grid": grids}).split(row_sizes)

        embeds: list[torch.Tensor] = []
        span_offset = 0
        for image_embeds, (_, (llm_h, llm_w)) in zip(image_rows, image_grids, strict=True):
            span_len = llm_h * (llm_w + 1) + 2
            # Each cache item owns its storage, independently of the packed batch.
            embeds.append(self._build_image_span(image_embeds, types[span_offset : span_offset + span_len]))
            span_offset += span_len
        return tuple(embeds)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        if image_input is None or self.vision is None:
            return []
        return self._process_image_input(
            image_input["patches"],
            image_input["vit_grid"],
            image_input["llm_grid"],
            image_input["types"],
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm.model_executor.models.utils import (
            _merge_multimodal_embeddings,
        )

        embedding_ids = input_ids
        inputs_embeds = self.language_model.embed_input_ids(embedding_ids)
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def set_embedding_num_tokens_padded(self, num_tokens_padded: int) -> None:
        # MRV2 model state sees this multimodal wrapper. Forward its batch
        # length to the vocabulary embedding that performs PCP token exchange.
        self.language_model.model.embed_tokens.set_embedding_num_tokens_padded(num_tokens_padded)

    def prepare_engram_graph_inputs(self, padded_tokens=None):
        return self.language_model.prepare_engram_graph_inputs(padded_tokens)

    def get_model_state_cls(self):
        # The registry selects this wrapper even for text-only serving.
        # MRV2 needs the language model's lookback history and graph events.
        return self.language_model.get_model_state_cls()

    def prime_engram_v2_graph_inputs(self, padded_tokens):
        return self.language_model.prime_engram_v2_graph_inputs(padded_tokens)

    def retire_engram_lookups(self, *, reset_events=False):
        self.language_model.retire_engram_lookups(reset_events=reset_events)

    def prepare_engram_inputs(
        self,
        input_ids,
        positions,
        padded_tokens=None,
        lookback_token_ids=None,
        query_start_loc=None,
        slot_mapping=None,
        block_table=None,
        *,
        token_indices=None,
        force_dummy=False,
        cg_mode=None,
    ):
        return self.language_model.prepare_engram_inputs(
            input_ids,
            positions,
            padded_tokens,
            lookback_token_ids,
            query_start_loc,
            slot_mapping,
            block_table,
            token_indices=token_indices,
            force_dummy=force_dummy,
            cg_mode=cg_mode,
        )

    @property
    def decoder_replay_layers(self):
        return self.language_model.decoder_replay_layers

    @property
    def token_lookback_depth(self) -> int:
        """What the runner sizes the prompt lookback buffer from."""
        return self.language_model.token_lookback_depth

    @property
    def supports_engram_graph_producer(self) -> bool:
        return self.language_model.supports_engram_graph_producer

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return self.language_model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.compute_logits(hidden_states)

    def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
        return self.language_model.get_expert_mapping()

    def get_mtp_target_hidden_states(self) -> torch.Tensor | None:
        return self.language_model.get_mtp_target_hidden_states()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.language_model.set_aux_hidden_state_layers(layers)

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        params = dict(self.named_parameters())
        loaded_vision: set[str] = set()

        def language_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, loaded_weight in weights:
                vision_name = _vision_parameter_name(name)
                if vision_name is None:
                    yield name, loaded_weight
                    continue
                # Skip disabled vision components and towers owned by another
                # PP stage, but keep loading strict for local enabled modules.
                if vision_name not in params and (self.vision is None or is_pp_missing_parameter(vision_name, self)):
                    continue
                param = params[vision_name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
                loaded_vision.add(vision_name)

        loaded_language = self.language_model.load_weights(language_weights())
        return loaded_vision | {f"language_model.{name}" for name in loaded_language}

    @property
    def engram_cache_layer_name(self) -> str | None:
        return self.language_model.engram_cache_layer_name
