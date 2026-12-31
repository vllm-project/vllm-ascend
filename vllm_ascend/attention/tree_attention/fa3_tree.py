# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DFlash2 uses stock FA3 with draft tiling bounds. Target verification adds a tree mask."""

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.kv_cache_interface import AttentionSpec

from vllm_ascend.attention.flash_attention_v3 import (
    AscendFlashAttentionBackend,
    AscendFlashAttentionImpl,
    AscendFlashAttentionMetadata,
    AscendFlashAttentionMetadataBuilder,
)
from vllm_ascend.attention.tree_attention.common_tree import max_decode_width
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata


def build_tree_visibility_mask(common: AscendCommonAttentionMetadata) -> torch.Tensor:
    """Expand the active parent rows into FA3's blocked mask, leaving padding blocked."""
    parents = common.spec_tree_parents
    assert parents is not None
    num_reqs, slots = parents.shape
    width = int(common.seq_lens_cpu_upper_bound[:num_reqs].max())
    mask = torch.ones((common.num_input_tokens, width), dtype=torch.int8, device=parents.device)
    keys = torch.arange(width, device=parents.device)
    offsets = common.query_start_loc_cpu.tolist()
    for req in range(num_reqs):
        start, end = offsets[req : req + 2]
        size = end - start
        past = common.seq_lens[req] - size
        nodes = torch.arange(size, device=parents.device)
        # Non-draft rows have chain parents. Long prefills extend beyond the table.
        if size > slots or size == 1:
            mask[start:end] = keys > past + nodes[:, None]
            continue

        # Double the ancestor distance each round. The root is its own ancestor.
        jump = parents[req, :size].long().clamp_min(0)
        visible = nodes[:, None] == nodes
        for _ in range((size - 1).bit_length()):
            visible = visible | visible.index_select(0, jump)
            jump = jump.index_select(0, jump)
        rows = mask[start:end]
        rows.copy_(keys >= past)
        rows.scatter_(1, (past + nodes).expand(size, -1), (~visible).to(torch.int8))
    return mask


def _require_tree_custom_mask() -> None:
    """Keep target verification fail-fast without requiring masks for drafts."""
    mask_error = "MegaTree requires a callable flash_attn_npu_3.custom_mask.fa3_custom_mask"
    try:
        from flash_attn_npu_3.custom_mask import fa3_custom_mask
    except ImportError as exc:
        raise ValueError(mask_error) from exc
    if not callable(fa3_custom_mask):
        raise ValueError(mask_error)


class AscendTreeDraftFA3AttentionBackend(AscendFlashAttentionBackend):
    """Persist the draft's stock FA3 role beyond the temporary loader scope."""

    @staticmethod
    def get_impl_cls() -> type[AscendFlashAttentionImpl]:
        return AscendFlashAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[AscendFlashAttentionMetadataBuilder]:
        return AscendTreeDraftFA3AttentionMetadataBuilder


class AscendTreeVerifyFA3AttentionBackend(AscendFlashAttentionBackend):
    """Persist the target's masked verification role, including delayed builders."""

    @staticmethod
    def get_impl_cls() -> type[AscendFlashAttentionImpl]:
        _require_tree_custom_mask()
        return AscendTreeVerifyFA3AttentionImpl

    @staticmethod
    def get_builder_cls() -> type[AscendFlashAttentionMetadataBuilder]:
        _require_tree_custom_mask()
        return AscendTreeVerifyFA3AttentionMetadataBuilder


class AscendTreeDraftFA3AttentionMetadataBuilder(AscendFlashAttentionMetadataBuilder):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        speculative = vllm_config.speculative_config
        self.use_graph_buffers = (
            speculative is not None
            and vllm_config.compilation_config.cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and not speculative.enforce_eager
        )

    def _get_tiling_params(self, common: AscendCommonAttentionMetadata, num_input_tokens: int) -> tuple[int, bool, int]:
        # Token padding can exceed the last real offset, followed by empty requests.
        offsets = common.query_start_loc_cpu[: common.num_reqs + 1]
        extent = min(common.num_actual_tokens, int(offsets[-1]))
        active_reqs = max(1, int(torch.searchsorted(offsets, extent)))
        # Draft buckets can fall outside target capture_sizes and have their own query width.
        return active_reqs, self.use_graph_buffers, common.max_query_len


class AscendTreeVerifyFA3AttentionMetadataBuilder(AscendFlashAttentionMetadataBuilder):
    """Build a final blocked mask only for target batches that verify a tree."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Target FA3 verifies the root and the full tree, not just the draft query.
        self.capture_query_len = max_decode_width(vllm_config)
        rows = min(self.max_num_reqs * self.capture_query_len, vllm_config.scheduler_config.max_num_batched_tokens)
        self._mask_shape = (rows, vllm_config.model_config.max_model_len)
        self._verify_mask: torch.Tensor | None = None

    def build_for_cudagraph_capture(self, common_attn_metadata):
        # Dummy batches carry no drafts. Capture the masked FA3 call with a
        # fixed address and KV stride shared by all verification buckets.
        if common_attn_metadata.max_query_len == self.capture_query_len:
            if self._verify_mask is None:
                self._verify_mask = torch.ones(self._mask_shape, dtype=torch.int8, device=self.device)
            metadata = super().build_for_cudagraph_capture(common_attn_metadata.replace(causal=False))
            metadata.fa3_tree_mask = self._verify_mask[: metadata.num_input_tokens]
            return metadata
        return super().build_for_cudagraph_capture(common_attn_metadata)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        if common_attn_metadata.spec_tree_parents is None:
            return super().build(common_prefix_len, common_attn_metadata, fast_build)
        mask = build_tree_visibility_mask(common_attn_metadata)
        metadata = super().build(common_prefix_len, common_attn_metadata.replace(causal=False), fast_build)
        # Mixed eager prefills may exceed the decode capacity. Keep their
        # temporary mask separate from the storage retained by the graph.
        if self._verify_mask is not None and mask.size(0) <= self._mask_shape[0]:
            self._verify_mask[: mask.size(0), : mask.size(1)].copy_(mask)
            mask = self._verify_mask
        metadata.fa3_tree_mask = mask[: metadata.num_input_tokens]
        return metadata


class AscendTreeVerifyFA3AttentionImpl(AscendFlashAttentionImpl):
    """The stock FA3 impl; verification wraps the call in the tree mask.

    Masked steps carry ``fa3_tree_mask`` on the metadata with causality
    cleared, so the stock call already passes ``causal=False`` and no
    window; this override only enters the ``fa3_custom_mask`` context
    around it. Everything else (KV write, HND view, tiling) is the
    parent's.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.info_once("Using Ascend FA3 with the tree custom mask for the MegaTree target.", scope="process")

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        attn_metadata: AscendFlashAttentionMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tree_mask = getattr(attn_metadata, "fa3_tree_mask", None) if attn_metadata is not None else None
        if tree_mask is None:
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
        # Loaded lazily: only workers that selected this backend import it.
        from flash_attn_npu_3.custom_mask import fa3_custom_mask

        with fa3_custom_mask(tree_mask):
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
