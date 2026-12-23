# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""DFlash2 draft FA3 on Ascend, as a subclass of the stock FA3 backend.

The draft keeps the merged ``flash_attention_v3`` backend for the paged
layout, the cache write and the FA3 call, and adds only the machinery a
speculative drafter needs: graph-keyed tiling buffers that
``update_draft_decode_metadata`` recomputes in place per draft-graph replay,
so the speculator can skip its eager draft metadata rebuild in FULL graph
mode. The parent module imports the ``flash_attn_npu_3`` extension at module
level, and this module chain loads only in workers that select this backend.
The verify side also runs FA3 here: the target's self-attention selects
this backend too and masks tree verification with ``fa3_custom_mask``
instead of the V1 attention path.
"""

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
    _get_window_size,
)
from vllm_ascend.attention.tree_attention.common_tree import TreeShape, align_up
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.ops.triton.spec_decode.tree.input_prep import fill_tree_attention_mask_triton


def _is_draft_loader() -> bool:
    """The loader tag distinguishes draft attention from target verification."""
    from vllm.compilation import backends

    return backends.model_tag == "dflash_head"


class AscendTreeDraftFA3AttentionBackend(AscendFlashAttentionBackend):
    """The stock FA3 backend serving the DFlash2 draft and the tree target.

    The platform seam resolves this one class for both models; the loader
    tag picks the pair: the draft keeps its graph-buffer tiling builder,
    the target gets the verify pair that attaches the FA3 custom mask.
    """

    @staticmethod
    def get_impl_cls() -> type[AscendFlashAttentionImpl]:
        return AscendTreeDraftFA3AttentionImpl if _is_draft_loader() else AscendTreeVerifyFA3AttentionImpl

    @staticmethod
    def get_builder_cls() -> type[AscendFlashAttentionMetadataBuilder]:
        return (
            AscendTreeDraftFA3AttentionMetadataBuilder
            if _is_draft_loader()
            else AscendTreeVerifyFA3AttentionMetadataBuilder
        )


class AscendTreeDraftFA3AttentionMetadata(AscendFlashAttentionMetadata):
    """The stock FA3 metadata; the draft adds no fields."""


class AscendTreeDraftFA3AttentionMetadataBuilder(AscendFlashAttentionMetadataBuilder):
    # This builder refreshes the draft graph's device inputs (the FA3 tiling)
    # in place per replay via update_draft_decode_metadata, so the core
    # speculator can skip its eager draft metadata rebuild in FULL graph mode.
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        speculative = vllm_config.speculative_config
        self.is_speculative = speculative is not None
        self.use_graph_buffers = (
            self.is_speculative
            and vllm_config.compilation_config.cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and not speculative.enforce_eager
        )
        # graph_key -> the metadata object built for that context. The
        # per-replay in-place update recomputes each key's tiling from these
        # objects' tensor views (which alias the runner's stable buffers).
        self._graph_metadata: dict[tuple, AscendTreeDraftFA3AttentionMetadata] = {}

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendTreeDraftFA3AttentionMetadata:
        common = common_attn_metadata
        num_reqs = common.num_reqs
        # The runner can append zero-length or dummy requests for graph padding.
        # Its CPU offsets identify the active prefix without a device sync.
        # Keep one empty request for dummy forwards: the operator requires B > 0.
        offsets_cpu = common.query_start_loc_cpu[: num_reqs + 1]
        # Draft token counts can include padding; offsets can include
        # dummy requests. Limit the active prefix by both host-side counts.
        query_extent = min(common.num_actual_tokens, int(offsets_cpu[-1]))
        active_reqs = max(1, int(torch.searchsorted(offsets_cpu, query_extent)))
        # The runner owns graph-stable buffers. Device tiling limits reads to
        # active_reqs, so padding rows need neither copying nor sanitizing.
        query_start_loc = common.query_start_loc[: active_reqs + 1]
        seq_lens = common.seq_lens[:active_reqs]
        block_tables = common.block_table_tensor[:active_reqs]
        num_input_tokens = common.num_input_tokens or common.num_actual_tokens
        # Draft query lengths can produce buckets outside capture_sizes, so
        # graph storage follows use_graph_buffers alone (this builder exists
        # only under speculative decoding) and the tiling sizes to the
        # batch's own query bound.
        is_graph_capture_size = self.use_graph_buffers
        max_query_len = common.max_query_len
        if is_graph_capture_size:
            # Distinct input buffers (including draft steps) and token buckets
            # must retain independent tiling storage even for identical specs.
            source_key = (query_start_loc.data_ptr(), seq_lens.data_ptr(), block_tables.data_ptr())
            graph_key = (source_key, num_input_tokens, max_query_len, common.causal)
            # Select the inner spec -> tensor dictionary. The assignment below
            # to scheduler_metadata[spec] also updates scheduler_buffers[graph_key].
            scheduler_metadata = self.scheduler_buffers.setdefault(graph_key, {})
        else:
            scheduler_metadata = {}
        for spec in self.scheduler_specs:
            # Inactive slots must not participate in FlashDecode's min-Q/task
            # count, even when runner buffers include padding.
            tiling = self._compute_tiling(
                spec, active_reqs, query_start_loc, seq_lens, block_tables, max_query_len, common.causal
            )
            if spec in scheduler_metadata:
                buffer = scheduler_metadata[spec]
                if tiling.numel() * tiling.element_size() > buffer.untyped_storage().nbytes():
                    raise RuntimeError("FA3 scheduler metadata exceeds its graph-stable buffer capacity")
                buffer.resize_(tiling.shape).copy_(tiling)
            elif is_graph_capture_size:
                # Scheduler metadata may append per-request tail entries.
                # Reserve that tail once so changing active batch size keeps
                # the address.
                reserve = self.max_num_reqs * common.seq_lens.element_size()
                buffer = tiling.new_empty(tiling.numel() + reserve)
                scheduler_metadata[spec] = buffer[: tiling.numel()].copy_(tiling)
            else:
                scheduler_metadata[spec] = tiling
        metadata = AscendTreeDraftFA3AttentionMetadata(
            num_actual_tokens=common.num_actual_tokens,
            num_input_tokens=num_input_tokens,
            # MegaTree uses the dense, non-PCP draft cache path.
            num_decode_tokens=0,
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            block_tables=block_tables,
            slot_mapping=common.slot_mapping[: common.num_actual_tokens],
            max_query_len=max_query_len,
            causal=common.causal,
            scheduler_metadata=scheduler_metadata,
        )
        if is_graph_capture_size:
            self._graph_metadata[graph_key] = metadata
        return metadata

    def _compute_tiling(
        self,
        spec: tuple,
        batch_size: int,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor,
        max_query_len: int,
        causal: bool,
    ) -> torch.Tensor:
        """AICPU tiling for one layer spec; consumes device lengths async."""
        # Load the optional extension only in workers selecting this backend.
        from flash_attn_npu_3 import get_scheduler_metadata

        num_heads, num_kv_heads, head_size, dtype, scale, softcap, sliding_window = spec
        return get_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=max_query_len,
            max_seqlen_k=block_tables.shape[1] * self.block_size,
            num_heads_q=num_heads,
            num_heads_kv=num_kv_heads,
            headdim=head_size,
            cache_seqlens=seq_lens,
            qkv_dtype=dtype,
            cu_seqlens_q=query_start_loc,
            page_size=self.block_size,
            causal=causal,
            window_size=_get_window_size(sliding_window, causal),
            has_softcap=softcap != 0.0,
            num_splits=0,
        )

    def update_draft_decode_metadata(self) -> None:
        """Refresh the draft graph's device inputs in place (per replay).

        The fork's speculator rebuilds draft attention metadata eagerly every
        step unless every draft group supports this in-place update. The
        runner owns seq_lens/query_start_loc/block_tables and refreshes them
        in place, and the captured graph reads those storages directly, so the
        only input needing an explicit refresh is the FA3 tiling: recompute it
        on the AICPU from the current length buffers and copy it into the
        retained graph-keyed buffers (whose addresses the graph recorded).
        """
        for graph_key, m in self._graph_metadata.items():
            scheduler_metadata = self.scheduler_buffers.get(graph_key)
            if not scheduler_metadata:
                continue
            for spec, buffer in scheduler_metadata.items():
                tiling = self._compute_tiling(
                    spec,
                    m.seq_lens.shape[0],
                    m.query_start_loc,
                    m.seq_lens,
                    m.block_tables,
                    m.max_query_len,
                    m.causal,
                )
                if tiling.numel() * tiling.element_size() > buffer.untyped_storage().nbytes():
                    raise RuntimeError("FA3 scheduler metadata exceeds its graph-stable buffer capacity")
                buffer.resize_(tiling.shape).copy_(tiling)


class AscendTreeDraftFA3AttentionImpl(AscendFlashAttentionImpl):
    """The stock FA3 impl; the draft overrides nothing but the log line.

    The parent owns the AICPU registration warmup, the HND/dense layout
    plumbing and the FA3 call. The draft always runs the dense layout.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        logger.info_once("Using Ascend FA3 for the MegaTree draft.", scope="process")


class AscendTreeVerifyFA3AttentionMetadataBuilder(AscendFlashAttentionMetadataBuilder):
    """Build a final blocked mask only for target batches that verify a tree."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        shape = TreeShape.from_config(vllm_config)
        if shape is None:
            raise ValueError("Tree FA3 verification requires tree_spec_config")
        # The stock builder sizes FULL_DECODE_ONLY tiling by draft depth.
        # Target graphs replay budget + 1 queries and must reuse that tiling.
        self.capture_query_len = shape.target_verification_width
        scheduler = vllm_config.scheduler_config
        rows = min(scheduler.max_num_seqs * self.capture_query_len, scheduler.max_num_batched_tokens)
        # All graph sizes owned by this builder use the same address and KV stride.
        self._verify_mask = torch.empty(
            (rows, align_up(vllm_config.model_config.max_model_len)), dtype=torch.int8, device=device
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: AscendCommonAttentionMetadata,
        fast_build: bool = False,
    ) -> AscendFlashAttentionMetadata:
        common = common_attn_metadata
        offsets = common.query_start_loc_cpu[: common.num_reqs + 1]
        visibility = common.tree_visibility
        if common.for_cudagraph_capture:
            # Target FULL descriptors are uniform. Metadata is prepared before
            # the forward context, and seq_lens can already be on the device.
            verify = (offsets.diff() == self.capture_query_len).tolist()
            if any(verify):
                eye = torch.eye(self.capture_query_len - 1, dtype=torch.bool, device=self.device)
                visibility = eye.expand(common.num_reqs, -1, -1)
        elif common.tree_verify_mask_cpu is not None:
            verify = common.tree_verify_mask_cpu[: common.num_reqs].tolist()
        else:
            verify = []
        if not any(verify):
            return super().build(common_prefix_len, common, fast_build)
        if visibility is None or visibility.shape[0] < len(verify):
            raise ValueError("Tree FA3 verification requires visibility for every real request")

        metadata = super().build(common_prefix_len, common.replace(causal=False), fast_build)
        # Match FA3's active prefix, which can exclude padded requests.
        active = metadata.query_start_loc.numel() - 1
        total_q = int(offsets[active])
        flat = self._verify_mask
        if total_q > flat.shape[0]:
            if common.for_cudagraph_capture:
                raise ValueError("Tree FA3 capture exceeds the configured query capacity")
            # A long prefill mixed with verification can exceed all decode
            # buckets. Its temporary mask must never replace captured storage.
            kv = flat.shape[1]
            if common.seq_lens_cpu_upper_bound is not None:
                kv = min(kv, align_up(int(common.seq_lens_cpu_upper_bound[:active].max())))
            flat = flat.new_empty((total_q, kv))
        real = min(active, len(verify))
        lengths = common.query_start_loc[1 : real + 1] - common.query_start_loc[:real]
        roots = common.seq_lens[:real] - lengths
        for row in range(real):
            start, end = int(offsets[row]), int(offsets[row + 1])
            if start == end:
                continue
            if verify[row] and end - start > visibility.shape[1] + 1:
                raise ValueError("Tree FA3 query exceeds the visibility table")
            block = flat[start:end].view(1, 1, end - start, flat.shape[1])
            fill_tree_attention_mask_triton(
                block, visibility[row : row + 1], roots[row : row + 1], causal=not verify[row]
            )
        # Block only this bucket's padding. Each live row was fully overwritten.
        flat[int(offsets[real]) : metadata.num_input_tokens].fill_(1)
        metadata.fa3_tree_mask = flat[:total_q]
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
        from flash_attn_npu_3 import fa3_custom_mask

        with fa3_custom_mask(tree_mask):
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )
