# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Hybrid attention backend for Gemma4-style head_dim=512 MTP layers.

The Gemma4 target runs its MTP verify step with k+1 queries per request on
head_dim=512 global-attention layers. On A2/A3, the shared FIA TND path rejects
head_dim=512, and the model-runner capture metadata never emits SpecDecoding,
so the stock capture paths cannot serve this geometry.

``attention_v1`` is shared with every other GQA backend and must not be
specialized there, so this module provides a dedicated backend that
``NPUPlatform.get_attn_backend_cls`` selects per layer (see
``_want_large_head_paged_verify``).

This file currently implements the FULL cudagraph strategy only:

* FULL: capture the stock PagedAttention op over a one-query-per-row view of
  the metadata (``expand_pa_per_token_rows``). FULL graph replay re-binds the
  expanded block table and context lengths through
  ``LargeHeadPAParamProvider``.

The non-FULL (flash-attention-npu v4) strategy lands in a follow-up commit.
Until then a non-FULL step falls back to the base FIA path unchanged.
"""

from dataclasses import dataclass
from typing import Any, cast

import torch
import torch_npu

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_v1 import (
    _PA_WORKSPACE_KEY,
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendAttentionMetadataBuilder,
    AscendMetadata,
)
from vllm_ascend.attention.utils import (
    FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE,
    expand_pa_per_token_rows,
    in_full_cudagraph_mode,
)
from vllm_ascend.compilation.updatable_graph import (
    get_capture_resource,
    register_task,
)

LARGE_HEAD_STRATEGY_PA = "pa"


@dataclass
class AscendLargeHeadMetadata(AscendMetadata):
    # Execution strategy for this step: "" (default fallback) or "pa" (FULL
    # cudagraph capture over the expanded PA view).
    large_head_strategy: str = ""
    # FULL cudagraph mode: the layer is captured by full_graph_pa, so the
    # graph-update provider must rebind PagedAttention kwargs instead of the
    # FIA ones. Kept under the historical name for the config alias.
    b1_pa_graph: bool = False
    # PA-layout view for the FULL-mode capture: one block-table row and one
    # context length per query token, because the decode-only PA op splits the
    # query evenly over the context_lens rows. Kept separate from
    # ``block_tables``/``seq_lens`` on purpose: FULL mode does not guarantee
    # that every step is replayed from a graph, and an uncaptured step runs
    # eagerly through the stock FIA path, which binds one row per request.
    pa_block_tables: torch.Tensor | None = None
    pa_seq_lens: torch.Tensor | None = None
    pa_rows_expanded: bool = False


def _pa_graph_tables(metadata) -> tuple[torch.Tensor, torch.Tensor]:
    """The expanded one-query-per-row PA view a FULL-mode capture replays against.

    Reads the dedicated ``pa_block_tables``/``pa_seq_lens`` fields rather than
    ``block_tables``/``seq_lens`` so the stock per-request layout survives for
    steps that miss the capture sizes and fall back to the stock FIA path.
    """
    block_tables = getattr(metadata, "pa_block_tables", None)
    seq_lens = getattr(metadata, "pa_seq_lens", None)
    if block_tables is None or seq_lens is None:
        raise RuntimeError(
            "The large-head FULL capture binds the expanded PA view, but the builder did not "
            "expand the metadata (pa_block_tables/pa_seq_lens are None)."
        )
    return block_tables, seq_lens


@dataclass(frozen=True, slots=True)
class LargeHeadPAParamProvider:
    """Provider for the FULL-mode full_graph_pa capture of the large-head group.

    The stock ``PAParamProvider`` binds ``block_tables``/``seq_lens``, which
    keep the per-request FIA layout on purpose; the capture itself was built
    from the expanded PA view, so replay has to rebind those fields instead.
    """

    layer_name: str | None

    def resolve(self, attn_metadata) -> dict[str, Any]:
        block_table, context_lens = _pa_graph_tables(attn_metadata[self.layer_name])
        return {
            "block_table": block_table,
            "context_lens": context_lens,
        }


class AscendLargeHeadAttentionMetadataBuilder(AscendAttentionMetadataBuilder):
    """Metadata builder for the head_dim=512 large-head layers.

    Attaches the expanded one-query-per-row PagedAttention view on every build
    when the engine runs FULL cudagraphs, so both capture and uncaptured eager
    steps replay the same layout.
    """

    metadata_cls: type[AscendLargeHeadMetadata] = AscendLargeHeadMetadata

    def _is_large_head(self) -> bool:
        return getattr(self.kv_cache_spec, "head_size", None) == FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
    ) -> AscendLargeHeadMetadata:
        # The base build instantiates self.metadata_cls, i.e. AscendLargeHeadMetadata.
        metadata = cast(
            AscendLargeHeadMetadata,
            super().build(common_prefix_len, common_attn_metadata, fast_build=fast_build),
        )
        if not self._is_large_head() or not in_full_cudagraph_mode(self.vllm_config):
            return metadata
        # FULL cudagraph mode captures this group through full_graph_pa: the
        # decode-only PA op needs one query per row, so re-lay multi-query
        # steps into the separate PA view. block_tables/seq_lens keep the
        # per-request layout for steps that miss the capture sizes.
        metadata.large_head_strategy = LARGE_HEAD_STRATEGY_PA
        metadata.b1_pa_graph = True
        if not expand_pa_per_token_rows(metadata):
            raise RuntimeError(
                "FULL cudagraph mode captures the large-head group through full_graph_pa, which "
                "needs one query per PA row, but the metadata layout could not be expanded "
                f"(actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                f"seq_lens_list={metadata.seq_lens_list})."
            )
        return metadata


class AscendLargeHeadAttentionBackendImpl(AscendAttentionBackendImpl):
    """Base GQA implementation plus the FULL-mode large-head PA capture."""

    def _captures_large_head_pa(self) -> bool:
        """True when a head_dim=512 non-sliding layer must route to PA capture.

        FIA TND does not support head_dim=512 (Gemma4 global attention), and
        during MTP capture the regular PA gate in forward_impl never fires
        because the dummy metadata is not DecodeOnly and speculative decoding
        disables ``using_paged_attention``.
        """
        return (
            bool(_EXTRA_CTX.capturing)
            and self.head_size == FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE
            and self.sliding_window is None
            and in_full_cudagraph_mode(self.vllm_config)
        )

    def forward_fused_infer_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        kv_cache=None,
    ):
        if self._captures_large_head_pa():
            # MTP capture metadata is not labeled SpecDecoding, so the PA gate
            # in forward_impl cannot route here; hook in before the base FIA
            # capture, which rejects head_dim=512.
            return self.full_graph_pa(query, attn_metadata, output)
        return super().forward_fused_infer_attention(query, key, value, attn_metadata, output, kv_cache)

    def full_graph_pa(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
    ):
        """FULL-mode capture of the large-head group over the expanded PA view.

        Mirrors AscendAttentionBackendImpl.full_graph_pa, but binds
        ``pa_block_tables``/``pa_seq_lens`` and replays through
        LargeHeadPAParamProvider. The stock ``block_tables``/``seq_lens`` must
        stay in the per-request layout, because a step that misses the capture
        sizes runs eagerly and falls back to the stock FIA path.
        """
        block_table, context_lens = _pa_graph_tables(attn_metadata)
        workspace = get_capture_resource(
            _PA_WORKSPACE_KEY,
            lambda: torch_npu._npu_paged_attention_get_workspace(
                query=query,
                key_cache=self.key_cache,
                value_cache=self.value_cache,
                num_kv_heads=self.num_kv_heads,
                num_heads=self.num_heads,
                scale_value=self.scale,
                block_table=block_table,
                context_lens=context_lens,
                out=output,
            ),
        )
        register_task(
            torch_npu._npu_paged_attention,
            {
                "query": query,
                "key_cache": self.key_cache,
                "value_cache": self.value_cache,
                "num_kv_heads": self.num_kv_heads,
                "num_heads": self.num_heads,
                "scale_value": self.scale,
                "block_table": block_table,
                "context_lens": context_lens,
                "out": output,
                "workspace": workspace,
            },
            LargeHeadPAParamProvider(self._layer_name),
        )
        return output


class AscendLargeHeadAttentionBackend(AscendAttentionBackend):
    """Backend for head_dim=512 layers served by the hybrid paged-verify path."""

    @staticmethod
    def get_impl_cls() -> type[AscendLargeHeadAttentionBackendImpl]:
        return AscendLargeHeadAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type[AscendLargeHeadAttentionMetadataBuilder]:
        return AscendLargeHeadAttentionMetadataBuilder


__all__ = [
    "AscendLargeHeadAttentionBackend",
    "AscendLargeHeadAttentionBackendImpl",
    "AscendLargeHeadAttentionMetadataBuilder",
    "AscendLargeHeadMetadata",
    "LargeHeadPAParamProvider",
]
