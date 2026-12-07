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

Two strategies serve the group, chosen per step by the metadata builder:

* FULL cudagraph: capture the stock PagedAttention op over a one-query-per-row
  view of the metadata (``expand_pa_per_token_rows``). Replay re-binds the
  expanded block table and context lengths.
* Other graph modes: flash-attention-npu v4 varlen paged attention. Replay
  re-binds the block table, ``seqused_k`` and ``cu_seqlens_q``.

Geometries that neither strategy can serve (pure prefill, mixed prefill/decode,
non-causal steps) keep an empty strategy and fall through to the base backend,
which owns the head_dim=512 prefill helper.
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
    AscendAttentionState,
    AscendMetadata,
)
from vllm_ascend.attention.flash_attention_v4 import (
    fa4_available,
    fa4_varlen_paged_attention,
    get_fa4_graph_buffers,
    get_fa4_scheduler_metadata,
    lookup_fa4_graph_buffers,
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
LARGE_HEAD_STRATEGY_FA4 = "fa4"


@dataclass
class AscendLargeHeadMetadata(AscendMetadata):
    # Execution strategy for this step: "" (base backend fallback), "pa" (stock
    # PagedAttention over the expanded per-token view) or "fa4" (varlen paged
    # attention from flash-attention-npu v4).
    large_head_strategy: str = ""
    # FULL cudagraph mode: the layer is captured by full_graph_pa, so the
    # graph-update provider must rebind PagedAttention kwargs instead of the
    # FIA ones. Kept under the historical name for the config alias.
    b1_pa_graph: bool = False
    # PA-layout view for the PA strategy: one block-table row and one context
    # length per query token, because the decode-only PA op splits the query
    # evenly over the context_lens rows. Kept separate from
    # ``block_tables``/``seq_lens`` on purpose: eager steps and the base FIA
    # fallback still bind one row per request.
    pa_block_tables: torch.Tensor | None = None
    pa_seq_lens: torch.Tensor | None = None
    pa_rows_expanded: bool = False

    # ---- flash-attention-npu v4 fields ----
    fa4_block_table: torch.Tensor | None = None
    fa4_seqused_k: torch.Tensor | None = None
    fa4_cu_seqlens_q: torch.Tensor | None = None
    fa4_max_qlen: int = 1
    # Built once at capture time, outside the capture stream.
    fa4_scheduler_metadata: torch.Tensor | None = None


def _pa_graph_tables(metadata) -> tuple[torch.Tensor, torch.Tensor]:
    """The expanded one-query-per-row PA view a PA capture replays against."""
    block_tables = getattr(metadata, "pa_block_tables", None)
    seq_lens = getattr(metadata, "pa_seq_lens", None)
    if block_tables is None or seq_lens is None:
        raise RuntimeError(
            "The large-head PA capture binds the expanded PA view, but the builder did not "
            "expand the metadata (pa_block_tables/pa_seq_lens are None)."
        )
    return block_tables, seq_lens


def _fa4_graph_tensors(metadata, layer_name: str | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    block_table = getattr(metadata, "fa4_block_table", None)
    seqused_k = getattr(metadata, "fa4_seqused_k", None)
    cu_seqlens_q = getattr(metadata, "fa4_cu_seqlens_q", None)
    if block_table is None or seqused_k is None or cu_seqlens_q is None:
        raise RuntimeError(
            "The large-head FA4 strategy needs fa4_block_table/fa4_seqused_k/fa4_cu_seqlens_q, "
            f"but layer {layer_name!r} has incomplete metadata."
        )
    return block_table, seqused_k, cu_seqlens_q


def _query_lengths(actual_seq_lengths_q: list[int] | None) -> list[int]:
    if not actual_seq_lengths_q:
        return []
    lengths: list[int] = []
    prev = 0
    for end in actual_seq_lengths_q:
        lengths.append(int(end) - prev)
        prev = int(end)
    return lengths


def _uniform_query_len(actual_seq_lengths_q: list[int] | None) -> int | None:
    """Per-request query length when every request has the same value."""
    if not actual_seq_lengths_q:
        return None
    prev = 0
    query_len = int(actual_seq_lengths_q[0])
    for end in actual_seq_lengths_q:
        if int(end) - prev != query_len:
            return None
        prev = int(end)
    return query_len


def _cumulative_q_lens(actual_seq_lengths_q: list[int], device: torch.device) -> torch.Tensor:
    """list[int] -> int32 device tensor for FA4 cu_seqlens_q."""
    return torch.tensor([0, *actual_seq_lengths_q], dtype=torch.int32, device=device)


def _max_query_len(actual_seq_lengths_q: list[int] | None) -> int:
    lengths = _query_lengths(actual_seq_lengths_q)
    return max(lengths, default=1)


def large_head_verify_graph_params(
    layer_name: str | None,
    metadata: AscendLargeHeadMetadata,
) -> dict[str, Any]:
    """Per-step args for a verify-width draft graph task."""
    if metadata.large_head_strategy == LARGE_HEAD_STRATEGY_PA:
        block_table, context_lens = _pa_graph_tables(metadata)
        return {"block_table": block_table, "context_lens": context_lens}
    block_table, seqused_k, cu_seqlens_q = _fa4_graph_tensors(metadata, layer_name)
    return {
        "block_table": block_table,
        "seqused_k": seqused_k,
        "cu_seqlens_q": cu_seqlens_q,
    }


def large_head_decode_graph_params(
    metadata: AscendLargeHeadMetadata,
    seq_lens: list[int],
) -> dict[str, Any]:
    """Per-step args for a draft one-query graph task."""
    device = metadata.seq_lens.device
    if metadata.large_head_strategy == LARGE_HEAD_STRATEGY_PA:
        block_table, _ = _pa_graph_tables(metadata)
        return {
            "block_table": block_table,
            "context_lens": torch.tensor(seq_lens, dtype=torch.int32, device=device),
        }
    block_table, _, cu_seqlens_q = _fa4_graph_tensors(metadata, None)
    return {
        "block_table": block_table,
        "seqused_k": torch.tensor(seq_lens, dtype=torch.int32, device=device),
        "cu_seqlens_q": cu_seqlens_q,
    }


@dataclass(frozen=True, slots=True)
class LargeHeadPAParamProvider:
    """Provider for the PA capture of the large-head group.

    The stock ``PAParamProvider`` binds ``block_tables``/``seq_lens``, which
    keep the per-request FIA layout on purpose; the capture itself was built
    from the expanded PA view, so replay rebinds those fields instead.
    """

    layer_name: str | None

    def resolve(self, attn_metadata) -> dict[str, Any]:
        metadata = attn_metadata[self.layer_name]
        if metadata.pa_block_tables is None or metadata.pa_seq_lens is None:
            # An FA4 capture can fall back to full_graph_pa on a buffer-cache
            # miss. Replay metadata is rebuilt eagerly and does not carry the
            # expanded view, so rebuild it here, outside any graph-task update.
            if not expand_pa_per_token_rows(metadata):
                raise RuntimeError(
                    "The large-head PA graph needs the expanded one-query-per-row view, "
                    f"but the metadata of layer {self.layer_name!r} could not be expanded."
                )
        return {
            "block_table": metadata.pa_block_tables,
            "context_lens": metadata.pa_seq_lens,
        }


@dataclass(frozen=True, slots=True)
class LargeHeadFa4ParamProvider:
    """Provider that rebinds the FA4 dynamic tensors at replay."""

    layer_name: str | None

    def resolve(self, attn_metadata) -> dict[str, Any]:
        metadata = attn_metadata[self.layer_name]
        block_table, seqused_k, cu_seqlens_q = _fa4_graph_tensors(metadata, self.layer_name)
        return {
            "block_table": block_table,
            "seqused_k": seqused_k,
            "cu_seqlens_q": cu_seqlens_q,
        }


class AscendLargeHeadAttentionMetadataBuilder(AscendAttentionMetadataBuilder):
    """Metadata builder for the head_dim=512 large-head layers."""

    metadata_cls: type[AscendLargeHeadMetadata] = AscendLargeHeadMetadata

    def _is_large_head(self) -> bool:
        return getattr(self.kv_cache_spec, "head_size", None) == FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE

    def _use_fa4(self) -> bool:
        # Imported lazily: ascend_config pulls in the vLLM config graph.
        from vllm.config import CUDAGraphMode
        from vllm_ascend.ascend_config import get_ascend_config

        config = get_ascend_config().large_head_paged_verify_config
        if config.backend == "pa":
            return False
        mode = getattr(
            getattr(self.vllm_config, "compilation_config", None),
            "cudagraph_mode",
            None,
        )
        if mode is not None and mode != CUDAGraphMode.NONE:
            # FA4's runtime tiling kernel does stream-bound work that cannot be
            # captured, so every graph mode keeps the large-head group on PA.
            return False
        available = fa4_available()
        if config.backend == "fa4" and not available:
            raise RuntimeError(
                "large_head_paged_verify_config.backend='fa4' but flash-attention-npu v4 is not "
                "importable; install it or select backend='auto'/'pa'."
            )
        return available

    def _verify_len(self) -> int | None:
        spec_config = getattr(self, "speculative_config", None) or self.vllm_config.speculative_config
        if spec_config is None:
            return None
        return spec_config.num_speculative_tokens + 1

    def _large_head_eligible(self, metadata: AscendLargeHeadMetadata) -> bool:
        """True for uniform decode or verify-width steps over a paged cache.

        These are the only layouts with a large-head graph to rebind into.
        Pure prefills keep an empty strategy and use the base backend; other
        decode-like shapes are routed to the eager PA path by
        ``_attach_large_head_metadata``.
        """
        if getattr(metadata, "num_prefills", 0) > 0 or getattr(metadata, "num_decodes", 0) == 0:
            return False
        if not metadata.causal or metadata.block_tables is None:
            return False
        if metadata.attn_state == AscendAttentionState.PrefillNoCache:
            return False
        query_len = _uniform_query_len(metadata.actual_seq_lengths_q)
        if query_len is None:
            return False
        verify_len = self._verify_len()
        return query_len == 1 or (verify_len is not None and query_len == verify_len)

    def _attach_large_head_metadata(self, metadata: AscendLargeHeadMetadata, *, for_capture: bool) -> None:
        if not self._is_large_head():
            return
        if in_full_cudagraph_mode(self.vllm_config) or for_capture:
            # Captured graphs (FULL and FULL_DECODE_ONLY alike) go through
            # full_graph_pa: FA4's runtime tiling kernel is not capturable, and
            # the decode-only PA op needs one query per row, so re-lay
            # multi-query steps into the separate PA view.
            metadata.large_head_strategy = LARGE_HEAD_STRATEGY_PA
            metadata.b1_pa_graph = True
            if not expand_pa_per_token_rows(metadata):
                raise RuntimeError(
                    "Captured large-head PA graphs need one query per PA row, but the "
                    "metadata layout could not be expanded "
                    f"(actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                    f"seq_lens_list={metadata.seq_lens_list})."
                )
            return

        if not self._large_head_eligible(metadata):
            if getattr(metadata, "num_decodes", 0) == 0:
                # Pure prefill: the base backend owns the 512-dim prefill path.
                return
            if not metadata.causal:
                raise RuntimeError(
                    "Large-head layers do not support non-causal decode batches; "
                    "this shape must not be routed to the large-head backend."
                )
            # Decode-like shapes FA4 cannot take (mixed batches, non-uniform
            # verify widths, ...) go through the per-token eager PA path.
            metadata.large_head_strategy = LARGE_HEAD_STRATEGY_PA
            if not expand_pa_per_token_rows(metadata):
                raise RuntimeError(
                    "A decode batch with head_dim=512 needs the one-query-per-row PA view, "
                    "but the metadata layout could not be expanded "
                    f"(actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                    f"seq_lens_list={metadata.seq_lens_list})."
                )
            return

        if self._use_fa4():
            # The capture path can carry host-side seq_lens; FA4 needs int32
            # tensors on the same device as the paged cache.
            device = metadata.block_tables.device
            metadata.large_head_strategy = LARGE_HEAD_STRATEGY_FA4
            metadata.fa4_block_table = metadata.block_tables
            if metadata.seq_lens_gpu is not None:
                metadata.fa4_seqused_k = metadata.seq_lens_gpu.to(torch.int32)
            else:
                metadata.fa4_seqused_k = metadata.seq_lens.to(device=device, dtype=torch.int32)
            # query_start_loc_gpu can be shorter than the padded block-table
            # rows; the cumulative query list always matches the rows.
            metadata.fa4_cu_seqlens_q = _cumulative_q_lens(metadata.actual_seq_lengths_q, device)
            metadata.fa4_max_qlen = _max_query_len(metadata.actual_seq_lengths_q)
            if for_capture:
                # Must run outside the capture stream; build_for_cudagraph_capture
                # is called before torch.npu.graph() opens.
                metadata.fa4_scheduler_metadata = get_fa4_scheduler_metadata(
                    num_heads=self.model_config.get_num_attention_heads(
                        self.vllm_config.parallel_config
                    ),
                    num_kv_heads=self.model_config.get_num_kv_heads(self.vllm_config.parallel_config),
                    head_size=self.kv_cache_spec.head_size,
                    seqused_k=metadata.fa4_seqused_k,
                    cu_seqlens_q=metadata.fa4_cu_seqlens_q,
                    max_seqlen_q=metadata.fa4_max_qlen,
                    max_seqlen_k=max(metadata.seq_lens_list, default=0),
                )
            return

        # backend="pa" rollback (or FA4 unavailable in auto mode): eager PA.
        metadata.large_head_strategy = LARGE_HEAD_STRATEGY_PA
        if not expand_pa_per_token_rows(metadata):
            raise RuntimeError(
                "large_head_paged_verify_config.backend='pa' needs the one-query-per-row PA view, "
                "but the metadata layout could not be expanded "
                f"(actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                f"seq_lens_list={metadata.seq_lens_list})."
            )

    def _prepare_fa4_capture(self, metadata: AscendLargeHeadMetadata) -> None:
        """Pre-create the FA4 buffers and the PA fallback view outside capture.

        ``full_graph_fa4`` must never allocate or build host tensors while the
        graph is open. Creating the entry here also lets a key miss (different
        query-head count, dtype, ...) fall back to ``full_graph_pa`` instead of
        failing inside the capture stream, so keep the expanded PA view too.
        """
        if metadata.large_head_strategy != LARGE_HEAD_STRATEGY_FA4:
            return
        expand_pa_per_token_rows(metadata)
        block_table = metadata.fa4_block_table
        get_fa4_graph_buffers(
            device=block_table.device,
            capture_size=block_table.shape[0],
            max_qlen=metadata.fa4_max_qlen,
            num_heads=self.model_config.get_num_attention_heads(self.vllm_config.parallel_config),
            head_dim=self.kv_cache_spec.head_size,
            block_table_width=block_table.shape[1],
            dtype=self.model_config.dtype,
        )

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
        self._attach_large_head_metadata(metadata, for_capture=False)
        return metadata

    def build_for_cudagraph_capture(
        self,
        common_attn_metadata,
        **kwargs,
    ) -> AscendLargeHeadMetadata:
        # Bypass the base capture hook and use the same attach path as build(),
        # but build the static FA4 scheduler metadata here, before capture opens.
        metadata = cast(
            AscendLargeHeadMetadata,
            super().build(0, common_attn_metadata),
        )
        self._attach_large_head_metadata(metadata, for_capture=True)
        self._prepare_fa4_capture(metadata)
        return metadata

    def build_for_graph_capture(
        self,
        common_attn_metadata,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
    ) -> AscendLargeHeadMetadata:
        # The base hook calls self.build(), which already attaches the strategy.
        # Add the FA4 scheduler metadata here, still outside the capture stream.
        metadata = cast(
            AscendLargeHeadMetadata,
            super().build_for_graph_capture(common_attn_metadata, attn_state),
        )
        if metadata.large_head_strategy == LARGE_HEAD_STRATEGY_FA4:
            metadata.fa4_scheduler_metadata = get_fa4_scheduler_metadata(
                num_heads=self.model_config.get_num_attention_heads(
                    self.vllm_config.parallel_config
                ),
                num_kv_heads=self.model_config.get_num_kv_heads(self.vllm_config.parallel_config),
                head_size=self.kv_cache_spec.head_size,
                seqused_k=metadata.fa4_seqused_k,
                cu_seqlens_q=metadata.fa4_cu_seqlens_q,
                max_seqlen_q=metadata.fa4_max_qlen,
                max_seqlen_k=max(metadata.seq_lens_list, default=0),
            )
            self._prepare_fa4_capture(metadata)
        return metadata


class AscendLargeHeadAttentionBackendImpl(AscendAttentionBackendImpl):
    """Base GQA implementation plus the large-head PA and FA4 strategies."""

    def _is_large_head_layer(self) -> bool:
        return self.head_size == FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE and self.sliding_window is None

    def _strategy(self, attn_metadata) -> str | None:
        if not self._is_large_head_layer():
            return None
        if in_full_cudagraph_mode(self.vllm_config):
            return LARGE_HEAD_STRATEGY_PA
        strategy = getattr(attn_metadata, "large_head_strategy", "")
        if strategy == LARGE_HEAD_STRATEGY_FA4 and fa4_available():
            return LARGE_HEAD_STRATEGY_FA4
        if strategy == LARGE_HEAD_STRATEGY_PA:
            return LARGE_HEAD_STRATEGY_PA
        if getattr(attn_metadata, "num_decodes", 0) > 0:
            # Decode-like shapes FA4 cannot take fall back to the per-token PA
            # path instead of the base backend.
            return LARGE_HEAD_STRATEGY_PA
        return None

    def _eager_pa_tables(self, metadata: AscendLargeHeadMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        """PA inputs for an eager step, refreshed from the live CPU lengths."""
        query_lens = _query_lengths(metadata.actual_seq_lengths_q)
        if query_lens and all(q == 1 for q in query_lens):
            # Decode steps keep one query per request: ``pa_seq_lens`` would
            # alias the device ``seq_lens`` tensor, which the draft speculator
            # does not refresh after capture, so rebuild from the CPU list.
            return metadata.block_tables, torch.tensor(
                metadata.seq_lens_list, dtype=torch.int32, device=metadata.block_tables.device
            )
        metadata.pa_rows_expanded = False
        if not expand_pa_per_token_rows(metadata):
            raise RuntimeError(
                "The large-head eager PA step needs the one-query-per-row view, but the metadata "
                f"layout could not be expanded (actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                f"seq_lens_list={metadata.seq_lens_list})."
            )
        return _pa_graph_tables(metadata)

    def _fa4_kv_caches(self) -> tuple[torch.Tensor, torch.Tensor]:
        key_cache, value_cache = self.key_cache, self.value_cache
        if self.use_bnsd_kv_cache:
            # HND -> BBND for the paged varlen kernel.
            key_cache = key_cache.transpose(1, 2)
            value_cache = value_cache.transpose(1, 2)
        return key_cache, value_cache

    def forward_paged_attention(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        metadata = cast(AscendLargeHeadMetadata, attn_metadata)
        strategy = self._strategy(metadata)
        if strategy == LARGE_HEAD_STRATEGY_FA4:
            if _EXTRA_CTX.capturing:
                return self.full_graph_fa4(query, metadata, output)
            return self.eager_fa4(query, metadata, output)
        if strategy == LARGE_HEAD_STRATEGY_PA:
            if _EXTRA_CTX.capturing:
                return self.full_graph_pa(query, metadata, output)
            return self.eager_pa(query, metadata, output)
        return super().forward_paged_attention(query, attn_metadata, output)

    def forward_fused_infer_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor,
        kv_cache=None,
    ):
        metadata = cast(AscendLargeHeadMetadata, attn_metadata)
        strategy = self._strategy(metadata)
        if strategy == LARGE_HEAD_STRATEGY_FA4:
            if _EXTRA_CTX.capturing:
                return self.full_graph_fa4(query, metadata, output)
            return self.eager_fa4(query, metadata, output)
        if strategy == LARGE_HEAD_STRATEGY_PA:
            if _EXTRA_CTX.capturing:
                # MTP capture metadata is not labeled SpecDecoding, so the PA
                # gate in forward_impl cannot route here; hook in before the
                # base FIA capture, which rejects head_dim=512.
                return self.full_graph_pa(query, metadata, output)
            if not in_full_cudagraph_mode(self.vllm_config):
                # backend="pa" rollback outside FULL mode: stay in this backend
                # instead of forwarding the 512-wide head to the shared FIA TND.
                return self.eager_pa(query, metadata, output)
        return super().forward_fused_infer_attention(query, key, value, attn_metadata, output, kv_cache)

    def full_graph_pa(
        self,
        query: torch.Tensor,
        attn_metadata: AscendLargeHeadMetadata,
        output: torch.Tensor | None = None,
    ):
        """Capture the large-head group over the expanded PA view."""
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

    def eager_pa(
        self,
        query: torch.Tensor,
        attn_metadata: AscendLargeHeadMetadata,
        output: torch.Tensor | None = None,
    ):
        """Uncaptured PA step: refresh the view, then run the stock op."""
        block_table, context_lens = self._eager_pa_tables(attn_metadata)
        torch_npu._npu_paged_attention(
            query=query,
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            num_kv_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            scale_value=self.scale,
            block_table=block_table,
            context_lens=context_lens,
            out=output,
        )
        return output

    def _fa4_scheduler_metadata(self, metadata: AscendLargeHeadMetadata) -> torch.Tensor:
        scheduler_metadata = metadata.fa4_scheduler_metadata
        if scheduler_metadata is None:
            raise RuntimeError(
                "The large-head FA4 capture has no scheduler metadata; the metadata builder must "
                "build it in build_for_cudagraph_capture() before torch.npu.graph() opens."
            )
        return scheduler_metadata

    def full_graph_fa4(
        self,
        query: torch.Tensor,
        attn_metadata: AscendLargeHeadMetadata,
        output: torch.Tensor | None = None,
    ):
        """Capture the large-head group through flash-attention-npu v4."""
        block_table, seqused_k, _ = _fa4_graph_tensors(attn_metadata, self._layer_name)
        buffers = lookup_fa4_graph_buffers(
            device=query.device,
            capture_size=block_table.shape[0],
            max_qlen=attn_metadata.fa4_max_qlen,
            num_heads=self.num_heads,
            head_dim=self.head_size,
            block_table_width=block_table.shape[1],
            dtype=query.dtype,
        )
        if buffers is None:
            if attn_metadata.pa_block_tables is None or attn_metadata.pa_seq_lens is None:
                raise RuntimeError(
                    "The large-head FA4 capture has no pre-created graph buffers for "
                    f"layer {self._layer_name!r} and no expanded PA fallback view. The "
                    "metadata builder must call get_fa4_graph_buffers() and "
                    "expand_pa_per_token_rows() before torch.npu.graph() opens."
                )
            return self.full_graph_pa(query, attn_metadata, output)
        key_cache, value_cache = self._fa4_kv_caches()
        register_task(
            fa4_varlen_paged_attention,
            {
                "query": query,
                "key_cache": key_cache,
                "value_cache": value_cache,
                "block_table": block_table,
                "seqused_k": seqused_k,
                "cu_seqlens_q": buffers.cu_seqlens_q,
                "max_seqlen_q": attn_metadata.fa4_max_qlen,
                # Static upper bound: the captured graph must stay valid as
                # context lengths grow, and a device-side max would sync.
                "max_seqlen_k": self.vllm_config.model_config.max_model_len,
                "out": output,
                "softmax_scale": self.scale,
                "causal": True,
                "scheduler_metadata": self._fa4_scheduler_metadata(attn_metadata),
            },
            LargeHeadFa4ParamProvider(self._layer_name),
        )
        return output

    def eager_fa4(
        self,
        query: torch.Tensor,
        attn_metadata: AscendLargeHeadMetadata,
        output: torch.Tensor | None = None,
    ):
        """Uncaptured FA4 step: rebuild the dynamic lengths from CPU metadata."""
        block_table = attn_metadata.fa4_block_table
        cu_seqlens_q = attn_metadata.fa4_cu_seqlens_q
        if block_table is None or cu_seqlens_q is None:
            raise RuntimeError(
                "The large-head FA4 strategy needs fa4_block_table/fa4_cu_seqlens_q, but the "
                f"metadata of layer {self._layer_name!r} is incomplete."
            )
        seqused_k = torch.tensor(attn_metadata.seq_lens_list, dtype=torch.int32, device=query.device)
        key_cache, value_cache = self._fa4_kv_caches()
        return fa4_varlen_paged_attention(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            seqused_k=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=attn_metadata.fa4_max_qlen,
            max_seqlen_k=max(attn_metadata.seq_lens_list, default=0),
            out=output,
            softmax_scale=self.scale,
            causal=True,
            scheduler_metadata=attn_metadata.fa4_scheduler_metadata,
        )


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
    "LargeHeadFa4ParamProvider",
    "LargeHeadPAParamProvider",
    "large_head_decode_graph_params",
    "large_head_verify_graph_params",
]
