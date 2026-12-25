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

* FULL cudagraph verify/prefill captures and their replays: flash-attention-npu
  v4 over a one-query-per-row paged view. Token-keyed capture buckets are not
  always verify-shaped (4-token: 4x1, 8-token: 8x1, 16-token: 8x2), but the
  captured graph still runs the one-query-per-row kernel over the whole bucket,
  so every capture bucket binds the per-token ``page_table``/``seqused_k``
  buffers, and every replay refreshes their contents in place before the graph
  replays.
* FULL cudagraph steps that miss those buffers (e.g. prefill or mixed batches
  larger than the largest token-keyed bucket, which run eagerly): the same v4
  kernel over the step's per-request block table and cumulative query lengths,
  using tensors allocated for that step.
* FULL cudagraph single-query decode steps (draft decode graphs), and any step
  without flash-attention-npu v4: the stock PagedAttention op over the same
  one-query-per-row view. Replay re-binds the expanded block table and context
  lengths through the graph tasks.
* FULL_DECODE_ONLY cudagraph capture, warm-up and replay: the stock
  PagedAttention op over the expanded one-query-per-row view. The builder sets
  ``b1_pa_graph`` so the capture warm-up stays on the captured PA task, and
  ``"fa4"`` is rejected at backend selection for this mode.
* Other graph modes and eager: flash-attention-npu v4 varlen paged attention.
  Replay re-binds the block table, ``seqused_k`` and ``cu_seqlens_q``.

Geometries that no strategy can serve (pure prefill outside FULL mode,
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
    lookup_fa4_graph_buffers,
    update_fa4_graph_buffers,
)
from vllm_ascend.attention.utils import (
    FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE,
    expand_pa_per_token_rows,
    in_full_cudagraph_mode,
    in_full_decode_only_cudagraph_mode,
)
from vllm_ascend.compilation.updatable_graph import (
    get_capture_resource,
    register_task,
)
from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)

LARGE_HEAD_STRATEGY_PA = "pa"
LARGE_HEAD_STRATEGY_FA4 = "fa4"
# Strategy/capture combinations already reported, so the log stays one line per
# decision instead of one line per step.
_LOGGED_STRATEGIES: set[tuple[str, bool]] = set()


def _log_strategy(strategy: str, for_capture: bool) -> None:
    key = (strategy, for_capture)
    if key in _LOGGED_STRATEGIES:
        return
    _LOGGED_STRATEGIES.add(key)
    logger.info(
        "large-head head_dim=512 attention: strategy=%s capture=%s",
        strategy or "base-backend",
        for_capture,
    )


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
    # Layout the expanded view was built from, so the shared metadata expands
    # once per step instead of once per layer.
    pa_view_key: tuple | None = None

    # ---- flash-attention-npu v4 fields ----
    fa4_block_table: torch.Tensor | None = None
    fa4_seqused_k: torch.Tensor | None = None
    # Eager FA4 only: device ``seqused_k`` built once per metadata object by
    # ``eager_fa4`` from the live host lengths and shared by every layer in the
    # group, instead of rebuilding it on each layer's forward.
    fa4_eager_seqused_k: torch.Tensor | None = None
    fa4_cu_seqlens_q: torch.Tensor | None = None
    fa4_max_qlen: int = 1
    # True when the per-token FA4 tensors are the capture-time buffers that the
    # replay must refresh in place, instead of per-step tensors.
    fa4_static_view: bool = False
    # KV-length upper bound frozen into the captured launch.
    fa4_max_seqlen_k: int = 0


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
    metadata: AscendLargeHeadMetadata,
) -> dict[str, Any]:
    """Per-step args for a verify-width draft graph task.

    FA4 captures bind their per-token buffers at capture time and register no
    graph task (see ``full_graph_fa4``), so only the PagedAttention strategy
    has task arguments to rebind.
    """
    if metadata.large_head_strategy != LARGE_HEAD_STRATEGY_PA:
        return {}
    block_table, context_lens = _pa_graph_tables(metadata)
    return {"block_table": block_table, "context_lens": context_lens}


def large_head_decode_graph_params(
    metadata: AscendLargeHeadMetadata,
    seq_lens: list[int],
) -> dict[str, Any]:
    """Per-step args for a draft one-query graph task.

    As in ``large_head_verify_graph_params``, FA4 has no graph task to update;
    its replay reads the refreshed capture buffers instead.
    """
    if metadata.large_head_strategy != LARGE_HEAD_STRATEGY_PA:
        return {}
    device = metadata.seq_lens.device
    block_table, _ = _pa_graph_tables(metadata)
    return {
        "block_table": block_table,
        "context_lens": torch.tensor(seq_lens, dtype=torch.int32, device=device),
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


class AscendLargeHeadAttentionMetadataBuilder(AscendAttentionMetadataBuilder):
    """Metadata builder for the head_dim=512 large-head layers."""

    metadata_cls: type[AscendLargeHeadMetadata] = AscendLargeHeadMetadata

    def _is_large_head(self) -> bool:
        return getattr(self.kv_cache_spec, "head_size", None) == FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE

    def _use_fa4(self) -> bool:
        # Imported lazily: ascend_config pulls in the vLLM config graph.
        from vllm_ascend.ascend_config import get_ascend_config

        config = get_ascend_config().large_head_paged_verify_config
        if config.backend == "pa":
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

    def _is_single_query_decode(self, metadata: AscendLargeHeadMetadata) -> bool:
        """True for one-token-per-request decode steps (draft decode graphs).

        A partially filled graph batch repeats the last cumulative query end
        for its padded rows, so those rows carry zero-length queries; the step
        is still one query per request row.
        """
        if getattr(metadata, "num_prefills", 0) > 0:
            return False
        query_lens = _query_lengths(metadata.actual_seq_lengths_q)
        return bool(query_lens) and max(query_lens) == 1

    def _full_fa4_eligible(self, metadata: AscendLargeHeadMetadata, *, for_capture: bool) -> bool:
        """Whether a FULL step should bind the per-token FA4 buffers.

        Token-keyed FULL capture buckets are not always verify-shaped (4-token:
        4x1, 8-token: 8x1, 16-token: 8x2), but the captured graph still runs the
        one-query-per-row kernel over the whole bucket, which is exactly what a
        replay into that bucket presents, so every causal decode-like capture
        binds FA4. Replays refresh those buffers for verify-width decode and
        prefill steps; single-query decode steps (draft decode graphs) keep PA,
        because their context lengths are rebuilt per draft step outside this
        builder.
        """
        if not metadata.causal or metadata.block_tables is None:
            return False
        if for_capture:
            return True
        return not self._is_single_query_decode(metadata)

    def _fa4_geometry(self, page_table: torch.Tensor) -> dict[str, Any]:
        """The capture geometry of the per-token FA4 view."""
        return {
            "device": page_table.device,
            "capture_size": page_table.shape[0],
            "max_qlen": 1,
            "num_heads": self.model_config.get_num_attention_heads(self.vllm_config.parallel_config),
            "num_kv_heads": self.model_config.get_num_kv_heads(self.vllm_config.parallel_config),
            "head_dim": self.kv_cache_spec.head_size,
            "block_table_width": page_table.shape[1],
            "dtype": self.model_config.dtype,
            # The capture-time tiling data freezes the maximum KV length, so it
            # is built for the largest length any replay can present.
            "max_seqlen_k": self.vllm_config.model_config.max_model_len,
        }

    def _attach_fa4_full(self, metadata: AscendLargeHeadMetadata, *, for_capture: bool) -> bool:
        """Bind a FULL step to the per-token FA4 paged view.

        The v4 kernel stores the ``page_table``/``seqused_k``/``cu_seqlens_q``
        device pointers in the captured launch, so a replay can only observe new
        values through those same buffers. The step's one-query-per-row view is
        therefore copied into the capture-time buffers here, on the step's own
        stream and before the graph replays. ``cu_seqlens_q`` stays constant:
        every row carries exactly one query.

        Returns ``False`` when no capture-time buffer matches this geometry.
        A captured graph always replays into a bucket it captured, so a miss is
        an eager step: the caller then binds the step's own per-request tensors
        (``_attach_fa4_eager``) instead of keeping the PagedAttention strategy.
        """
        if not expand_pa_per_token_rows(metadata):
            raise RuntimeError(
                "The FULL large-head FA4 capture needs one query per row, but the metadata "
                f"layout could not be expanded (actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                f"seq_lens_list={metadata.seq_lens_list})."
            )
        page_table = metadata.pa_block_tables
        assert page_table is not None, "expand_pa_per_token_rows() must fill the expanded view"
        assert metadata.pa_seq_lens is not None, "expand_pa_per_token_rows() must fill the context lengths"
        # Padding rows of a partially filled bucket can carry a zero context
        # length; clamp without mutating the source tensor.
        seqused_k = metadata.pa_seq_lens.to(device=page_table.device, dtype=torch.int32).clamp(min=1)
        geometry = self._fa4_geometry(page_table)
        if for_capture:
            buffers = get_fa4_graph_buffers(**geometry)
        else:
            buffers = lookup_fa4_graph_buffers(**geometry)
            if buffers is None:
                return False
        update_fa4_graph_buffers(buffers, page_table, seqused_k)
        metadata.large_head_strategy = LARGE_HEAD_STRATEGY_FA4
        metadata.b1_pa_graph = False
        metadata.fa4_block_table = buffers.page_table
        metadata.fa4_seqused_k = buffers.seqused_k
        metadata.fa4_cu_seqlens_q = buffers.cu_seqlens_q
        metadata.fa4_max_qlen = geometry["max_qlen"]
        metadata.fa4_static_view = True
        metadata.fa4_max_seqlen_k = buffers.max_seqlen_k
        return True

    def _attach_fa4_eager(self, metadata: AscendLargeHeadMetadata) -> bool:
        """Bind an uncaptured FULL step to the v4 kernel with per-step tensors.

        Prefill and mixed batches larger than the largest token-keyed capture
        bucket run eagerly, so no captured launch holds the v4 buffer pointers:
        the step can pass its own per-request block table and cumulative query
        lengths. ``eager_fa4`` builds ``seqused_k`` once per metadata object from
        the live host lengths (after any draft-step patch), so only the static
        per-step geometry is bound here.
        """
        actual_seq_lengths_q = metadata.actual_seq_lengths_q
        block_tables = metadata.block_tables
        if not actual_seq_lengths_q or block_tables is None:
            return False
        device = block_tables.device
        metadata.large_head_strategy = LARGE_HEAD_STRATEGY_FA4
        metadata.b1_pa_graph = False
        # query_start_loc_gpu can be shorter than the padded block-table rows;
        # the cumulative query list always matches the live request rows.
        metadata.fa4_block_table = block_tables[: len(actual_seq_lengths_q)]
        metadata.fa4_seqused_k = None
        metadata.fa4_cu_seqlens_q = _cumulative_q_lens(actual_seq_lengths_q, device)
        metadata.fa4_max_qlen = _max_query_len(actual_seq_lengths_q)
        metadata.fa4_static_view = False
        metadata.fa4_max_seqlen_k = max(metadata.seq_lens_list, default=0)
        return True

    def _attach_large_head_metadata(self, metadata: AscendLargeHeadMetadata, *, for_capture: bool) -> None:
        if not self._is_large_head():
            return
        if in_full_decode_only_cudagraph_mode(self.vllm_config):
            if metadata.block_tables is None or not metadata.causal:
                # Cache-less prefill and non-causal batches cannot use the
                # causal one-query-per-row view; the base backend owns them.
                return
            # FULL_DECODE_ONLY keeps capability parity with the paged-verify
            # backend: the captured decode graphs and their replays both bind
            # the expanded one-query-per-row PagedAttention view. FA4 is not
            # used here because its per-launch scheduler metadata cannot be
            # built inside the speculator capture stream (507903).
            metadata.large_head_strategy = LARGE_HEAD_STRATEGY_PA
            metadata.b1_pa_graph = True
            if not expand_pa_per_token_rows(metadata):
                raise RuntimeError(
                    "FULL_DECODE_ONLY captures the 512-dim group through the expanded "
                    "PagedAttention view, which needs one query per PA row, but the metadata "
                    "layout could not be expanded "
                    f"(actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                    f"seq_lens_list={metadata.seq_lens_list})."
                )
            _log_strategy(LARGE_HEAD_STRATEGY_PA, for_capture)
            return
        if in_full_cudagraph_mode(self.vllm_config):
            # Captured FULL graphs cannot rebind a freshly allocated paged view,
            # so both strategies use one-query-per-row metadata. Every capture
            # bucket runs the v4 kernel (replays refresh its buffers in place);
            # eager steps that miss a bucket (prefill or mixed batches larger
            # than the largest bucket) run the v4 kernel over their per-request
            # tensors; single-query decode steps keep the stock PagedAttention
            # op, whose arguments the graph task update can still rebind.
            if self._use_fa4() and self._full_fa4_eligible(metadata, for_capture=for_capture):
                if self._attach_fa4_full(metadata, for_capture=for_capture):
                    _log_strategy(LARGE_HEAD_STRATEGY_FA4, for_capture)
                    return
                if not for_capture and self._attach_fa4_eager(metadata):
                    _log_strategy(LARGE_HEAD_STRATEGY_FA4, for_capture)
                    return
            metadata.large_head_strategy = LARGE_HEAD_STRATEGY_PA
            metadata.b1_pa_graph = True
            if not expand_pa_per_token_rows(metadata):
                raise RuntimeError(
                    "Captured large-head PA graphs need one query per PA row, but the "
                    "metadata layout could not be expanded "
                    f"(actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                    f"seq_lens_list={metadata.seq_lens_list})."
                )
            _log_strategy(LARGE_HEAD_STRATEGY_PA, for_capture)
            return

        if for_capture:
            # Non-FULL graph captures keep the PagedAttention op: their replay is
            # driven by the graph task update, which re-binds the expanded view.
            metadata.large_head_strategy = LARGE_HEAD_STRATEGY_PA
            metadata.b1_pa_graph = True
            if not expand_pa_per_token_rows(metadata):
                raise RuntimeError(
                    "Captured large-head PA graphs need one query per PA row, but the "
                    "metadata layout could not be expanded "
                    f"(actual_seq_lengths_q={metadata.actual_seq_lengths_q}, "
                    f"seq_lens_list={metadata.seq_lens_list})."
                )
            _log_strategy(LARGE_HEAD_STRATEGY_PA, for_capture)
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
            _log_strategy(LARGE_HEAD_STRATEGY_PA, for_capture)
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
            _log_strategy(LARGE_HEAD_STRATEGY_FA4, for_capture)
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
        _log_strategy(LARGE_HEAD_STRATEGY_PA, for_capture)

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
        # Bypass the base capture hook and use the same attach path as build();
        # the FULL FA4 path creates its capture-time buffers there, before
        # torch.npu.graph() opens.
        metadata = cast(
            AscendLargeHeadMetadata,
            super().build(0, common_attn_metadata),
        )
        self._attach_large_head_metadata(metadata, for_capture=True)
        return metadata

    def build_for_graph_capture(
        self,
        common_attn_metadata,
        attn_state: AscendAttentionState = AscendAttentionState.DecodeOnly,
    ) -> AscendLargeHeadMetadata:
        # The base hook calls self.build(), which already attaches the strategy.
        return cast(
            AscendLargeHeadMetadata,
            super().build_for_graph_capture(common_attn_metadata, attn_state),
        )


class AscendLargeHeadAttentionBackendImpl(AscendAttentionBackendImpl):
    """Base GQA implementation plus the large-head PA and FA4 strategies."""

    def _is_large_head_layer(self) -> bool:
        return self.head_size == FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE and self.sliding_window is None

    def _strategy(self, attn_metadata) -> str | None:
        if not self._is_large_head_layer():
            return None
        if not getattr(attn_metadata, "causal", True):
            # Non-causal (vision/prefix-LM) batches cannot be expressed by the
            # causal paged view; let the base backend own them.
            return None
        strategy = getattr(attn_metadata, "large_head_strategy", "")
        if strategy == LARGE_HEAD_STRATEGY_FA4 and fa4_available():
            return LARGE_HEAD_STRATEGY_FA4
        if in_full_cudagraph_mode(self.vllm_config):
            # FULL captures refresh the FA4 buffers in the metadata builder, so a
            # step that was not attached to them must stay on PagedAttention.
            return LARGE_HEAD_STRATEGY_PA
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
        if query_lens and max(query_lens) <= 1:
            # Decode steps keep one query per request (padded rows carry a
            # zero-length query). Keep context_lens on the host like the stock
            # PA path and the expanded PA view: PagedAttention does not need a
            # device copy here. Rebuild it from ``seq_lens_list``, the step's
            # host mirror, so the values do not depend on when ``seq_lens`` /
            # ``seq_lens_cpu`` (which the speculator updates in place) was last
            # written.
            return metadata.block_tables, torch.tensor(metadata.seq_lens_list, dtype=torch.int32)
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

    def _fa4_qo_views(
        self, query: torch.Tensor, output: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """FA4 takes (total_q, num_heads, head_dim); vLLM passes packed 2-D."""
        q = query.view(-1, self.num_heads, self.head_size)
        out = None if output is None else output.view(-1, self.num_heads, self.head_size)
        return q, out

    def forward_paged_attention(
        self,
        query: torch.Tensor,
        attn_metadata: AscendMetadata,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        metadata = cast(AscendLargeHeadMetadata, attn_metadata)
        strategy = self._strategy(metadata)
        if strategy == LARGE_HEAD_STRATEGY_FA4:
            if metadata.fa4_static_view:
                return self.full_graph_fa4(query, metadata, output)
            return self.eager_fa4(query, metadata, output)
        if strategy == LARGE_HEAD_STRATEGY_PA:
            # The graph capture warm-up runs with capturing=False while the
            # metadata is still bound to the captured PA task; b1_pa_graph marks
            # those steps so they register the task instead of running eagerly.
            if _EXTRA_CTX.capturing or metadata.b1_pa_graph:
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
            if metadata.fa4_static_view:
                return self.full_graph_fa4(query, metadata, output)
            return self.eager_fa4(query, metadata, output)
        if strategy == LARGE_HEAD_STRATEGY_PA:
            if _EXTRA_CTX.capturing or metadata.b1_pa_graph:
                # MTP capture metadata is not labeled SpecDecoding, so the PA
                # gate in forward_impl cannot route here; hook in before the
                # base FIA capture, which rejects head_dim=512. The warm-up
                # pass runs with capturing=False, so b1_pa_graph keeps it on
                # the capture-time PA task as well.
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

    def full_graph_fa4(
        self,
        query: torch.Tensor,
        attn_metadata: AscendLargeHeadMetadata,
        output: torch.Tensor | None = None,
    ):
        """Capture the large-head group through flash-attention-npu v4.

        The per-token ``page_table``/``seqused_k`` buffers are the ones the
        metadata builder refreshed for this step, so the captured launch reads
        the step's values through the same addresses at replay. No graph task is
        registered: the kernel cannot take new pointers from a task update, and
        refreshing the buffers is what rebinds the step.
        """
        block_table, seqused_k, cu_seqlens_q = _fa4_graph_tensors(attn_metadata, self._layer_name)
        key_cache, value_cache = self._fa4_kv_caches()
        query_view, out_view = self._fa4_qo_views(query, output)
        fa4_varlen_paged_attention(
            query=query_view,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            seqused_k=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=attn_metadata.fa4_max_qlen,
            max_seqlen_k=attn_metadata.fa4_max_seqlen_k,
            out=out_view,
            softmax_scale=self.scale,
            causal=True,
        )
        return output

    def eager_fa4(
        self,
        query: torch.Tensor,
        attn_metadata: AscendLargeHeadMetadata,
        output: torch.Tensor | None = None,
    ):
        """Uncaptured FA4 step: bind the dynamic lengths from host metadata."""
        block_table = attn_metadata.fa4_block_table
        cu_seqlens_q = attn_metadata.fa4_cu_seqlens_q
        if block_table is None or cu_seqlens_q is None:
            raise RuntimeError(
                "The large-head FA4 strategy needs fa4_block_table/fa4_cu_seqlens_q, but the "
                f"metadata of layer {self._layer_name!r} is incomplete."
            )
        # One metadata object is shared by every layer in the attention group, so
        # build the device copy once per step instead of per layer. ``seq_lens_cpu``
        # is the host mirror that the draft speculator refreshes in place (and it
        # is aliased by ``seq_lens`` on builder-created metadata); slice it to the
        # query rows so padded block-table rows stay excluded.
        num_rows = len(attn_metadata.seq_lens_list)
        seqused_k = attn_metadata.fa4_eager_seqused_k
        if seqused_k is None:
            seq_lens_cpu = attn_metadata.seq_lens_cpu
            if seq_lens_cpu is not None and seq_lens_cpu.shape[0] >= num_rows:
                seqused_k = seq_lens_cpu[:num_rows].to(device=query.device, dtype=torch.int32)
            else:
                seqused_k = torch.tensor(attn_metadata.seq_lens_list, dtype=torch.int32, device=query.device)
            attn_metadata.fa4_eager_seqused_k = seqused_k
        key_cache, value_cache = self._fa4_kv_caches()
        query_view, out_view = self._fa4_qo_views(query, output)
        fa4_varlen_paged_attention(
            query=query_view,
            key_cache=key_cache,
            value_cache=value_cache,
            block_table=block_table,
            seqused_k=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=attn_metadata.fa4_max_qlen,
            max_seqlen_k=max(attn_metadata.seq_lens_list, default=0),
            out=out_view,
            softmax_scale=self.scale,
            causal=True,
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
    "large_head_decode_graph_params",
    "large_head_verify_graph_params",
]
