# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Physical draft widths, fixed backing buffers and width-specific draft graphs."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.dynamic_spec import physical_k_runtime_enabled, resolve_physical_k
from vllm_ascend.worker.v2.spec_decode.physical_k_profile import profiling_physical_k

# Runtime physical widths and persistent buffers.


def _dynamic_config(vllm_config: Any) -> dict[str, Any]:
    additional_config = getattr(vllm_config, "additional_config", None) or {}
    dynamic_config = additional_config.get("dynamic_spec_config", {})
    if not isinstance(dynamic_config, dict):
        return {}
    return dynamic_config


def configured_capture_k(vllm_config: Any, max_k: int) -> tuple[int, ...]:
    """Capture every physical K from the configured minimum through max K."""

    params = resolve_physical_k(_dynamic_config(vllm_config)) or {}
    min_k = max(1, min(int(params.get("min_k", 3)), max_k))
    return tuple(range(min_k, max_k + 1))


def query_width(sample_from_anchor: bool, draft_k: int) -> int:
    """Convert draft token K to the query rows emitted by DSpark/DFlash."""

    return draft_k if sample_from_anchor else draft_k + 1


def initialize_physical_k_buffers(speculator: Any) -> None:
    """Preallocate all width-dependent index buffers before graph capture.

    ``physical_k_scope`` is also entered from the FULL graph capture path.  A
    ``torch.arange(..., device=npu)`` created inside that scope is then created
    while an ACL graph is being captured.  The resulting host/device copy can
    outlive the capture allocator and has triggered an Ascend MTE DDR address
    error.  Build the small width-specific buffers once during speculator
    initialization and only swap stable tensor references at runtime.
    """

    if getattr(speculator, "_vllm_ascend_physical_k_buffers_initialized", False):
        return

    max_k = int(
        getattr(
            speculator,
            "_vllm_ascend_max_speculative_steps",
            speculator.num_speculative_steps,
        )
    )
    max_num_reqs = int(getattr(speculator, "max_num_reqs", 0))
    sample_col = getattr(speculator, "sample_col", None)
    anchor_idx = getattr(speculator, "_anchor_idx", None)
    sample_from_anchor = bool(getattr(speculator, "sample_from_anchor", False))

    sample_cols: dict[int, Any] = {}
    anchor_indices: dict[int, Any] = {}
    for active_k in range(1, max_k):
        if sample_col is not None:
            sample_cols[active_k] = torch.arange(
                active_k,
                dtype=sample_col.dtype,
                device=sample_col.device,
            ).repeat(max_num_reqs)
        if anchor_idx is not None:
            anchor_indices[active_k] = torch.arange(
                max_num_reqs,
                dtype=anchor_idx.dtype,
                device=anchor_idx.device,
            ) * query_width(sample_from_anchor, active_k)

    speculator._vllm_ascend_physical_k_sample_cols = sample_cols
    speculator._vllm_ascend_physical_k_anchor_indices = anchor_indices
    speculator._vllm_ascend_physical_k_buffers_initialized = True


def _uniform_runtime_k(input_batch: Any, max_k: int) -> int | None:
    counts = getattr(input_batch, "num_draft_tokens_per_req", None)
    if counts is None:
        return None
    if hasattr(counts, "detach"):
        counts = counts.detach().cpu().tolist()
    elif hasattr(counts, "tolist"):
        counts = counts.tolist()
    counts = [int(value) for value in counts]
    if not counts or max(counts, default=0) <= 0:
        return None
    if len(set(counts)) != 1:
        # The current NPU input kernel has one query width per request block.
        # A mixed batch is therefore kept on the fixed-width safe path.
        return None
    return max(1, min(counts[0], max_k))


@contextmanager
def physical_k_scope(
    speculator: Any,
    input_batch: Any | None = None,
    *,
    draft_k: int | None = None,
) -> Iterator[int]:
    """Temporarily expose a smaller K to the upstream DFlash/DSpark code.

    The upstream implementation reads ``num_speculative_steps`` and
    ``num_query_per_req`` as runtime attributes in its input kernel, sampler,
    and graph dispatch path.  Updating those attributes together keeps all
    three paths consistent without changing the vLLM checkout.
    """

    max_k = int(
        getattr(
            speculator,
            "_vllm_ascend_max_speculative_steps",
            speculator.num_speculative_steps,
        )
    )
    if not physical_k_runtime_enabled(getattr(speculator, "vllm_config", None)):
        speculator._vllm_ascend_last_runtime_k = max_k
        yield max_k
        return
    sample_from_anchor = bool(getattr(speculator, "sample_from_anchor", False))
    active_k = draft_k
    if active_k is None:
        active_k = profiling_physical_k()
    if active_k is None and input_batch is not None:
        # ``num_draft_tokens_per_req`` describes drafts being verified in the
        # current target pass.  The scheduler output's physical K describes
        # how many new drafts the drafter must create for the next pass; V2
        # publishes that value on the input batch explicitly.
        active_k = getattr(input_batch, "_vllm_ascend_physical_draft_k", None)
        if active_k is None:
            active_k = _uniform_runtime_k(input_batch, max_k)
    if active_k is None or active_k >= max_k:
        speculator._vllm_ascend_last_runtime_k = max_k
        if input_batch is not None:
            input_batch._vllm_ascend_produced_confidence_k = max_k
        yield max_k
        return

    active_k = max(1, min(int(active_k), max_k))
    initialize_physical_k_buffers(speculator)
    old_steps = speculator.num_speculative_steps
    old_query_width = speculator.num_query_per_req
    old_sample_col = getattr(speculator, "sample_col", None)
    old_anchor_idx = getattr(speculator, "_anchor_idx", None)
    old_confidence_probs = getattr(speculator, "draft_token_confidence_probs", None)
    try:
        speculator.num_speculative_steps = active_k
        speculator.num_query_per_req = query_width(sample_from_anchor, active_k)
        if old_sample_col is not None:
            speculator.sample_col = speculator._vllm_ascend_physical_k_sample_cols[active_k]
        if old_confidence_probs is not None and old_confidence_probs.ndim >= 2:
            # DSpark's upstream confidence-head path assigns the freshly
            # computed [num_reqs, K] result to the request buffer.  Keep the
            # backing allocation at max-K for record_confidences(), but expose
            # an active-width view while the physical-K scope is running.
            speculator.draft_token_confidence_probs = old_confidence_probs[:, :active_k]
        if old_anchor_idx is not None:
            speculator._anchor_idx = speculator._vllm_ascend_physical_k_anchor_indices[active_k]
        speculator._vllm_ascend_active_speculative_steps = active_k
        speculator._vllm_ascend_last_runtime_k = active_k
        if input_batch is not None:
            input_batch._vllm_ascend_produced_confidence_k = active_k
        yield active_k
    finally:
        speculator.num_speculative_steps = old_steps
        speculator.num_query_per_req = old_query_width
        if old_sample_col is not None:
            speculator.sample_col = old_sample_col
        if old_confidence_probs is not None:
            speculator.draft_token_confidence_probs = old_confidence_probs
        if old_anchor_idx is not None:
            speculator._anchor_idx = old_anchor_idx
        speculator._vllm_ascend_active_speculative_steps = max_k


def _request_count(key: slice, maximum: int) -> int:
    if not isinstance(key, slice) or key.start not in (None, 0) or key.step not in (None, 1):
        raise TypeError("unsupported request buffer index")
    count = maximum if key.stop is None else key.stop
    if not isinstance(count, int) or not 0 <= count <= maximum:
        raise IndexError("request count outside buffer")
    return count


class IndexedDraftTokenBuffer:
    """One device write per column, independent of the request count.

    Construct before graph capture against the full contiguous backing tensor.
    Indices and flat storage views are persistent across capture and replay.
    """

    def __init__(self, buffer: torch.Tensor):
        if buffer.ndim != 2 or not buffer.is_contiguous():
            raise ValueError("draft token backing buffer must be contiguous and 2-D")
        self._buffer = buffer
        self._flat = buffer.view(-1)
        rows = torch.arange(buffer.shape[0], device=buffer.device, dtype=torch.int64) * buffer.shape[1]
        self._columns = tuple(rows + col for col in range(buffer.shape[1]))

    def __setitem__(self, key, value) -> None:
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("unsupported draft token buffer index")
        reqs, col = key
        count = _request_count(reqs, self._buffer.shape[0])
        if not isinstance(col, int) or not 0 <= col < self._buffer.shape[1]:
            raise IndexError("draft column outside buffer")
        self._flat.index_copy_(0, self._columns[col][:count], value.reshape(count).to(self._buffer.dtype))


class IndexedConfidenceBuffer:
    """Write an active prefix without flattening a noncontiguous narrow view."""

    def __init__(self, buffer: torch.Tensor, active_k: int):
        if buffer.ndim != 2 or not buffer.is_contiguous():
            raise ValueError("confidence backing buffer must be contiguous and 2-D")
        if not 1 <= active_k <= buffer.shape[1]:
            raise ValueError("active K outside confidence buffer")
        self._buffer = buffer
        self._active_k = active_k
        self._flat = buffer.view(-1)
        rows = torch.arange(buffer.shape[0], device=buffer.device, dtype=torch.int64) * buffer.shape[1]
        cols = torch.arange(active_k, device=buffer.device, dtype=torch.int64)
        self._indices = (rows[:, None] + cols).flatten()

    @property
    def ndim(self) -> int:
        return 2

    @property
    def shape(self):
        return (self._buffer.shape[0], self._active_k)

    def __setitem__(self, key, value) -> None:
        count = _request_count(key, self._buffer.shape[0]) * self._active_k
        self._flat.index_copy_(0, self._indices[:count], value.reshape(count).to(self._buffer.dtype))


class PhysicalKProposerMixin:
    """Apply the selected width around the complete native proposal, including attention setup."""

    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self._vllm_ascend_max_speculative_steps = self.num_speculative_steps
        initialize_physical_k_buffers(self)

    def propose(self, input_batch, *args, **kwargs):
        with physical_k_scope(self, input_batch):
            return super().propose(input_batch, *args, **kwargs)


class PhysicalKDSparkMixin(PhysicalKProposerMixin):
    """Adapt storage only; both confidence and sampling execute upstream."""

    def __init__(self, vllm_config, device):
        super().__init__(vllm_config, device)
        self._physical_token_buffer = IndexedDraftTokenBuffer(self.draft_tokens)
        confidence = getattr(self, "draft_token_confidence_probs", None)
        self._physical_confidence_buffers = (
            {k: IndexedConfidenceBuffer(confidence, k) for k in range(1, self.num_speculative_steps)}
            if confidence is not None
            else {}
        )

    def _sample_sequential(self, num_reqs: int, head_hidden: torch.Tensor) -> None:
        """Keep DSpark confidence writes compatible with active physical K.

        Upstream DSpark assigns the confidence result to the whole fixed-width
        request buffer.  During V2 graph capture the physical-K scope exposes a
        smaller ``num_speculative_steps``, so the result has shape ``[B, K]``
        while the buffer is still ``[B, max_K]``.  A narrow view preserves the
        fixed backing allocation and makes both the dense and top-k sampling
        paths shape-safe; the full view is restored before the caller records
        confidences for the next scheduler step.
        """
        active_k = int(self.num_speculative_steps)
        max_k = int(getattr(self, "_vllm_ascend_max_speculative_steps", active_k))
        if active_k >= max_k:
            # Keep the fixed-K path unchanged; the indexed adapter is only
            # needed by a smaller physical-K graph.
            super()._sample_sequential(num_reqs, head_hidden)
            return

        confidence_probs = getattr(self, "draft_token_confidence_probs", None)
        old_draft_tokens = self.draft_tokens
        # The dense Markov sampler takes a tensor of [requests, active_k].
        # Top-k sampling still assigns individual columns through the adapter.
        self.draft_tokens = old_draft_tokens[:, :active_k] if self._draft_topk is None else self._physical_token_buffer
        if confidence_probs is not None and confidence_probs.ndim >= 2:
            self.draft_token_confidence_probs = self._physical_confidence_buffers[active_k]
        try:
            super()._sample_sequential(num_reqs, head_hidden)
        finally:
            self.draft_tokens = old_draft_tokens
            if confidence_probs is not None and confidence_probs.ndim >= 2:
                self.draft_token_confidence_probs = confidence_probs


class _DFlashDraftRows:
    """Handle the native whole-row assignment against a wider backing buffer."""

    def __init__(self, buffer: torch.Tensor):
        self.buffer = buffer

    def __setitem__(self, requests: slice, tokens: torch.Tensor) -> None:
        # ACL graph capture needs contiguous row copies for a narrow prefix.
        rows = self.buffer[requests]
        for idx in range(tokens.shape[0]):
            rows[idx, : tokens.shape[1]].copy_(tokens[idx])


class PhysicalKDFlashMixin(PhysicalKProposerMixin):
    def _generate_draft(self, *args, **kwargs):
        buffer = self.draft_tokens
        if self.num_speculative_steps == buffer.shape[1]:
            return super()._generate_draft(*args, **kwargs)
        self.draft_tokens = _DFlashDraftRows(buffer)
        try:
            return super()._generate_draft(*args, **kwargs)
        finally:
            self.draft_tokens = buffer


# Width-specific draft graph descriptors and capture scopes.


def _sample_from_anchor(self) -> bool:
    speculative_config = self.vllm_config.speculative_config
    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    hf_config = getattr(draft_model_config, "hf_config", None)
    if getattr(speculative_config, "use_dspark", lambda: False)():
        return bool(getattr(hf_config, "sample_from_anchor", True))
    return False


def extend_capture_descriptors(self) -> None:
    """Capture one FULL descriptor for each configured physical K.

    The upstream manager only expands capture widths for its native
    dynamic-spec configuration.  Ascend's hardware-aware policy is an
    independent scheduler path, so add the same descriptor matrix here.
    If a width is not captured, normal dispatch falls back to eager mode;
    it never reuses a graph with a different query width.
    """

    decode_mode = self.cudagraph_mode.decode_mode()
    if decode_mode == CUDAGraphMode.NONE:
        return
    capture_sizes = sorted(
        self.compilation_config.cudagraph_capture_sizes
        or {desc.num_tokens for desc in self._capture_descs.get(decode_mode, ())}
    )
    if not capture_sizes:
        return

    speculative_config = self.vllm_config.speculative_config
    max_k = int(getattr(speculative_config, "num_speculative_tokens", 0))
    if max_k <= 0:
        return
    sample_from_anchor = _sample_from_anchor(self)
    max_capture_size = self.compilation_config.max_cudagraph_capture_size or (1 << 60)
    decode_limit = getattr(self.compilation_config, "max_decode_cudagraph_capture_tokens", None)
    if decode_limit:
        max_capture_size = min(max_capture_size, decode_limit)
    max_decode_tokens = self.max_num_reqs * self.decode_query_len

    capture_descs = self._capture_descs.setdefault(decode_mode, [])
    # Physical-K profiling prices power-of-two request buckets. Target token
    # capture sizes alone can pad those draft batches substantially (for
    # example, batch32/K5 needs160 queries but may otherwise replay225).
    # Add exact draft shapes without changing target capture or AV curves.
    request_buckets = {self.max_num_reqs} if self.max_num_reqs > 0 else set()
    bucket = 1
    while bucket <= self.max_num_reqs:
        request_buckets.add(bucket)
        bucket *= 2
    for draft_k in configured_capture_k(self.vllm_config, max_k):
        width = query_width(sample_from_anchor, draft_k)
        rounded_sizes = {((tokens + width - 1) // width) * width for tokens in capture_sizes}
        rounded_sizes.update(requests * width for requests in request_buckets)
        for rounded_tokens in sorted(rounded_sizes):
            num_reqs = rounded_tokens // width
            if rounded_tokens > max_decode_tokens or rounded_tokens > max_capture_size or num_reqs > self.max_num_reqs:
                continue
            for num_active_loras in self.lora_capture_cases:
                desc = BatchExecutionDescriptor(
                    cg_mode=decode_mode,
                    num_tokens=rounded_tokens,
                    num_reqs=num_reqs,
                    uniform_token_count=width,
                    num_active_loras=num_active_loras,
                )
                if desc not in capture_descs:
                    capture_descs.append(desc)
                self._candidates.setdefault((rounded_tokens, num_active_loras), []).append(desc)
                for token_count in range(0, rounded_tokens + 1):
                    self._candidates.setdefault((token_count, num_active_loras), []).append(desc)

    capture_descs.sort(key=lambda item: item.num_tokens, reverse=True)

    # Ascend's FIA graph-parameter table is keyed by ``num_tokens`` only.
    # Keeping two FULL graphs with the same token count but different
    # physical K would make them share one workspace/event/parameter bucket
    # (for example, N=16 with K=1, 2 and 4), which can feed a workspace
    # captured for one query width to another kernel.  That combination
    # fails asynchronously in the FIA MTE with an invalid DDR address.
    # Keep the widest graph for each token count; narrower K values remain
    # valid dynamic decisions and dispatch eagerly when no width-matching
    # graph exists.
    widest_by_tokens: dict[int, BatchExecutionDescriptor] = {}
    for desc in capture_descs:
        current = widest_by_tokens.get(desc.num_tokens)
        if current is None or (desc.uniform_token_count or 0) > (current.uniform_token_count or 0):
            widest_by_tokens[desc.num_tokens] = desc
    kept_descs = set(widest_by_tokens.values())
    capture_descs[:] = sorted(
        kept_descs,
        key=lambda item: item.num_tokens,
        reverse=True,
    )
    # Newer vLLM dispatches uniform decode through a separate request-count
    # table before consulting token-keyed candidates. Rebuild that table
    # from the retained graphs so it cannot select a discarded descriptor.
    if hasattr(self, "_decode_descs"):
        self._decode_descs.clear()
        for desc in sorted(kept_descs, key=lambda item: item.num_tokens):
            if desc.uniform_token_count is None:
                continue
            key = (desc.uniform_token_count, desc.num_active_loras, desc.num_ubatches)
            table = self._decode_descs.setdefault(key, [])
            table.extend([desc] * (desc.num_reqs + 1 - len(table)))
    for candidates in self._candidates.values():
        candidates[:] = list(
            dict.fromkeys(desc for desc in candidates if desc.cg_mode != decode_mode or desc in kept_descs)
        )
    mode_order = (CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE, CUDAGraphMode.NONE)
    for key, candidates in self._candidates.items():
        unique = list(dict.fromkeys(candidates))
        # Native dispatch takes the first compatible descriptor. Extensions
        # must retain FULL-before-PIECEWISE priority while letting smaller
        # newly captured graphs precede larger pre-existing padding buckets.
        unique.sort(key=lambda desc: (mode_order.index(desc.cg_mode), desc.num_tokens))
        candidates[:] = unique


@contextmanager
def physical_k_capture_scope(self, forward_fn: Callable):
    """Keep metadata preparation and forward on the same K, restoring on error."""
    if not self._v2_varlen_physical_k:
        yield forward_fn
        return

    import vllm.v1.worker.gpu.spec_decode.dflash.cudagraph as dflash_graph

    original_prepare = dflash_graph._prepare_dflash_inputs_to_capture
    sample_from_anchor = _sample_from_anchor(self)

    def width_scope(width):
        return physical_k_scope(self.speculator, draft_k=width if sample_from_anchor else width - 1)

    def prepare_inputs_with_runtime_width(num_reqs, num_tokens, *args, **kwargs):
        width = num_tokens // num_reqs
        with width_scope(width):
            attn_state = original_prepare(num_reqs, num_tokens, *args, **kwargs)
        # Include graph padding requests in the cumulative lengths used by FIA.
        if attn_state.attn_metadata is not None:
            query_lens = [(idx + 1) * width for idx in range(num_reqs)]
            for metadata in attn_state.attn_metadata.values():
                metadata.actual_seq_lengths_q = query_lens
        return attn_state

    def forward_with_runtime_width(num_reqs, num_tokens, *args, **kwargs):
        if num_reqs <= 0:
            return forward_fn(num_reqs, num_tokens, *args, **kwargs)
        with width_scope(num_tokens // num_reqs):
            return forward_fn(num_reqs, num_tokens, *args, **kwargs)

    # Upstream prepares attention metadata before invoking the draft forward.
    # Both calls must see the width of the same capture descriptor.
    try:
        dflash_graph._prepare_dflash_inputs_to_capture = prepare_inputs_with_runtime_width
        yield forward_with_runtime_width
    finally:
        dflash_graph._prepare_dflash_inputs_to_capture = original_prepare
