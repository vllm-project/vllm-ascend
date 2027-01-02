# SPDX-License-Identifier: Apache-2.0
"""Request dispatch for Qwen4Exp: Union GBSA prefill and standard GBSA decode."""

from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm_ascend.ops import gbsa

from .gbsa import qsa_gbsa_attention
from .gbsa_union import UnionScales, _build_union_gbsa_kwargs, qsa_union_gbsa_attention, qsa_union_gbsa_attention_batch


@dataclass(frozen=True)
class QSARequest:
    request_index: int
    query_start: int
    query_end: int
    is_prefill: bool


@dataclass(frozen=True)
class QSAUnionBatch:
    query_start: int
    query_end: int
    query_starts: tuple[int, ...]
    request_indices: tuple[int, ...]


@dataclass(frozen=True)
class QSAUnionPreparedBatch:
    """Device metadata prepared once and shared by every QSA layer."""

    cu_q: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    cu_q_cpu: torch.Tensor
    seq_lens_cpu: torch.Tensor
    max_query_length: int
    fixed_q_length: int | None
    fixed_kv_length: int | None
    sparse_counts: torch.Tensor
    candidate_slots: int
    gbsa_metadata: torch.Tensor | None = None


@dataclass(frozen=True)
class QSARequestPlan:
    """Precomputed operator routing shared by every QSA layer in one step."""

    requests: tuple[QSARequest, ...]
    union_batches: tuple[QSAUnionBatch, ...]
    decode_spans: tuple[tuple[int, int], ...]
    prepared_union_batches: tuple[QSAUnionPreparedBatch, ...] = ()
    covered_rows: int = -1

    def __getitem__(self, index: int) -> QSARequest:
        return self.requests[index]

    def __iter__(self):
        return iter(self.requests)

    def __len__(self) -> int:
        return len(self.requests)


def build_qsa_request_plan(
    query_start_loc_cpu: torch.Tensor,
    num_actual_tokens: int,
    is_prefilling_cpu: torch.Tensor,
) -> QSARequestPlan:
    """Classify mixed-batch rows once for reuse by every QSA layer."""
    if any(t.device.type != "cpu" for t in (query_start_loc_cpu, is_prefilling_cpu)):
        raise ValueError("QSA dispatch requires scheduler CPU metadata")
    starts = query_start_loc_cpu.tolist()
    phases = is_prefilling_cpu.tolist()
    if len(phases) < len(starts) - 1:
        raise ValueError("QSA phase metadata must cover every request")
    requests: list[QSARequest] = []
    for request_index, (start, end) in enumerate(zip(starts, starts[1:])):
        start = min(max(start, 0), num_actual_tokens)
        end = min(max(end, start), num_actual_tokens)
        if end > start:
            requests.append(QSARequest(request_index, start, end, bool(phases[request_index])))
    requests_tuple = tuple(requests)
    union_requests: list[list[QSARequest]] = []
    decode_spans: list[tuple[int, int]] = []
    for request in requests_tuple:
        start = request.query_start
        if request.is_prefill:
            if union_requests and union_requests[-1][-1].query_end == start:
                union_requests[-1].append(request)
            else:
                union_requests.append([request])
        elif decode_spans and decode_spans[-1][1] == start:
            decode_spans[-1] = (decode_spans[-1][0], request.query_end)
        else:
            decode_spans.append((start, request.query_end))
    union_batches = tuple(
        QSAUnionBatch(
            batch[0].query_start,
            batch[-1].query_end,
            (0,) + tuple(request.query_end - batch[0].query_start for request in batch),
            tuple(request.request_index for request in batch),
        )
        for batch in union_requests
    )
    # Establish once on scheduler CPU metadata whether every live row is
    # dispatched exactly once. Unknown/manual plans retain zero initialization.
    covered = 0
    for request in requests_tuple:
        if request.query_start != covered:
            covered = -1
            break
        covered = request.query_end
    return QSARequestPlan(requests_tuple, union_batches, tuple(decode_spans), covered_rows=covered)


_UNION_STAGING_RING_SLOTS = 4


class UnionStagingRingBuffer:
    """Pinned host ring buffer for non-blocking QSA Union H2D staging."""

    def __init__(self, num_slots: int = _UNION_STAGING_RING_SLOTS) -> None:
        self._num_slots = max(1, int(num_slots))
        self._slots: list[torch.Tensor | None] = [None] * self._num_slots
        self._events: list[Any] = [None] * self._num_slots
        self._pending: list[bool] = [False] * self._num_slots
        self._cursor = 0
        self._last_slot: int | None = None

    def ensure_capacity(self, num_batches: int) -> None:
        """Grow ring capacity to at least num_batches without resetting the cursor.

        Preserving the monotonic cursor across steps avoids immediately
        overwriting step t's slot 0 during step t+1 while its async H2D DMA
        may still be in flight.
        """
        if num_batches > self._num_slots:
            extra = num_batches - self._num_slots
            self._slots.extend([None] * extra)
            self._events.extend([None] * extra)
            self._pending.extend([False] * extra)
            self._num_slots = num_batches

    @staticmethod
    def _is_stream_capturing(device: torch.device) -> bool:
        if device.type == "npu" and hasattr(torch, "npu"):
            fn = getattr(torch.npu, "is_current_stream_capturing", None)
            return bool(fn()) if fn is not None else False
        return False

    @staticmethod
    def _create_event(device: torch.device) -> Any:
        if device.type == "npu" and hasattr(torch, "npu"):
            event_cls = getattr(torch.npu, "Event", None)
            if event_cls is not None:
                try:
                    return event_cls()
                except (RuntimeError, AttributeError):
                    return None
        return None

    @staticmethod
    def _current_stream(device: torch.device) -> Any:
        if device.type == "npu" and hasattr(torch, "npu"):
            fn = getattr(torch.npu, "current_stream", None)
            if fn is not None:
                try:
                    return fn()
                except (RuntimeError, AttributeError):
                    return None
        return None

    def acquire(self, words: int, device: torch.device) -> torch.Tensor:
        if device.type != "npu":
            self._last_slot = None
            return torch.empty(words, dtype=torch.int32, device="cpu")
        slot_idx = self._cursor
        self._cursor = (slot_idx + 1) % self._num_slots
        self._last_slot = slot_idx
        if not self._is_stream_capturing(device) and self._pending[slot_idx]:
            event = self._events[slot_idx]
            if event is not None:
                event.synchronize()
            self._pending[slot_idx] = False
        buf = self._slots[slot_idx]
        if buf is None or buf.numel() < words:
            buf = torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=True)
            self._slots[slot_idx] = buf
        return buf[:words]

    def prepare_async_copy(self, device: torch.device) -> bool:
        """Acquire the per-slot NPU event before enqueueing an async H2D copy.

        Returns True when a non-blocking H2D copy is safe (either stream capture
        is active or a per-slot completion event is ready), and False when event
        creation fails outside capture so callers fall back to a blocking copy.
        """
        slot_idx = self._last_slot
        if slot_idx is None or device.type != "npu":
            return False
        if self._is_stream_capturing(device):
            return True
        event = self._events[slot_idx]
        if event is None:
            event = self._create_event(device)
            if event is None:
                return False
            self._events[slot_idx] = event
        return True

    def record(self, device: torch.device) -> None:
        """Record completion of the async H2D copy for the most recently acquired slot."""
        slot_idx = self._last_slot
        if slot_idx is None or device.type != "npu" or self._is_stream_capturing(device):
            return
        event = self._events[slot_idx]
        if event is None:
            event = self._create_event(device)
            if event is None:
                return
            self._events[slot_idx] = event
        stream = self._current_stream(device)
        try:
            if stream is not None:
                event.record(stream)
            else:
                event.record()
        except Exception:
            if stream is not None and hasattr(stream, "synchronize"):
                stream.synchronize()
            raise
        self._pending[slot_idx] = True


def _union_metadata_tensor(
    values: tuple[int, ...] | tuple[tuple[int, ...], ...], *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if device.type == "npu":
        host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True)
        return host.to(device=device, non_blocking=True)
    return torch.tensor(values, dtype=dtype, device=device)


def prepare_qsa_union_batches(
    request_plan: QSARequestPlan,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    candidate_slots: int,
    gbsa_metadata_config: tuple[int, int, int, str, gbsa.GBSAQuantMode] | None = None,
    seq_lens_cpu: torch.Tensor | None = None,
    staging_ring: UnionStagingRingBuffer | None = None,
) -> QSARequestPlan:
    """Materialize request-invariant Union metadata once per model step."""
    prepared: list[QSAUnionPreparedBatch] = []
    if staging_ring is not None:
        staging_ring.ensure_capacity(len(request_plan.union_batches))
    is_npu = seq_lens.device.type == "npu"
    for batch in request_plan.union_batches:
        cu_q_cpu = torch.tensor(batch.query_starts, dtype=torch.int64, device="cpu")
        request_indices = batch.request_indices
        first = request_indices[0]
        is_contiguous = request_indices == tuple(range(first, first + len(request_indices)))
        if is_contiguous:
            selected_lengths = seq_lens[first : first + len(request_indices)]
            selected_table = block_table[first : first + len(request_indices)]
        else:
            selected = _union_metadata_tensor(request_indices, dtype=torch.int64, device=seq_lens.device)
            selected_lengths = seq_lens.index_select(0, selected)
            selected_table = block_table.index_select(0, selected)
        use_cpu_lengths = (
            seq_lens_cpu is not None
            and seq_lens_cpu.device.type == "cpu"
            and (
                (is_contiguous and first + len(request_indices) <= seq_lens_cpu.shape[0])
                or (not is_contiguous and max(request_indices) < seq_lens_cpu.shape[0])
            )
        )
        if use_cpu_lengths:
            assert seq_lens_cpu is not None
            if is_contiguous:
                selected_lengths_cpu = seq_lens_cpu[first : first + len(request_indices)].to(dtype=torch.int32)
            else:
                selected_lengths_cpu = seq_lens_cpu.index_select(
                    0, torch.tensor(request_indices, dtype=torch.int64, device="cpu")
                ).to(dtype=torch.int32)
        else:
            selected_lengths_cpu = selected_lengths.to(device="cpu", dtype=torch.int32)
        if len(request_indices) == 1:
            max_query_length = batch.query_end - batch.query_start
            fixed_q_length = max_query_length
            fixed_kv_length = int(selected_lengths_cpu[0])
            if gbsa_metadata_config is not None:
                groups = (max_query_length + 7) // 8
                max_kv_length = fixed_kv_length
        else:
            q_lengths = cu_q_cpu.diff().tolist()
            kv_lengths = selected_lengths_cpu.tolist()
            max_query_length = max(q_lengths)
            fixed_q_length = q_lengths[0] if len(set(q_lengths)) == 1 else None
            fixed_kv_length = kv_lengths[0] if len(set(kv_lengths)) == 1 else None
            if gbsa_metadata_config is not None:
                groups = sum((width + 7) // 8 for width in q_lengths)
                max_kv_length = max(kv_lengths)
        # Share the existing boundaries transfer. Keep both NPU views aligned.
        num_rows = batch.query_end - batch.query_start
        boundary_words = cu_q_cpu.numel() * 2
        count_offset = ((boundary_words + 127) // 128) * 128
        cap_start = count_offset + num_rows
        if gbsa_metadata_config is not None:
            qh, kh, dim, layout, quant_mode = gbsa_metadata_config
            capacity = min(8 * (candidate_slots + 1), max(1, (max_kv_length + 3) // 4))
            cap_start = ((cap_start + 127) // 128) * 128
            words = cap_start + groups * kh
        else:
            words = cap_start
        if staging_ring is not None:
            staging = staging_ring.acquire(words, seq_lens.device)
            use_non_blocking = is_npu and staging_ring.prepare_async_copy(seq_lens.device)
        elif is_npu:
            staging = torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=True)
            use_non_blocking = True
        else:
            staging = torch.empty(words, dtype=torch.int32, device="cpu")
            use_non_blocking = False
        if gbsa_metadata_config is not None:
            staging[cap_start:].zero_()
        staging[:boundary_words].view(torch.int64).copy_(cu_q_cpu)
        staging[boundary_words:count_offset].zero_()
        staging[count_offset:cap_start].fill_(candidate_slots)
        packed = staging.to(device=seq_lens.device, non_blocking=use_non_blocking)
        if staging_ring is not None and use_non_blocking:
            staging_ring.record(seq_lens.device)
        cu_q = packed[:boundary_words].view(torch.int64)
        sparse_counts = packed[count_offset : count_offset + num_rows].view(1, num_rows)
        metadata = None
        if gbsa_metadata_config is not None:
            # Union schedules query groups with zero placeholder counts. Each layer supplies its actual counts to GBSA.
            capacity_idx = torch.empty((kh, groups, capacity), dtype=torch.int32, device=seq_lens.device)
            metadata = gbsa.generic_block_sparse_attention_metadata(
                capacity_idx,
                packed[cap_start:].view(kh, groups),
                qh,
                kh,
                dim,
                [8, 4],
                max_seqlen_q=max_query_length,
                max_seqlen_kv=selected_table.shape[1] * 128,
                **_build_union_gbsa_kwargs(cu_q, selected_lengths, layout, quant_mode),
            )
        prepared.append(
            QSAUnionPreparedBatch(
                sparse_counts=sparse_counts,
                candidate_slots=candidate_slots,
                gbsa_metadata=metadata,
                fixed_q_length=fixed_q_length,
                fixed_kv_length=fixed_kv_length,
                cu_q_cpu=cu_q_cpu,
                seq_lens_cpu=selected_lengths_cpu,
                cu_q=cu_q,
                seq_lens=selected_lengths,
                block_table=selected_table,
                max_query_length=max_query_length,
            )
        )
    return replace(request_plan, prepared_union_batches=tuple(prepared))


def dispatch_qsa_attention(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    request_plan: QSARequestPlan | None,
    *,
    scales: UnionScales | None = None,
    allow_separate_result: bool = False,
) -> torch.Tensor:
    # None is the decode-only metadata sentinel, including graph capture.
    # Device KV
    # lengths, positions and page tables may change between graph replays.
    if request_plan is None:
        return qsa_gbsa_attention(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            output,
        )

    single_full_union = (
        allow_separate_result
        and len(request_plan.union_batches) == 1
        and not request_plan.decode_spans
        and request_plan.covered_rows == output.shape[0]
    )
    extra_union_kwargs: dict[str, Any] = {"allow_separate_result": True} if single_full_union else {}
    result = output
    for batch_index, batch in enumerate(request_plan.union_batches):
        rows = slice(batch.query_start, batch.query_end)
        prepared = request_plan.prepared_union_batches[batch_index]
        if len(batch.request_indices) == 1:
            batch_out = qsa_union_gbsa_attention(
                query[rows],
                key_cache,
                value_cache,
                compact_indices[rows],
                block_table,
                token_to_req[rows],
                logical_positions[rows],
                seq_lens,
                output[rows],
                request_index=batch.request_indices[0],
                prepared=prepared,
                scales=scales,
                **extra_union_kwargs,
            )
        else:
            batch_out = qsa_union_gbsa_attention_batch(
                query[rows],
                key_cache,
                value_cache,
                compact_indices[rows],
                block_table,
                token_to_req[rows],
                logical_positions[rows],
                seq_lens,
                output[rows],
                query_starts=batch.query_starts,
                request_indices=batch.request_indices,
                prepared=prepared,
                scales=scales,
                **extra_union_kwargs,
            )
        if single_full_union:
            result = batch_out
    for start, end in request_plan.decode_spans:
        rows = slice(start, end)
        decode_query = query[rows]
        decode_scales = {}
        if scales is not None:
            decode_scales = dict(k_scale=scales.k, v_scale=scales.v, p_scale=scales.p)
            if scales.p is None:
                decode_query, decode_scales["q_scale"] = scales.prepare_query(decode_query)
        qsa_gbsa_attention(
            decode_query,
            key_cache,
            value_cache,
            compact_indices[rows],
            block_table,
            token_to_req[rows],
            logical_positions[rows],
            seq_lens,
            output[rows],
            **decode_scales,
        )
    return result
