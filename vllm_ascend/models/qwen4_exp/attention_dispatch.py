# SPDX-License-Identifier: Apache-2.0
"""Request dispatch for Qwen4Exp: Union GBSA prefill and standard GBSA decode."""

from dataclasses import dataclass, replace

import torch

from .gbsa import qsa_gbsa_attention
from .gbsa_union import qsa_union_gbsa_attention, qsa_union_gbsa_attention_batch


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

    visible_lengths: torch.Tensor
    cu_q: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    cu_q_cpu: torch.Tensor
    seq_lens_cpu: torch.Tensor
    group_row_map: torch.Tensor | None
    max_query_length: int
    fixed_q_length: int | None
    fixed_kv_length: int | None
    sparse_counts: torch.Tensor | None = None
    scan_width: int | None = None


@dataclass(frozen=True)
class QSARequestPlan:
    """Precomputed operator routing shared by every QSA layer in one step."""

    requests: tuple[QSARequest, ...]
    union_batches: tuple[QSAUnionBatch, ...]
    decode_spans: tuple[tuple[int, int], ...]
    prepared_union_batches: tuple[QSAUnionPreparedBatch, ...] = ()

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
    return QSARequestPlan(requests_tuple, union_batches, tuple(decode_spans))


def build_qsa_union_group_row_map(query_starts: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    """Map padded Union lanes to batch-local rows without crossing requests."""
    if len(query_starts) < 2 or query_starts[0] != 0:
        raise ValueError("Packed query starts must begin at zero")
    groups: list[tuple[int, ...]] = []
    for start, end in zip(query_starts, query_starts[1:]):
        if end <= start:
            raise ValueError("Packed query starts must describe nonempty requests")
        for group_start in range(start, end, 8):
            groups.append(tuple(row if row < end else -1 for row in range(group_start, group_start + 8)))
    return tuple(groups)


def _union_metadata_tensor(
    values: tuple[int, ...] | tuple[tuple[int, ...], ...], *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    if device.type == "npu":
        host = torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True)
        return host.to(device=device, non_blocking=True)
    return torch.tensor(values, dtype=dtype, device=device)


def prepare_qsa_union_batches(
    request_plan: QSARequestPlan,
    visible_lengths: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    candidate_slots: int | None = None,
) -> QSARequestPlan:
    """Materialize request-invariant Union metadata once per model step."""
    prepared: list[QSAUnionPreparedBatch] = []
    for batch in request_plan.union_batches:
        cu_q_cpu = torch.tensor(batch.query_starts, dtype=torch.int64, device="cpu")
        request_indices = batch.request_indices
        first = request_indices[0]
        if request_indices == tuple(range(first, first + len(request_indices))):
            selected_lengths = seq_lens[first : first + len(request_indices)]
            selected_table = block_table[first : first + len(request_indices)]
        else:
            selected = _union_metadata_tensor(request_indices, dtype=torch.int64, device=seq_lens.device)
            selected_lengths = seq_lens.index_select(0, selected)
            selected_table = block_table.index_select(0, selected)
        # The public CANN API takes CPU lengths and infers bottom-right causal
        # positions. Check its inferred boundary once per batch, across all layers.
        seq_lens_cpu = selected_lengths.to(device="cpu", dtype=torch.int32)
        visible = visible_lengths[batch.query_start : batch.query_end]
        widths = cu_q_cpu.diff()
        initial = seq_lens_cpu - widths - cu_q_cpu[:-1] + 1
        inferred = (initial.repeat_interleave(widths) + torch.arange(visible.numel(), device="cpu")).clamp_min(0)
        group_row_map = None
        if not torch.equal(visible.cpu(), inferred):
            group_row_map = _union_metadata_tensor(
                build_qsa_union_group_row_map(batch.query_starts), dtype=torch.int32, device=visible.device
            )
        if len(request_indices) == 1:
            max_query_length = batch.query_end - batch.query_start
            fixed_q_length = max_query_length
            fixed_kv_length = int(seq_lens_cpu[0])
        else:
            q_lengths = widths.tolist()
            kv_lengths = seq_lens_cpu.tolist()
            max_query_length = max(q_lengths)
            fixed_q_length = q_lengths[0] if len(set(q_lengths)) == 1 else None
            fixed_kv_length = kv_lengths[0] if len(set(kv_lengths)) == 1 else None
        sparse_counts = None
        scan_width = None
        if candidate_slots is None:
            cu_q = cu_q_cpu.to(device=visible.device)
        else:
            # Share the existing boundaries transfer. Keep both NPU views aligned.
            scan_width = candidate_slots + int(group_row_map is not None)
            boundary_words = cu_q_cpu.numel() * 2
            count_offset = ((boundary_words + 127) // 128) * 128
            staging = torch.empty(count_offset + visible.numel(), dtype=torch.int32, device="cpu")
            staging[:boundary_words].view(torch.int64).copy_(cu_q_cpu)
            staging[boundary_words:count_offset].zero_()
            staging[count_offset:].fill_(scan_width)
            packed = staging.to(device=visible.device)
            cu_q = packed[:boundary_words].view(torch.int64)
            sparse_counts = packed[count_offset:].view(1, visible.numel())
        prepared.append(
            QSAUnionPreparedBatch(
                visible_lengths=visible,
                sparse_counts=sparse_counts,
                scan_width=scan_width,
                fixed_q_length=fixed_q_length,
                fixed_kv_length=fixed_kv_length,
                cu_q_cpu=cu_q_cpu,
                seq_lens_cpu=seq_lens_cpu,
                cu_q=cu_q,
                seq_lens=selected_lengths,
                block_table=selected_table,
                group_row_map=group_row_map,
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

    for batch_index, batch in enumerate(request_plan.union_batches):
        rows = slice(batch.query_start, batch.query_end)
        prepared = request_plan.prepared_union_batches[batch_index]
        if len(batch.request_indices) == 1:
            qsa_union_gbsa_attention(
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
            )
        else:
            qsa_union_gbsa_attention_batch(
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
            )
    for start, end in request_plan.decode_spans:
        rows = slice(start, end)
        qsa_gbsa_attention(
            query[rows],
            key_cache,
            value_cache,
            compact_indices[rows],
            block_table,
            token_to_req[rows],
            logical_positions[rows],
            seq_lens,
            output[rows],
        )
    return output
