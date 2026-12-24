# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Adapt MRV2 GDN metadata and strided Mamba pages to LeapQuant."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from vllm_ascend.ops import gdn_ascendc
from vllm_ascend.ops.gdn_leapquant_state import WINDOW, GDNPageLayout
from vllm_ascend.ops.triton.mamba.gdn_leapquant_restore import restore_prefill

# Amortize event and stream switching overhead over several independent
# layers. A TP2 Qwen3.8-27B forward has 48 GDN layers.
_FLUSH_GROUP = 8

prefill_state = restore_prefill


class FlushPlan:
    """Mirror only the ring cursor, keyed by live MRV2 request, never by slot.

    The non-speculative runner has exact CPU lengths. Decode rows lead the
    batch and every prefill checkpoints. Retain only the last completed
    batch. An unknown cursor always requires device-side predication until
    a prefill, a cold start or a page boundary establishes a known cursor.
    """

    def __init__(self):
        self.previous: dict[str, tuple[int, int]] = {}
        self.positions: list[int] | None = None
        self.due_rows: list[int] | None = None

    def advance(self, req_ids, lengths, scheduled, new_ids, decodes: int, block_size: int) -> bool:
        previous, self.previous = self.previous, {}
        self.positions = None
        self.due_rows = None
        positions = []
        due_rows = []
        if not 0 <= decodes <= len(req_ids) or block_size <= 0:
            return False
        skip = True
        for i, req in enumerate(req_ids):
            length = int(lengths[i])
            cursor = 0
            if i < decodes:
                if scheduled[i] != 1 or length < 1:
                    self.previous.clear()
                    return False
                last, pos = previous.get(req, (-1, -1))
                if length == 1:
                    cursor = 1
                elif req not in new_ids and last == length - 1:
                    cursor = pos + 1
                else:
                    cursor = -1
                # A cold row needs a physical page clear. For unknown positions
                # fall back to a device snapshot for the whole decode batch.
                if cursor > 0 and length > 1:
                    positions.append(cursor - 1)
                if length % block_size == 0 or cursor == WINDOW:
                    due_rows.append(i)
                    skip = False
                    cursor = 0
                elif cursor < 0:
                    skip = False
                    continue
            elif scheduled[i] <= 0:
                # Empty prefill segments have no checkpoint write.
                continue
            self.previous[req] = (length, cursor)
        if decodes and len(positions) == decodes:
            self.positions = positions
            if 0 < len(due_rows) < decodes:
                self.due_rows = due_rows
        return skip


class _FlushQueue:
    def __init__(self, stream: torch.npu.Stream, plan: FlushPlan | None = None):
        self.plan = plan
        self.batch = None
        self.skip = False
        self.positions = None
        self.device_positions = None
        self.graph_positions: dict[int, torch.Tensor] = {}
        self.due_rows = None
        self.device_rows = None
        self.used = False
        self.stream = stream
        self.slots: torch.Tensor | None = None
        self.pending: list[tuple] = []

    def submit(self):
        if not self.pending:
            return
        pending, self.pending = self.pending, []
        self.used = True
        self.stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self.stream):
            for _, _, _, indices, due, *_ in pending:
                # The pool and basis live on the model. Keep temporary
                # metadata alive until the side stream has consumed it.
                indices.record_stream(self.stream)
                due.record_stream(self.stream)
            # Upload once on this side stream. Each layer maps the compact
            # logical rows through its own state IDs and checks its own mask.
            if self.due_rows is not None and self.device_rows is None:
                host = torch.tensor(self.due_rows, dtype=torch.int32, device="cpu", pin_memory=True)
                self.device_rows = host.to(device=pending[0][2].device, non_blocking=True)
            gdn_ascendc.refit(pending, self.device_rows, known_due=self.positions is not None)


_flush_queue: ContextVar[_FlushQueue | None] = ContextVar("gdn_flush_queue", default=None)


def bind_flush_batch(req_ids, lengths, scheduled, new_requests):
    queue = _flush_queue.get()
    if queue is not None and queue.plan is not None:
        queue.batch = (req_ids, lengths, scheduled, {req.req_id for req in new_requests})


def plan_flush(decodes: int, prefills: int, block_size: int):
    queue = _flush_queue.get()
    if queue is not None and queue.batch is not None:
        batch, queue.batch = queue.batch, None
        if len(batch[0]) == decodes + prefills:
            queue.skip = queue.plan.advance(*batch, decodes, block_size)
            queue.positions = queue.plan.positions
            queue.due_rows = queue.plan.due_rows
        else:
            queue.plan.previous.clear()


@contextmanager
def async_flush(stream: torch.npu.Stream, plan: FlushPlan | None = None, slots: torch.Tensor | None = None):
    """One MRV2 step. Each layer writes distinct slots once during forward."""
    main = torch.npu.current_stream()
    queue = _FlushQueue(stream, plan)
    queue.slots = slots
    token = _flush_queue.set(queue)
    try:
        try:
            yield
        finally:
            _flush_queue.reset(token)
            # A full graph replays without entering Python plan_flush(). Its
            # device cursors advanced independently. Do not let a later eager
            # batch (including a reused request ID) inherit stale predictions.
            if plan is not None and queue.batch is not None:
                plan.previous.clear()
            try:
                queue.submit()
            finally:
                if queue.used:
                    main.wait_stream(stream)
    except BaseException:
        if plan is not None:
            plan.previous.clear()
        raise


def snapshot_graph_pages(context) -> None:
    """Snapshot live layer cursors in groups before the first graph projection.

    FULL_DECODE_ONLY has finalized per-layer block tables at this point.
    Keep each layer's own IDs, stride and cursor. Do not infer a cursor from
    total length or share page indices across attention groups.
    """
    queue = _flush_queue.get()
    if queue is None or not isinstance(context.attn_metadata, dict):
        return
    snapshots = getattr(torch.ops.vllm_ascend, "gdn_ascendc_snapshots", None)
    if snapshots is None:  # Older native builds retain the per-layer snapshot.
        return
    groups = {}
    for name, meta in context.attn_metadata.items():
        layer = context.no_compile_layers.get(name)
        layout = getattr(layer, "leapquant_layout", None)
        if layout is None or meta.num_prefills or meta.num_spec_decodes:
            continue
        n = meta.num_decode_tokens
        if not n or n > 65535 or n != meta.num_decodes or n != meta.num_actual_tokens:
            continue
        ids = meta.non_spec_state_indices_tensor
        lengths = meta.gdn_seq_lens
        if ids.ndim == 2 and ids.shape[1] == 1:
            ids = ids[:, 0]
        if ids.ndim != 1 or len(ids) < n or len(lengths) < n:
            continue
        pool = layer.kv_cache[1]
        groups.setdefault((layout, n), []).append((pool, ids[:n], lengths[:n]))

    for (layout, n), entries in groups.items():
        # Bound both the by-value kernel argument and the AIV launch grid.
        limit = min(32, 65535 // n)
        for start in range(0, len(entries), limit):
            group = entries[start : start + limit]
            if len(group) == 1:
                continue
            pools, indices, lengths = zip(*group)
            positions = snapshots.default(
                list(pools),
                [gdn_ascendc._metadata(x) for x in indices],
                [gdn_ascendc._metadata(x) for x in lengths],
                layout.key_heads,
                layout.value_heads,
            )
            for pool, pos in zip(pools, positions.unbind()):
                queue.graph_positions[id(pool)] = pos


def _positions(pool: torch.Tensor) -> torch.Tensor | None:
    # One immutable snapshot per MRV2 batch. Sibling tiles must never
    # race with the block that advances the packed page cursor.
    queue = _flush_queue.get()
    if queue is not None and queue.graph_positions:
        return queue.graph_positions.get(id(pool))
    positions = None
    if queue is not None and queue.positions is not None:
        if queue.device_positions is None:
            host = torch.tensor(queue.positions, dtype=torch.int32, device="cpu", pin_memory=True)
            queue.device_positions = host.to(device=pool.device, non_blocking=True)
        positions = queue.device_positions
    return positions


def request_ring(storage, start: int, count: int):
    """Select the live MRV2 request mapping. Storage and slots outlive both streams."""
    queue = _flush_queue.get()
    if queue is None or queue.slots is None or start + count > queue.slots.numel():
        raise RuntimeError("Missing MRV2 request slots for GDN ring")
    return storage, queue.slots[start : start + count]


def decode_packed(layout, basis, pool, indices, lengths, block_size, qkv, a, b, output, log_a, bias, ring):
    """Fast path for one FLA convolution row per live decode request."""
    due = gdn_ascendc.packed_append(
        pool,
        indices,
        lengths,
        block_size,
        qkv,
        a,
        b,
        output,
        log_a,
        bias,
        _positions(pool),
        ring,
    )
    _flush(layout, basis, pool, indices, due, ring=ring)


def decode_ascendc(
    layout: GDNPageLayout,
    basis: torch.Tensor,
    pool: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    block_size: int,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    *,
    output: torch.Tensor | None = None,
    ring,
) -> torch.Tensor:
    out, due = gdn_ascendc.project_and_append(
        pool,
        indices,
        lengths,
        block_size,
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        _positions(pool),
        output=output,
        ring=ring,
    )
    _flush(layout, basis, pool, indices, due, ring=ring)
    return out


def _flush(layout, basis, pool, indices, due, *, ring):
    queue = _flush_queue.get()
    if queue is None:
        gdn_ascendc.refit([(layout, basis, pool, indices, due, *ring)])
    elif not queue.skip:
        queue.pending.append((layout, basis, pool, indices, due, *ring))
        if len(queue.pending) == _FLUSH_GROUP:
            queue.submit()
