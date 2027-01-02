# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage remote Engram reads before graph replay.

HIXL needs CPU hash IDs and a host request on each step. Its shared tables
have no DP exchange, so the producer does not need a forward context.
"""

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context

from vllm_ascend.compilation.updatable_graph import get_capture_resource

from .embedding import AscendParallelEngramEmbedding


class HixlEngram:
    def __init__(self, reader, tables, hash_state, capacity, device, overlap):
        self.reader = reader
        self.tables = tables
        self.hash_state = hash_state
        first = next(iter(tables.values()))
        self.layout = (first.head_start, first.part_n_hash_cols)
        if any((table.head_start, table.part_n_hash_cols) != self.layout for table in tables.values()):
            raise ValueError("Remote Engram layers must share the same head layout")
        self.mask = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.rows = {
            layer: torch.zeros((capacity, table.n_hash_cols * table.dim), dtype=torch.bfloat16, device=device)
            for layer, table in tables.items()
        }
        self.stream = torch.npu.Stream(device=device) if overlap else None
        self.graph_events: dict[int, torch.npu.ExternalEvent] | None = None
        # A FULL replay consumes its signals on device, without running embed
        # in Python. Only error recovery needs to read these flags back.
        if overlap:
            self._slots = {layer: slot for slot, layer in enumerate(tables)}
            self._consumed = torch.empty(len(tables), dtype=torch.bool, device=device)
        self._recorded = []
        self.eager_events = {layer: torch.npu.Event() for layer in tables} if overlap else {}

    def _new_graph_events(self):
        return {layer: torch.npu.ExternalEvent() for layer in self.tables}

    def prepare(self, batch, lookback, mode, *, dummy):
        count = batch.num_tokens_after_padding
        if not batch.num_tokens <= count <= self.mask.numel():
            raise ValueError("Engram token count exceeds the HIXL buffer capacity")
        events = self.eager_events if mode == CUDAGraphMode.NONE else {}
        if mode == CUDAGraphMode.FULL and self.stream is not None:
            assert self.graph_events is not None
            events = self.graph_events
        self.mask[:count].zero_()
        hashes = None
        if not dummy and batch.num_reqs and self.hash_state.ensure_cache():
            n = batch.num_tokens
            hashes, keep = self.hash_state.hash_tokens(
                batch.input_ids[:n],
                batch.positions[:n],
                batch.query_start_loc[: batch.num_reqs + 1],
                lookback,
            )
            self.mask[:n].copy_(keep)
            if hashes.shape[1] != len(self.tables):
                hashes = torch.stack([hashes[:, table.layer_hash_index] for table in self.tables.values()], dim=1)

        if not events:
            self._lookup(hashes, count, events)
            return
        if mode == CUDAGraphMode.FULL:
            self._consumed.zero_()
        self.stream.wait_stream(torch.npu.current_stream())
        if hashes is not None:
            hashes.record_stream(self.stream)
        with torch.npu.stream(self.stream):
            self._lookup(hashes, count, events)

    def _lookup(self, hashes, count, events):
        n = 0 if hashes is None else hashes.shape[0]
        batch_values = None
        if hashes is not None:
            cpu_ids = self.reader.copy_hashes(hashes, *self.layout)
            tables = list(self.tables.values())
            if tables[0].tp_size > 1:
                batch_values = self.reader.lookup_layers(tables, hashes, cpu_ids)
        for slot, (layer, table) in enumerate(self.tables.items()):
            rows = self.rows[layer]
            if hashes is not None:
                if table.tp_size == 1:
                    table.lookup(
                        hashes[:, slot].contiguous(),
                        rows[:n].view(n, table.n_hash_cols, table.dim),
                        cpu_ids=cpu_ids[:, slot],
                    )
                else:
                    values = table.embed_gathered(
                        hashes[:, slot],
                        n,
                        cpu_ids=cpu_ids[:, slot],
                        local_values=None if batch_values is None else batch_values[slot],
                    )
                    rows[:n].copy_(values.flatten(1))
            rows[n:count].zero_()
            if events:
                events[layer].record(self.stream)
                if events is not self.eager_events:
                    self._recorded.append(events[layer])

    def embed(self, layer, count):
        if self.stream is not None:
            mode = get_forward_context().cudagraph_runtime_mode
            if mode == CUDAGraphMode.FULL:
                # Different graphs can have identical token counts. Each captured
                # wait needs its own event, including on recapture.
                events = get_capture_resource(self, self._new_graph_events)
                AscendParallelEngramEmbedding.wait_lookup(events[layer], external=True)
                self._consumed[self._slots[layer]].fill_(True)
            elif mode == CUDAGraphMode.NONE:
                AscendParallelEngramEmbedding.wait_lookup(self.eager_events[layer])
        return self.rows[layer][:count]

    def finish(self, *, failed):
        if self.stream is None:
            return
        self.graph_events = None
        main = torch.npu.current_stream()
        main.wait_stream(self.stream)
        recorded, self._recorded = self._recorded, []
        if failed and recorded:
            # reset alone does not consume a memory-backed ExternalEvent.
            # Never wait for a failed record or for a signal already consumed.
            consumed = self._consumed[: len(recorded)].tolist()
            for event, waited in zip(recorded, consumed, strict=True):
                if not waited:
                    AscendParallelEngramEmbedding.wait_lookup(event, external=True)
