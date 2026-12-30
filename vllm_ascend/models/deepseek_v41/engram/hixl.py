# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage remote Engram reads before graph replay.

HIXL needs CPU hash IDs and a host request on each step. Its shared tables
have no DP exchange, so the producer does not need a forward context.
"""

import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context

from .embedding import AscendParallelEngramEmbedding


class HixlEngram:
    def __init__(self, reader, tables, hash_state, capacity, device, overlap):
        self.reader = reader
        self.tables = tables
        self.hash_state = hash_state
        first = next(iter(tables.values()))
        self.layout = (first.head_start, first.part_n_hash_cols)
        if any(
            table._remote_reader is not reader
            or table.dp_size != 1
            or (table.head_start, table.part_n_hash_cols) != self.layout
            for table in tables.values()
        ):
            raise ValueError("Shared remote Engram layers require one uniform reader/head layout")
        self.mask = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.rows = {
            layer: torch.zeros((capacity, table.n_hash_cols * table.dim), dtype=torch.bfloat16, device=device)
            for layer, table in tables.items()
        }
        self.stream = torch.npu.Stream(device=device) if overlap else None
        self.graph_events = {}
        self.eager_events = {layer: torch.npu.Event() for layer in tables} if overlap else {}

    def _events(self, count, mode):
        if self.stream is None:
            return {}
        if mode == CUDAGraphMode.NONE:
            return self.eager_events
        if mode != CUDAGraphMode.FULL:
            return {}
        if count not in self.graph_events:
            self.graph_events[count] = {layer: torch.npu.ExternalEvent() for layer in self.tables}
        return self.graph_events[count]

    def prime(self, count):
        """Capture has no remote producer to signal the FULL bucket."""
        self.mask[:count].zero_()
        for event in self._events(count, CUDAGraphMode.FULL).values():
            event.record(torch.npu.current_stream())

    def prepare(self, batch, lookback, mode, *, dummy):
        count = batch.num_tokens_after_padding
        if not batch.num_tokens <= count <= self.mask.numel():
            raise ValueError("Engram token count exceeds the HIXL buffer capacity")
        events = self._events(count, mode)
        self.mask[:count].zero_()
        hashes = None
        if not dummy and batch.num_tokens and batch.num_reqs and self.hash_state.ensure_cache():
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
        self.stream.wait_stream(torch.npu.current_stream())
        try:
            if hashes is not None:
                hashes.record_stream(self.stream)
            with torch.npu.stream(self.stream):
                self._lookup(hashes, count, events)
        except BaseException:
            self.finish(failed=True)
            raise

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

    def embed(self, layer, count):
        if self.stream is not None:
            mode = get_forward_context().cudagraph_runtime_mode
            events = self._events(count, mode)
            if events:
                AscendParallelEngramEmbedding.wait_lookup(events[layer], external=mode == CUDAGraphMode.FULL)
        return self.rows[layer][:count]

    def finish(self, *, failed):
        if self.stream is None:
            return
        main = torch.npu.current_stream()
        main.wait_stream(self.stream)
        if failed:
            # A failed graph can skip a captured wait/reset pair.
            for events in self.graph_events.values():
                for event in events.values():
                    event.reset(main)
