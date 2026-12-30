# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Stable NPU buffers for LoopMax draft and shallow-verification replay."""

from collections.abc import Callable

import torch

from .config import BLOCK_SIZE


class LoopMaxProposalGraph:
    def __init__(
        self,
        propose: Callable,
        page_count: int,
        stop_count: int,
        device: torch.device,
        pool,
        *,
        sampling: bool = False,
        nucleus: bool = False,
    ):
        self.anchor = torch.zeros(1, dtype=torch.long, device=device)
        self.prefix_length = torch.zeros((), dtype=torch.long, device=device)
        self.pages = torch.zeros(page_count, dtype=torch.long, device=device)
        self.stops = torch.full((stop_count,), -1, dtype=torch.long, device=device)
        self.sampling_inputs = (
            (torch.ones(1, device=device), torch.zeros(1, dtype=torch.long, device=device)) if sampling else ()
        )
        if nucleus:
            self.sampling_inputs += (torch.full((1,), 0.7, device=device),)
        self.graph = torch.npu.NPUGraph()
        buffers = (self.anchor, self.prefix_length, self.pages, self.stops, *self.sampling_inputs)
        propose(*buffers)
        torch.npu.synchronize(device)
        with torch.npu.graph(self.graph, pool=pool):
            self.output = propose(*buffers)

    def replay(self, anchor, prefix_length, pages, stops, *sampling_inputs):
        self.anchor.copy_(anchor)
        self.prefix_length.copy_(prefix_length)
        self.pages[: pages.numel()].copy_(pages)
        # Prefix attention masks the unused padded slots by their logical position.
        self.pages[pages.numel() :].zero_()
        self.stops.fill_(-1)
        self.stops[: stops.numel()].copy_(stops)
        for buffer, value in zip(self.sampling_inputs, sampling_inputs, strict=True):
            buffer.copy_(value)
        self.graph.replay()
        # The caller consumes this view on the same stream before another replay.
        return self.output


class LoopMaxConditionalProposalGraph(LoopMaxProposalGraph):
    """Separate the refill so a short proposal can skip the second graph."""

    def __init__(self, prepare, refill, page_count, stop_count, device, pool, refill_pool, *, nucleus=False):
        super().__init__(prepare, page_count, stop_count, device, pool, sampling=nucleus, nucleus=nucleus)
        _, _, refill_inputs = self.output
        self.refill_graph = torch.npu.NPUGraph()
        # Populate the captured inputs before warming up the second graph.
        self.graph.replay()
        refill(self.prefix_length, self.pages, *refill_inputs)
        torch.npu.synchronize(device)
        with torch.npu.graph(self.refill_graph, pool=refill_pool):
            self.refilled = refill(self.prefix_length, self.pages, *refill_inputs)

    def replay(self, anchor, prefix_length, pages, stops, *sampling_inputs, expect_refill=False):
        first, extend, _ = super().replay(anchor, prefix_length, pages, stops, *sampling_inputs)
        if expect_refill:
            self.refill_graph.replay()
            return torch.where(extend, self.refilled, first), True
        # Read one decision after the shallow replay. The two graphs use
        # separate pools so a skipped refill leaves the first graph reusable.
        if bool(extend):
            self.refill_graph.replay()
            return self.refilled, True
        return first, False


class LoopMaxExtendedPrefix:
    """Fixed-layout shallow KV buffers shared by eager and replayed proposal blocks."""

    def __init__(
        self,
        shallow: dict[int, tuple[torch.Tensor, torch.Tensor]],
        draft: dict[int, tuple[torch.Tensor, torch.Tensor]],
    ):
        self.shallow = shallow
        self.draft = draft

    def retain(self, current_kv: dict[int, tuple[torch.Tensor, torch.Tensor]], offset: int, rows: int) -> None:
        for index, (keys, values) in current_kv.items():
            prefix_keys, prefix_values = self.shallow[index]
            key_span = prefix_keys[offset : offset + rows]
            value_span = prefix_values[offset : offset + rows]
            key_span.copy_(keys[:rows].view_as(key_span))
            value_span.copy_(values[:rows].view_as(value_span))


class LoopMaxExtendedBlockGraph:
    """Replay one block at a time over the request's retained shallow KV."""

    def __init__(
        self,
        run_blocks: Callable,
        make_attention: Callable,
        page_count: int,
        device: torch.device,
        prefix: LoopMaxExtendedPrefix,
        draft_pool,
        shallow_pool,
        *,
        sampled: bool,
    ):
        self.pages = torch.zeros(page_count, dtype=torch.long, device=device)
        self.prefix_length = torch.zeros((), dtype=torch.long, device=device)
        self.retained = torch.zeros((), dtype=torch.long, device=device)
        self.positions = torch.arange(BLOCK_SIZE, device=device)
        self.ids = torch.zeros_like(self.positions)
        self.prefix = prefix
        attention = make_attention(self.pages, self.prefix_length)

        def draft():
            return run_blocks(
                self.ids,
                self.positions,
                attention,
                draft=True,
                staged=prefix.draft,
                staged_rows=self.retained,
                return_logits=sampled,
            )

        def shallow():
            current_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            predictions = run_blocks(
                self.ids,
                self.positions,
                attention,
                draft=False,
                staged=current_kv,
                staged_rows=self.retained,
                shallow_prefix=prefix.shallow,
                return_logits=sampled,
            )
            return predictions, current_kv

        draft()
        shallow()
        torch.npu.synchronize(device)
        self.draft_graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.draft_graph, pool=draft_pool):
            self.draft_output = draft()
        self.shallow_graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.shallow_graph, pool=shallow_pool):
            self.shallow_output, self.current_kv = shallow()

    def begin(self, pages: torch.Tensor, prefix_length: torch.Tensor) -> None:
        self.pages[: pages.numel()].copy_(pages)
        self.pages[pages.numel() :].zero_()
        self.prefix_length.copy_(prefix_length)

    def draft(self, ids: torch.Tensor, positions: torch.Tensor, retained: int) -> torch.Tensor:
        self.ids.copy_(ids)
        self.positions.copy_(positions)
        self.retained.fill_(retained)
        self.draft_graph.replay()
        return self.draft_output

    def shallow(self, ids: torch.Tensor) -> torch.Tensor:
        self.ids.copy_(ids)
        self.shallow_graph.replay()
        return self.shallow_output

    def retain_shallow_kv(self, offset: int, rows: int) -> None:
        self.prefix.retain(self.current_kv, offset, rows)
