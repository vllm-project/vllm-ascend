# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Stable NPU buffers for LoopMax draft and shallow-verification replay."""

from collections.abc import Callable

import torch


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
