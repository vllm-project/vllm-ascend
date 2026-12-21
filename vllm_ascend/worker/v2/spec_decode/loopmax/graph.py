# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Stable NPU buffers for LoopMax draft and shallow-verification replay."""

from collections.abc import Callable

import torch


class LoopMaxProposalGraph:
    def __init__(
        self,
        propose: Callable[..., torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
        page_count: int,
        stop_count: int,
        device: torch.device,
        pool,
        *,
        sampling: bool = False,
    ):
        self.anchor = torch.zeros(1, dtype=torch.long, device=device)
        self.prefix_length = torch.zeros((), dtype=torch.long, device=device)
        self.pages = torch.zeros(page_count, dtype=torch.long, device=device)
        self.stops = torch.full((stop_count,), -1, dtype=torch.long, device=device)
        self.sampling_inputs = (
            (torch.ones(1, device=device), torch.zeros(1, dtype=torch.long, device=device)) if sampling else ()
        )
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
