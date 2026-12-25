# SPDX-License-Identifier: Apache-2.0
"""Two-pass GLM-5.4 route inside a four-stage pipeline.

The worker owns 0->1 and 2->3. Disable the worker's ordinary 1->2 send
and receive. Stages 1 and 2 call run() once per real step with identical
unpadded slot lengths and the same TP lane's PP group. No collectives,
new process groups or dynamic shape messages are needed here.
"""

from collections.abc import Callable, Sequence
from typing import Protocol

import torch
import torch.distributed as dist
from torch import Tensor


class PPGroup(Protocol):
    ranks: Sequence[int]
    device_group: dist.ProcessGroup


RunPass = Callable[[int, int, Tensor, Tensor | None, Tensor | None], tuple[Tensor, Tensor | None, Tensor | None]]
Gate = Callable[[int, Tensor, Tensor], Tensor]


class PingPong:
    """Route the middle stages, using global ranks from get_pp_group()."""

    def __init__(self, pp_group: PPGroup, *, topk: int = 0):
        if len(pp_group.ranks) != 4 or topk < 0:
            raise ValueError("ping-pong needs PP4 and nonnegative boundary topk")
        self.stage = pp_group.ranks.index(dist.get_rank())
        self.group = pp_group.device_group
        self.peer = pp_group.ranks[3 - self.stage]
        self.topk = topk

    def run(
        self,
        hidden_template: Tensor,
        lengths: Sequence[int],
        run_pass: RunPass,
        gate: Gate,
        *,
        interleave: bool = True,
    ) -> Tensor:
        """Run A1 B1 A2 B2, or A1 A2 B1 B2 for a serialized control.

        run_pass(slot, pass_idx, hidden, residual, topk) returns (hidden,
        residual, topk). Both indices start at zero. Stage 1 returns full
        token rows for hidden and residual, plus [tokens, K] int32 indices
        on pass 0 if the boundary shares an indexer. Stage 2 must finish
        the region and return (candidate, None, _). The caller owns the
        per-slot attention metadata, KV pages and saved local Top-K.

        Stage 1 returns its original input as a worker placeholder. Stage
        2 only needs a shape/dtype/device template and returns the gated
        results in input order, zeroing any trailing alignment padding.
        If a peer fails, abort the distributed step and its process group.
        """
        if self.stage not in (1, 2):
            raise ValueError("only the two loop owners can run ping-pong")
        if hidden_template.ndim != 2 or any(n <= 0 for n in lengths) or sum(lengths) > hidden_template.size(0):
            raise ValueError("expected positive slot lengths fitting a [tokens, hidden] tensor")
        result = hidden_template if self.stage == 1 else torch.zeros_like(hidden_template)
        width = 2 if interleave else 1
        start = 0
        for first in range(0, len(lengths), width):
            rows = {}
            for slot in range(first, min(first + width, len(lengths))):
                rows[slot] = slice(start, start + lengths[slot])
                start += lengths[slot]
            self._wave(hidden_template, rows, run_pass, gate, result)
        return result

    def _wave(self, template: Tensor, rows: dict[int, slice], run_pass: RunPass, gate: Gate, result: Tensor) -> None:
        pending = []
        returns = {}
        anchors = {}

        def send(tensor: Tensor) -> None:
            # Keep storage alive until the matching send has completed.
            payload = tensor.contiguous()
            pending.append((dist.isend(payload, dst=self.peer, group=self.group), payload))

        def receive(like: Tensor) -> Tensor:
            value = like.new_empty(like.shape)
            dist.recv(value, src=self.peer, group=self.group)
            return value

        for cycle in range(2):
            for slot, selection in rows.items():
                x = template[selection]
                if self.stage == 1:
                    if cycle == 0:
                        # A fused layer can update its input in place. The
                        # unmodified prelude output is the first gate anchor.
                        hidden = x.clone()
                    else:
                        work, hidden = returns.pop(slot)
                        work.wait()
                    h, residual, indices = run_pass(slot, cycle, hidden, None, None)
                    assert residual is not None
                    # A subsequent slot may overwrite graph output buffers.
                    send(h.clone(memory_format=torch.contiguous_format))
                    send(residual.clone(memory_format=torch.contiguous_format))
                    if cycle == 0:
                        send(x)
                        if self.topk:
                            assert indices is not None
                            send(indices.clone(memory_format=torch.contiguous_format))
                        # Post the return immediately so the order on a
                        # single HCCL communicator matches on both peers.
                        # Only wait when this slot enters its second pass.
                        feedback = x.new_empty(x.shape)
                        returns[slot] = (dist.irecv(feedback, src=self.peer, group=self.group), feedback)
                else:
                    h, residual = receive(x), receive(x)
                    anchor = receive(x) if cycle == 0 else anchors.pop(slot)
                    indices = None
                    if cycle == 0 and self.topk:
                        indices = x.new_empty((len(x), self.topk), dtype=torch.int32)
                        dist.recv(indices, src=self.peer, group=self.group)
                    candidate, residual, _ = run_pass(slot, cycle, h, residual, indices)
                    output = gate(cycle, anchor, candidate)
                    if cycle == 0:
                        anchors[slot] = output.clone(memory_format=torch.contiguous_format)
                        send(anchors[slot])
                    else:
                        result[selection].copy_(output)

        for work, _payload in pending:
            work.wait()
