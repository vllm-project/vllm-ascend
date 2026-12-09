# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ACL graphs for the decoder replay batch, keyed by its padded size.

The replay batch shrinks to each request's trailing window, so its size changes
every step while a captured graph cannot. Bucket the sizes, capture one graph
per bucket, and gather the step's rows into that bucket's static inputs.

Only the bucket arithmetic lives here so far; capture and replay need an Ascend
experiment first (see study/07-inner-graph-design.md): the attention backends
key per-size graph state by token count, so a replay graph and a model graph of
the same width may collide.
"""

from collections.abc import Callable

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def replay_capture_sizes(
    *,
    window: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    max_cudagraph_capture_size: int,
    configured: list[int] | None = None,
) -> list[int]:
    """Buckets for the replay graphs, ascending.

    Explicit sizes win. Otherwise a replay batch holds at least `window` rows per
    request, so step by `window` up to the widest batch a replay can reach, and
    add the sub-window power-of-two buckets a short prompt's batch lands in.
    """
    if configured:
        sizes = sorted(set(configured))
        if sizes[0] <= 0:
            raise ValueError("decoder_replay_cudagraph_capture_sizes must be positive")
        if sizes[-1] > max_num_batched_tokens:
            raise ValueError("decoder_replay_cudagraph_capture_sizes must not exceed max_num_batched_tokens")
        return sizes

    bound = min(max_cudagraph_capture_size, max_num_seqs * window)
    if bound <= 0:
        return []

    sizes = [bound]
    step = window
    while step < bound:
        sizes.append(step)
        # Step by `window`, or by 1/8 of the power-of-two interval once wider
        # (256 in [2048, 4096)).
        step += max(window, 1 << max(step.bit_length() - 4, 0))
    # A short prompt's replay batch can be smaller than one window: replay one
    # row each, so the sub-window buckets are powers of two.
    small = min(window, bound)
    sizes += [1 << i for i in range(small.bit_length()) if 1 << i < small]
    return sorted(set(sizes))


def replay_bucket(sizes: list[int], num_rows: int) -> int | None:
    """Smallest bucket that holds `num_rows`, or None when none does."""
    for size in sizes:
        if size >= num_rows:
            return size
    return None


class ReplayInputBuffers:
    """Static inputs of one replay graph bucket.

    A captured graph reads its inputs from these buffers, so each step gathers
    the step's rows into them instead of allocating. The tail past `num_rows`
    stays cleared: padding rows must never carry a previous step's data.
    """

    def __init__(
        self,
        bucket: int,
        *,
        hc: int,
        hidden: int,
        dtype: torch.dtype,
        ids_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.bucket = bucket
        self.hidden_states = torch.zeros(bucket, hc, hidden, dtype=dtype, device=device)
        self.pre_mix = torch.zeros(bucket, hc, dtype=torch.float32, device=device)
        self.positions = torch.zeros(bucket, dtype=torch.int64, device=device)
        self.input_ids = torch.zeros(bucket, dtype=ids_dtype, device=device)

    def gather(
        self,
        rows: torch.Tensor,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> list[torch.Tensor | None]:
        """Copy `rows` of each input into this bucket, and return the views."""
        num_rows = rows.shape[0]
        if num_rows > self.bucket:
            raise ValueError(f"replay batch of {num_rows} rows exceeds its {self.bucket}-row graph bucket")
        torch.index_select(hidden_states, 0, rows, out=self.hidden_states[:num_rows])
        torch.index_select(pre_mix, 0, rows, out=self.pre_mix[:num_rows])
        torch.index_select(positions, 0, rows, out=self.positions[:num_rows])
        if input_ids is not None:
            torch.index_select(input_ids, 0, rows, out=self.input_ids[:num_rows])
        return [
            self.hidden_states[:num_rows],
            self.pre_mix[:num_rows],
            self.positions[:num_rows],
            None if input_ids is None else self.input_ids[:num_rows],
        ]

    def clear_padding(self, num_rows: int) -> None:
        """Drop the rows a previous step left past `num_rows`."""
        if num_rows >= self.bucket:
            return
        self.hidden_states[num_rows:].zero_()
        self.pre_mix[num_rows:].zero_()
        self.positions[num_rows:].zero_()
        self.input_ids[num_rows:].zero_()


class ReplayGraphRunner:
    """Runs a replay batch through the graph bucket that holds it.

    `play` is the captured-graph executor: it takes a bucket and that bucket's
    gathered inputs and returns the layers' outputs. Capture is not wired yet,
    so the real caller passes a breakable ACL graph wrapper and the tests pass a
    fake.
    """

    def __init__(
        self,
        sizes: list[int],
        buffers: dict[int, ReplayInputBuffers],
        play: "Callable[[int, list[torch.Tensor | None]], tuple[torch.Tensor, ...]]",
    ) -> None:
        self.sizes = sizes
        self.buffers = buffers
        self.play = play

    def dispatch(self, num_rows: int) -> int | None:
        """Smallest bucket that holds `num_rows`, if one was captured."""
        bucket = replay_bucket(self.sizes, num_rows)
        if bucket is None or bucket not in self.buffers:
            return None
        return bucket

    def run(
        self,
        rows: torch.Tensor,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...] | None:
        """Gather the rows into a bucket and replay its graph, or None to fall back."""
        num_rows = rows.shape[0]
        bucket = self.dispatch(num_rows)
        if bucket is None:
            return None
        buffers = self.buffers[bucket]
        views = buffers.gather(rows, hidden_states, pre_mix, positions, input_ids)
        # A previous step may have left more rows than this one holds; the graph
        # reads the whole bucket, so its padding tail has to be clean.
        buffers.clear_padding(num_rows)
        return self.play(bucket, views)
