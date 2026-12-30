# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ACL graphs for the decoder replay batch, keyed by its padded size.

The replay batch shrinks to each request's trailing window, so its size changes
every step while a captured graph cannot. Bucket the sizes, capture one graph
per bucket, and gather the step's rows into that bucket's static inputs.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from copy import copy

import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager

from vllm_ascend.worker.v2.aclgraph_utils import AscendGraphManagerMixin


def replay_capture_sizes(
    *,
    window: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    max_cudagraph_capture_size: int,
    configured: list[int] | None = None,
    tp_pad: int = 1,
) -> list[int]:
    """Buckets for the replay graphs, ascending.

    Explicit sizes win. Otherwise a replay batch holds at least `window` rows per
    request, so step by `window` up to the widest batch a replay can reach (a
    step never has more than `max_num_batched_tokens` tokens), and add the
    sub-window power-of-two buckets a short prompt's batch lands in.

    When shared expert DP or sequence-parallel MoE splits a batch across the TP
    ranks (`tp_pad > 1`), every execution width has to be a multiple of the TP
    size, so unaligned buckets are dropped and configured ones are rejected.
    """
    if configured:
        sizes = sorted(set(configured))
        if sizes[0] <= 0:
            raise ValueError("decoder_replay_cudagraph_capture_sizes must be positive")
        if sizes[-1] > max_num_batched_tokens:
            raise ValueError("decoder_replay_cudagraph_capture_sizes must not exceed max_num_batched_tokens")
        if tp_pad > 1 and any(size % tp_pad for size in sizes):
            raise ValueError(f"decoder_replay_cudagraph_capture_sizes must be multiples of {tp_pad}")
        return sizes

    bound = min(max_cudagraph_capture_size, max_num_batched_tokens, max_num_seqs * window)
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
    sizes = sorted(set(sizes))
    if tp_pad > 1:
        # Unaligned buckets cannot be executed; drop them instead of capturing.
        sizes = [size for size in sizes if size % tp_pad == 0]
    return sizes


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
    ) -> None:
        """Copy `rows` of each input into this bucket."""
        num_rows = rows.shape[0]
        if num_rows > self.bucket:
            raise ValueError(f"replay batch of {num_rows} rows exceeds its {self.bucket}-row graph bucket")
        torch.index_select(hidden_states, 0, rows, out=self.hidden_states[:num_rows])
        torch.index_select(pre_mix, 0, rows, out=self.pre_mix[:num_rows])
        torch.index_select(positions, 0, rows, out=self.positions[:num_rows])
        if input_ids is not None:
            torch.index_select(input_ids, 0, rows, out=self.input_ids[:num_rows])

    def clear_padding(self, num_rows: int) -> None:
        """Drop the rows a previous step left past `num_rows`."""
        if num_rows >= self.bucket:
            return
        self.hidden_states[num_rows:].zero_()
        self.pre_mix[num_rows:].zero_()
        self.positions[num_rows:].zero_()
        self.input_ids[num_rows:].zero_()

    @classmethod
    def slices_of(cls, largest: "ReplayInputBuffers", bucket: int) -> "ReplayInputBuffers":
        """Views of `largest`'s buffers for `bucket` rows, sharing its storage.

        Every slice starts at row 0, so the captured graphs of all buckets read
        the same allocation at different widths; a step's gather and padding
        clear refill the whole width its graph reads.
        """
        if bucket > largest.bucket:
            raise ValueError(f"bucket {bucket} exceeds the shared {largest.bucket}-row buffer")
        instance = cls.__new__(cls)
        instance.bucket = bucket
        instance.hidden_states = largest.hidden_states[:bucket]
        instance.pre_mix = largest.pre_mix[:bucket]
        instance.positions = largest.positions[:bucket]
        instance.input_ids = largest.input_ids[:bucket]
        return instance


class DecoderReplayAclGraphManager(AscendGraphManagerMixin, CudaGraphManager):
    """Captured ACL graphs of the replay layers, keyed by their bucket size.

    One breakable PIECEWISE graph per bucket, captured through the graph
    manager's warmup path. `run` gathers a step's rows into the bucket's static
    inputs and replays its graph.
    """

    def __init__(
        self,
        vllm_config,
        device: torch.device,
        layers,
        sizes: list[int],
        *,
        ids_dtype: torch.dtype,
    ) -> None:
        compilation = copy(vllm_config.compilation_config)
        if sizes:
            compilation.cudagraph_capture_sizes = sizes
            compilation.max_cudagraph_capture_size = max(sizes)
            compilation.prefill_cudagraph_capture_token_sizes = sizes
        replay_config = copy(vllm_config)
        replay_config.compilation_config = compilation
        super().__init__(
            replay_config,
            device,
            CUDAGraphMode.PIECEWISE,
            {1: vllm_config.scheduler_config.max_num_seqs},
        )
        # _init_candidates may drop sizes above max_num_seqs * max_model_len.
        # Use its descriptors so buffers and runtime buckets match what is captured.
        sizes = sorted({desc.num_tokens for descs in self._capture_descs.values() for desc in descs})
        self.layers = layers
        self.sizes = sizes
        hf = vllm_config.model_config.hf_config
        dtype = vllm_config.model_config.dtype
        # One allocation at the largest bucket: every smaller bucket reads a
        # slice of it, so the graphs share storage instead of each allocating
        # its own static inputs.
        self.largest_buffer = ReplayInputBuffers(
            max(sizes) if sizes else 0,
            hc=hf.hc_mult,
            hidden=hf.hidden_size,
            dtype=dtype,
            ids_dtype=ids_dtype,
            device=device,
        )
        self.buffers = {size: ReplayInputBuffers.slices_of(self.largest_buffer, size) for size in sizes}
        from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper

        self.breakable_cg_runner = BreakableACLGraphWrapper(layers.run_layers, replay_config)

    def capture_replay_graphs(
        self,
        prepare: Callable[[int], Callable[[CUDAGraphMode], AbstractContextManager[None]]],
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Capture one graph per bucket through CudaGraphManager.capture().

        `prepare(bucket)` readies the replay state for a bucket and returns a
        factory for the mode-specific forward context.
        """
        has_early_aux = getattr(self.layers, "has_early_aux", None)
        if has_early_aux is not None and has_early_aux():
            # Early auxiliary outputs are still live in the outer graph's pool
            # when the replay graphs are captured. Give them a separate stream
            # (graph pool) so inner capture cannot overwrite those outputs.
            stream = None

        def create_forward_fn(desc: BatchExecutionDescriptor) -> Callable[[CUDAGraphMode], None]:
            bucket = desc.num_tokens
            buffers = self.buffers[bucket]
            inputs = [
                buffers.hidden_states,
                buffers.pre_mix,
                buffers.positions,
                buffers.input_ids,
            ]
            context_factory = prepare(bucket)

            def forward_fn(cg_mode: CUDAGraphMode) -> None:
                with context_factory(cg_mode):
                    assert self.breakable_cg_runner is not None
                    self.breakable_cg_runner(*inputs)

            return forward_fn

        self.capture(create_forward_fn, "Capturing decoder replay ACL graphs", stream)

    def run(
        self,
        rows: torch.Tensor,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        *,
        bucket: int | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Gather `rows` into its bucket and replay the bucket's graph."""
        num_rows = rows.shape[0]
        if bucket is None:
            bucket = replay_bucket(self.sizes, num_rows)
        if bucket is None:
            raise ValueError(f"replay batch of {num_rows} rows has no captured graph bucket")
        buffers = self.buffers[bucket]
        buffers.gather(rows, hidden_states, pre_mix, positions, input_ids)
        if input_ids is None:
            buffers.input_ids.zero_()
        buffers.clear_padding(num_rows)
        assert self.breakable_cg_runner is not None
        outputs = self.breakable_cg_runner(
            buffers.hidden_states,
            buffers.pre_mix,
            buffers.positions,
            buffers.input_ids,
        )
        return tuple(out[:num_rows] for out in outputs)
