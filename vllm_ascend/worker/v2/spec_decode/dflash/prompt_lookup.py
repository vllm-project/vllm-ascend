# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Request-local, one-step-lagged lookup for batched greedy DFlash."""

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

MAX_BATCH = 32
WINDOW = 1024
MATCH = 12
PROMPT_GUARD = 12
BATCH_PROMPT_LIMIT = 640
TAIL_PROMPT_LIMIT = 4096
MAX_DEFERRED_ROWS = 128


class PromptLookup:
    """Stage confirmed history asynchronously and search the previous snapshot."""

    def __init__(self, width: int, device: torch.device):
        self.width = width
        # The current step advances by at most width + 1, then we need width drafts.
        self.span = 2 * width + 1
        self.offsets = torch.arange(width, device=device)
        self.members: set[tuple[str, int]] = set()
        self.snapshot: tuple = ()
        self.event = torch.npu.Event() if device.type == "npu" else None
        self.pending = False
        self.history: torch.Tensor | None = None

    def invalidate(self, removed: set[str] | None = None) -> None:
        """Never carry eligibility across a request restart or slot reuse."""
        self.snapshot = ()
        if removed is None:
            self.members.clear()
        else:
            self.members = {key for key in self.members if key[0] not in removed}

    def _stage(self, states: "RequestState", batch: "InputBatch") -> None:
        history = states.all_token_ids.gpu
        lengths = states.total_len.gpu
        n = batch.num_reqs
        if self.history is None:
            # For small offline deployments copy contiguous buffers directly.
            # Bound D2H traffic for large deployments by gathering active windows.
            self.compact = history.numel() > MAX_BATCH * WINDOW
            shape = (MAX_BATCH, WINDOW) if self.compact else history.shape
            pin = self.event is not None
            self.history = torch.empty(shape, dtype=history.dtype, pin_memory=pin, device="cpu")
            self.ends = torch.empty(shape[0], dtype=lengths.dtype, pin_memory=pin, device="cpu")
            if self.compact:
                self.window = torch.arange(-WINDOW, 0, device=history.device)
        if self.compact:
            slots = batch.idx_mapping[:n].long()
            lengths = lengths[slots]
            positions = (lengths[:, None] + self.window).clamp_(0, history.size(1) - 1)
            history = history[slots[:, None], positions]
        self.history[: history.size(0)].copy_(history, non_blocking=True)
        self.ends[: lengths.size(0)].copy_(lengths, non_blocking=True)
        if self.event is not None:
            self.event.record()
            self.pending = True

    def _search(self, slots: tuple[int, ...], prompts: tuple[int, ...], states: "RequestState") -> torch.Tensor | None:
        assert self.history is not None
        rows = self.history.numpy()
        ends = self.ends.numpy()
        blocks = []
        for i, slot in enumerate(slots):
            row = i if self.compact else slot
            end = int(ends[row])
            if not max(prompts[i], MATCH + self.span) <= end <= states.all_token_ids.gpu.size(1):
                return None
            start = max(0, end - WINDOW)
            seq = rows[row, -min(end, WINDOW) :] if self.compact else rows[row, start:end]
            raw = seq.tobytes()
            size = seq.itemsize
            pos = raw.rfind(raw[-MATCH * size :], 0, len(raw) - self.span * size)
            if pos < 0 or pos % size:
                return None
            index = pos // size + MATCH
            if start + index + self.span + PROMPT_GUARD > prompts[i]:
                return None
            block = seq[index : index + self.span]
            if block.min() < 0 or block.max() >= states.vocab_size:
                return None
            blocks.append(block)
        # Own the data before the next asynchronous copy reuses the pinned buffer.
        return torch.from_numpy(np.stack(blocks))

    def propose(self, batch: "InputBatch", states: "RequestState", num_sampled: torch.Tensor) -> torch.Tensor | None:
        n = batch.num_reqs
        slots = tuple(map(int, batch.idx_mapping_np[:n]))
        # Resumed prefill may include generated tokens. Only the original
        # user prompt may supply a continuation.
        prompts = tuple(int(states.prompt_len.np[slot]) for slot in slots)
        keys = tuple(zip(batch.req_ids, slots))
        if n > 1:
            self.members = set(keys)
        elif not n or keys[0] not in self.members or batch.has_prefill:
            self.invalidate()
            return None
        else:
            self.members = {keys[0]}
        if max(prompts) > (TAIL_PROMPT_LIMIT if n == 1 else BATCH_PROMPT_LIMIT):
            self.snapshot = ()
            return None

        # Wait only for the previous step, including on regroup before overwriting
        # the same pinned memory. Never read the current acceptance count on CPU.
        if self.pending:
            assert self.event is not None
            self.event.synchronize()
            self.pending = False
        key = (keys, prompts)
        blocks = None
        if (
            self.snapshot == key
            and not batch.has_prefill
            and batch.num_tokens == n * (self.width + 1)
            and batch.num_draft_tokens == n * self.width
        ):
            blocks = self._search(slots, prompts, states)
        self._stage(states, batch)
        self.snapshot = key
        if blocks is None:
            return None
        offsets = num_sampled[:n].long().clamp(0, self.width + 1)[:, None] + self.offsets
        return blocks.to(device=offsets.device, non_blocking=True).gather(1, offsets)
