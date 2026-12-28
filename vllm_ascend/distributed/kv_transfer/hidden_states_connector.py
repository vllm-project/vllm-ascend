# SPDX-License-Identifier: Apache-2.0
"""Bound the NPU gather and pinned memory used by each hidden-state writer."""

from __future__ import annotations

import os
from collections import deque

import torch
from safetensors.torch import save_file
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import (
    ExampleHiddenStatesConnector,
    ExampleHiddenStatesConnectorMetadata,
    PendingSave,
    extract_from_kv_cache,
)

# Two slots let the next D2H run while the previous slice is copied into
# pageable memory. The limits apply per active writer, never per queued request.
_STAGING_BYTES = 256 * 1024 * 1024
_PIPELINE_DEPTH = 2


def _copy_hidden_states(cache: torch.Tensor, block_ids: list[int], num_tokens: int) -> torch.Tensor:
    """Gather logical rows in request order on the current NPU stream."""
    _, layers, block_size, width = cache.shape
    if num_tokens > len(block_ids) * block_size:
        raise ValueError("Hidden-state block table does not cover all requested tokens")

    row_bytes = layers * width * cache.element_size()
    rows = _STAGING_BYTES // row_bytes
    if not rows:
        raise ValueError("One hidden-state row exceeds the staging buffer size")

    output = torch.empty((num_tokens, layers, width), dtype=cache.dtype, device="cpu")
    if not num_tokens:
        return output

    blocks = torch.tensor(block_ids, dtype=torch.long, device="cpu")
    offsets = torch.arange(block_size, device="cpu")
    slots = (blocks[:, None] * block_size + offsets).flatten()[:num_tokens]
    slots = slots.to(device=cache.device, non_blocking=True)

    buffers = [
        torch.empty((min(rows, num_tokens), layers, width), device="cpu", dtype=cache.dtype, pin_memory=True)
        for _ in range(min(_PIPELINE_DEPTH, (num_tokens + rows - 1) // rows))
    ]
    pending = deque()

    def drain() -> None:
        event, _source, host, destination = pending.popleft()
        # Keep the indexed tensor alive and never reuse a pinned slice until
        # both the NPU copy and the following CPU copy have finished.
        event.synchronize()
        destination.copy_(host)

    for index, start in enumerate(range(0, num_tokens, rows)):
        if len(pending) == _PIPELINE_DEPTH:
            drain()
        end = min(start + rows, num_tokens)
        source = extract_from_kv_cache(cache, slots[start:end], end - start)
        host = buffers[index % len(buffers)][: end - start]
        host.copy_(source, non_blocking=True)
        event = torch.npu.Event()
        event.record()
        pending.append((event, source, host, output[start:end]))

    while pending:
        drain()
    return output


@torch.inference_mode()
def _export(cache: torch.Tensor, pending: PendingSave, ready: torch.npu.Event) -> None:
    # The writer pool runs on threads without the model runner's device context.
    with torch.npu.device(cache.device):
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            stream.wait_event(ready)
            try:
                hidden_states = _copy_hidden_states(cache, pending.block_ids, len(pending.token_ids))
            except BaseException:
                stream.synchronize()
                raise
    save_file({"hidden_states": hidden_states, "token_ids": pending.token_ids.contiguous()}, pending.filename)


class AscendHiddenStatesConnector(ExampleHiddenStatesConnector):
    """Use the example connector's scheduler, cache layout, locks and writer pool."""

    def _submit_async_write(self, pending: PendingSave) -> None:
        req_id = pending.req_id
        if req_id in self._req_futures:
            raise ValueError(f"Duplicate hidden-state export for {req_id}")
        assert self._kv_cache is not None
        lock_fd = self._lock_fds.pop(req_id, None)
        if self.use_lock and lock_fd is None:
            raise RuntimeError("Missing hidden-state writer lock from wait_for_save")
        try:
            if directory := os.path.dirname(pending.filename):
                os.makedirs(directory, exist_ok=True)
            ready = torch.npu.Event()
            ready.record()
            future = self._executor.submit(_export, self._kv_cache, pending, ready)
        except BaseException:
            if lock_fd is not None:
                os.close(lock_fd)
            raise
        if lock_fd is not None:
            # Also releases the pre-created lock if a queued export is cancelled.
            future.add_done_callback(lambda _: os.close(lock_fd))
        self._req_futures[req_id] = future

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str] | None, set[str] | None]:
        if not self._is_tp_rank_zero:
            return None, None
        if self.has_connector_metadata():
            metadata = self._get_connector_metadata()
            if isinstance(metadata, ExampleHiddenStatesConnectorMetadata):
                for pending in metadata.pending_saves:
                    self._submit_async_write(pending)

        # The worker can still be indexing the cache after submission. Keep KV
        # blocks until its future completes, including across empty polling steps.
        self._accumulated_finished_req_ids.update(finished_req_ids)
        sent = set()
        for req_id in list(self._accumulated_finished_req_ids):
            future = self._req_futures.get(req_id)
            if future is not None and not future.done():
                continue
            self._accumulated_finished_req_ids.discard(req_id)
            if future is None:
                # Aborted before a PendingSave was received.
                lock_fd = self._lock_fds.pop(req_id, None)
                if lock_fd is not None:
                    os.close(lock_fd)
                continue
            self._req_futures.pop(req_id)
            future.result()  # Propagate failed writes without reporting success.
            sent.add(req_id)
        return sent or None, None
