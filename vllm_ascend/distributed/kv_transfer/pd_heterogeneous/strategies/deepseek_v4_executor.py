# SPDX-License-Identifier: Apache-2.0
"""A2 INT8/BF16 to A5 packed KV conversion, isolated from homogeneous DMA.

The connector owns handshakes and request completion. This helper owns only
the conversion staging buffers and kernels; returning means all queued writes
have consumed their staging buffers.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
from vllm.logger import logger

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.layout_compatibility import KVCacheConverter
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging_config import DEFAULT_STAGING_BATCH_BLOCKS

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.transfer_contract import KVCacheTensorLayout

    class _TransferReader(Protocol):
        def batch_transfer_sync_read(
            self, session_id: str, local_addrs: list[int], remote_addrs: list[int], lengths: list[int], /
        ) -> int: ...


DSA_CANONICAL_KV_DIM = 512
INDEXER_KEY_DIM = 128
COMPRESSOR_STATE_ELEMENT_BYTES = 4
# Bytes staged per token: the BF16 canonical row plus the INT8 indexer key and
# its FP16 scale.  This is the upper bound of both conversion branches, and the
# staging workspace is sized from it.
STAGING_ROW_BYTES = DSA_CANONICAL_KV_DIM * 2 + INDEXER_KEY_DIM + 2


def state_transfer_span(
    layout: KVCacheTensorLayout,
    local_cache: torch.Tensor,
    remote_base: int,
    remote_block: int,
    remote_offset: int,
    local_block: int,
    local_offset: int,
    token_count: int,
) -> tuple[int, int, int]:
    """Copy FP32 compressor state rows, preserving padded physical page strides."""
    if layout.dtype != "torch.float32" or str(local_cache.dtype) != layout.dtype:
        raise RuntimeError(f"Incompatible compressor state dtype for {layout.name}")
    local_shape = tuple(local_cache.shape)
    local_stride = tuple(local_cache.stride())
    if len(layout.shape) < 3 or tuple(layout.shape[2:]) != local_shape[2:]:
        raise RuntimeError(f"Incompatible compressor state shape for {layout.name}")
    row_elements = math.prod(layout.shape[2:])
    # Only contiguous rows can be copied as one DMA span. Page padding is legal.
    for shape, stride in ((layout.shape, layout.stride), (local_shape, local_stride)):
        expected = 1
        for dim in range(len(shape) - 1, 0, -1):
            if stride[dim] != expected:
                raise RuntimeError(f"Non-contiguous compressor state rows for {layout.name}")
            expected *= shape[dim]
        if stride[0] < expected:
            raise RuntimeError(f"Overlapping compressor state pages for {layout.name}")
    if not (
        0 <= remote_block < layout.shape[0]
        and 0 <= local_block < local_shape[0]
        and 0 <= remote_offset < layout.shape[1]
        and 0 <= local_offset < local_shape[1]
        and 0 < token_count <= min(layout.shape[1] - remote_offset, local_shape[1] - local_offset)
    ):
        raise RuntimeError(f"Compressor state span is out of bounds for {layout.name}")
    remote_addr = (
        remote_base
        + layout.offset
        + (remote_block * layout.stride[0] + remote_offset * layout.stride[1]) * COMPRESSOR_STATE_ELEMENT_BYTES
    )
    local_addr = (
        local_cache.data_ptr()
        + (local_block * local_stride[0] + local_offset * local_stride[1]) * COMPRESSOR_STATE_ELEMENT_BYTES
    )
    return local_addr, remote_addr, token_count * row_elements * COMPRESSOR_STATE_ELEMENT_BYTES


def iter_block_token_spans(
    remote_block_ids: list[int],
    local_block_ids: list[int],
    remote_block_size: int,
    local_block_size: int,
) -> Iterator[tuple[int, int, int, int, int]]:
    """Map ordered physical block lists through their logical token spans."""
    if remote_block_size <= 0 or local_block_size <= 0:
        raise ValueError("KV block sizes must be positive")
    transfer_tokens = min(
        len(remote_block_ids) * remote_block_size,
        len(local_block_ids) * local_block_size,
    )
    # FIX 20260929: head-alignment (was tail-alignment). When P/D block sizes differ
    # (group 5: A2=32 vs A5=16), tail-alignment skipped the first valid tokens and
    # shifted every KV slot, corrupting accuracy. local slot i must hold prompt
    # token i, so both positions must start at 0.
    remote_pos = 0
    local_pos = 0
    remaining = transfer_tokens
    while remaining:
        remote_index, remote_offset = divmod(remote_pos, remote_block_size)
        local_index, local_offset = divmod(local_pos, local_block_size)
        token_count = min(
            remaining,
            remote_block_size - remote_offset,
            local_block_size - local_offset,
        )
        yield (
            remote_block_ids[remote_index],
            remote_offset,
            local_block_ids[local_index],
            local_offset,
            token_count,
        )
        remote_pos += token_count
        local_pos += token_count
        remaining -= token_count


@dataclass(frozen=True)
class DeepSeekV4PeerPayload:
    """Physical peer layout captured by the connector under its metadata lock."""

    base_addrs: list[int]
    block_strides: list[int]
    tensor_layouts: list[KVCacheTensorLayout]
    group_block_sizes: list[int]
    transfer_port: int


@dataclass
class _StagingBufferState:
    storage: torch.Tensor
    ready_event: Any | None = None
    stream: Any | None = None


class DeepSeekV4CacheMaterializer(KVCacheConverter):
    """Convert peer KV layouts while keeping staging reuse safe and batched."""

    def __init__(
        self,
        engine: _TransferReader,
        kv_caches: dict[str, Any],
        group_block_sizes: list[int],
        staging_buffer: torch.Tensor | list[torch.Tensor],
        batch_blocks: int = DEFAULT_STAGING_BATCH_BLOCKS,
    ) -> None:
        self.engine = engine
        self.kv_caches = kv_caches
        self.group_block_sizes = group_block_sizes
        buffers = list(staging_buffer) if isinstance(staging_buffer, (list, tuple)) else [staging_buffer]
        if not buffers:
            raise ValueError("At least one heterogeneous staging buffer is required")
        if batch_blocks < 1:
            raise ValueError(f"batch_blocks must be positive, got {batch_blocks}")
        self.heterogeneous_staging_buffers = buffers
        self.heterogeneous_staging_buffer = buffers[0]
        self._batch_blocks = batch_blocks
        self._validate_staging_capacity(buffers)
        # The free list is guarded by a condition so that a thread waiting for
        # a buffer never owns one, and so that every released buffer wakes a
        # waiter.
        self._staging_condition = threading.Condition()
        self._staging_free: list[_StagingBufferState] = []
        for buffer in buffers:
            stream = torch.npu.Stream() if len(buffers) > 1 else None
            self._staging_free.append(_StagingBufferState(buffer, stream=stream))
        self._staging_lock = threading.Lock()
        self._event_query_unsupported_logged = False

    def _validate_staging_capacity(self, buffers: list[torch.Tensor]) -> None:
        """Reject a pool that cannot hold one batch, before any transfer runs.

        The workspace is sized by the adapter from the same batch size, so a
        mismatch here means the buffers and the conversion disagree; reading
        into an undersized buffer would silently corrupt the staging region.
        """
        if not self.group_block_sizes:
            return
        required = max(self.group_block_sizes) * self._batch_blocks * STAGING_ROW_BYTES
        smallest = min(int(buffer.numel()) for buffer in buffers)
        if required > smallest:
            raise ValueError(
                f"Heterogeneous staging buffer holds {smallest} bytes but one batch of "
                f"{self._batch_blocks} block(s) needs {required} bytes"
            )

    @staticmethod
    def _stream_context(stream: Any | None):
        return torch.npu.stream(stream) if stream is not None else nullcontext()

    def transfer(
        self,
        req_meta: dict[str, Any],
        peer: DeepSeekV4PeerPayload,
    ) -> None:
        if not peer.tensor_layouts or any(len(layout.group_ids) != 1 for layout in peer.tensor_layouts):
            raise RuntimeError("Heterogeneous conversion requires unambiguous per-group tensor layouts")
        if len(self.heterogeneous_staging_buffers) == 1:
            with self._staging_lock:
                self._transfer_deepseek_v4_groups_locked(req_meta, peer)
            return
        self._transfer_deepseek_v4_groups_locked(req_meta, peer)

    def _acquire_staging_buffer(self) -> _StagingBufferState:
        # The event protects a device-to-device writeback that was enqueued on
        # an NPU stream.  Mooncake's ``batch_transfer_sync_read`` is a host
        # submission whose return means that its RoCE DMA has finished writing
        # the device buffer.  A stream wait cannot delay that host submission,
        # so a buffer with an incomplete writeback event must still be waited
        # on before it is handed to Mooncake again.
        # Prefer a buffer whose preceding writeback has already completed, and
        # never own more than one buffer while waiting: pinning busy buffers in
        # a per-thread list would shrink the pool for concurrent transfers.
        wait_state: _StagingBufferState | None = None
        with self._staging_condition:
            while wait_state is None:
                for index, candidate in enumerate(self._staging_free):
                    event = candidate.ready_event
                    # ``None`` from ``_event_query`` means this platform cannot
                    # answer the query at all, which is not the same as "still
                    # running": both must block before the buffer is reused.
                    if event is None or self._event_query(event) is True:
                        del self._staging_free[index]
                        candidate.ready_event = None
                        return candidate
                if not self._staging_free:
                    # All buffers are owned by another transfer.  Block until
                    # one is released instead of spinning.
                    self._staging_condition.wait()
                    continue
                # Every queued buffer still has a pending writeback.  Take the
                # oldest released one, whose event is the closest to
                # completion, and wait on it outside the lock so the remaining
                # buffers stay available to concurrent transfers.
                wait_state = self._staging_free.pop(0)
        event = wait_state.ready_event
        if event is not None:
            event.synchronize()
            wait_state.ready_event = None
        return wait_state

    def _event_query(self, event: Any) -> bool | None:
        """Return ``True`` when the event is complete, ``False`` when it is
        still running, and ``None`` when this platform cannot answer at all.

        ``None`` must not be folded into ``False``: an unanswerable query turns
        every staging reuse into a blocking ``synchronize()``, so it is
        reported once instead of silently degrading the pool.
        """
        query = getattr(event, "query", None)
        if query is None:
            self._warn_event_query_unsupported("torch.npu.Event has no query()")
            return None
        try:
            return bool(query())
        except Exception:
            self._warn_event_query_unsupported("torch.npu.Event.query() raised")
            return None

    def _warn_event_query_unsupported(self, reason: str) -> None:
        if self._event_query_unsupported_logged:
            return
        self._event_query_unsupported_logged = True
        logger.warning(
            "Staging reuse event query is unavailable (%s); every staging buffer reuse will block on synchronize()",
            reason,
        )

    def _batch_transfer_sync_read(
        self,
        session_id: str,
        local_addrs: list[int],
        remote_addrs: list[int],
        lengths: list[int],
    ) -> int:
        # Do not replace this with ``current_stream().wait_event``.  The
        # deployed Mooncake binding exposes ``batch_transfer_async_read`` only
        # as a batch-id API and has no Ascend stream/event argument.  Its
        # synchronous read is therefore the device-buffer visibility fence.
        ret = self.engine.batch_transfer_sync_read(session_id, local_addrs, remote_addrs, lengths)
        return ret

    @staticmethod
    def _record_ready_event(stream: Any | None = None) -> Any | None:
        target = stream if stream is not None else torch.npu.current_stream()
        try:
            event = torch.npu.Event()
            event.record(target)
            return event
        except Exception:
            # Returning ``None`` alone would mark the buffer immediately
            # reusable while its writeback kernel may still be running, so
            # block on the stream first and only then drop the event.
            logger.warning(
                "Failed to record a staging reuse event; synchronizing the stream instead",
                exc_info=True,
            )
            target.synchronize()
            return None

    def _release_staging_buffer(self, state: _StagingBufferState, writeback_submitted: bool) -> Any | None:
        # The event is recorded after the conversion/writeback kernel.  It is
        # used for safe staging-buffer reuse; it is deliberately not exposed
        # as the KV-ready signal because the request tracker is a host-side
        # scheduler boundary and no consumer NPU stream is available here.
        event = (
            self._record_ready_event(state.stream)
            if writeback_submitted and len(self.heterogeneous_staging_buffers) > 1
            else None
        )
        # The single-buffer path synchronizes explicitly immediately after
        # each fused conversion kernel.  Do not add a second sync here.
        state.ready_event = event
        with self._staging_condition:
            self._staging_free.append(state)
            self._staging_condition.notify()
        return event

    @staticmethod
    def _span_batches(
        spans: list[tuple[int, int, int, int, int]], max_tokens: int
    ) -> Iterator[list[tuple[int, int, int, int, int]]]:
        batch: list[tuple[int, int, int, int, int]] = []
        batch_tokens = 0
        for span in spans:
            if batch and batch_tokens + span[4] > max_tokens:
                yield batch
                batch = []
                batch_tokens = 0
            batch.append(span)
            batch_tokens += span[4]
        if batch:
            yield batch

    def _transfer_deepseek_v4_compressor_state(
        self,
        session_id: str,
        layouts: list[KVCacheTensorLayout],
        remote_base: int,
        spans: list[tuple[int, int, int, int, int]],
    ) -> None:
        local_addrs, remote_addrs, lengths = [], [], []
        for span in spans:
            for layout in layouts:
                cache = self.kv_caches.get(layout.name)
                if cache is None:
                    raise RuntimeError(f"Missing local compressor state cache: {layout.name}")
                if isinstance(cache, (tuple, list)):
                    if not 0 <= layout.tensor_index < len(cache):
                        raise RuntimeError(f"Invalid compressor state tensor index for {layout.name}")
                    cache = cache[layout.tensor_index]
                local_addr, remote_addr, length = state_transfer_span(
                    layout, cache, remote_base, span[0], span[1], span[2], span[3], span[4]
                )
                local_addrs.append(local_addr)
                remote_addrs.append(remote_addr)
                lengths.append(length)
        ret = self._batch_transfer_sync_read(session_id, local_addrs, remote_addrs, lengths)
        if ret < 0:
            raise RuntimeError(f"Mooncake compressor state transfer failed: ret={ret}")

    def _transfer_deepseek_v4_groups_locked(
        self,
        req_meta: dict[str, Any],
        peer: DeepSeekV4PeerPayload,
        batch_blocks: int | None = None,
    ) -> None:
        if batch_blocks is None:
            batch_blocks = self._batch_blocks
        remote_host = req_meta["remote_host"]
        remote_bases = peer.base_addrs
        remote_strides = peer.block_strides
        remote_layouts = peer.tensor_layouts
        remote_group_sizes = peer.group_block_sizes
        session_id = f"{remote_host}:{peer.transfer_port}"
        # A buffer can be reused several times in one request.  Once its old
        # event has been waited on, only the newest event can remain pending;
        # synchronizing every historical event artificially inflates the tail.
        pending_events: dict[int, Any] = {}
        skipped_mtp_layouts: set[str] = set()

        for group_id, (remote_ids, local_ids) in enumerate(
            zip(req_meta["remote_block_ids"], req_meta["local_block_ids"])
        ):
            if not remote_ids or not local_ids:
                continue
            if group_id >= len(remote_group_sizes) or group_id >= len(self.group_block_sizes):
                raise RuntimeError(f"Missing KV group block size metadata for group {group_id}")
            spans = list(
                iter_block_token_spans(
                    remote_ids,
                    local_ids,
                    remote_group_sizes[group_id],
                    self.group_block_sizes[group_id],
                )
            )
            max_tokens = self.group_block_sizes[group_id] * batch_blocks
            for batch_spans in self._span_batches(spans, max_tokens):
                batch_tokens = sum(span[4] for span in batch_spans)
                # Build the destination slots on the first buffer's stream and
                # connect the other per-buffer streams with a device event. This
                # avoids making each writeback stream wait for unrelated work on
                # the model's current stream.
                slots = None
                slots_ready_event = None
                slots_stream = None

                def ensure_slots(
                    buffer_state: _StagingBufferState,
                    group_id: int = group_id,
                    batch_spans: list[tuple[int, int, int, int, int]] = batch_spans,
                ) -> torch.Tensor:
                    nonlocal slots, slots_ready_event, slots_stream
                    if slots is None:
                        slot_ranges = [
                            torch.arange(
                                span[2] * self.group_block_sizes[group_id] + span[3],
                                span[2] * self.group_block_sizes[group_id] + span[3] + span[4],
                                dtype=torch.int32,
                                device=buffer_state.storage.device,
                            )
                            for span in batch_spans
                        ]
                        slots = slot_ranges[0] if len(slot_ranges) == 1 else torch.cat(slot_ranges)
                        slots_stream = buffer_state.stream
                        if slots_stream is not None:
                            slots_ready_event = torch.npu.Event()
                            slots_ready_event.record(slots_stream)
                    elif (
                        buffer_state.stream is not None
                        and buffer_state.stream is not slots_stream
                        and slots_ready_event is not None
                    ):
                        buffer_state.stream.wait_event(slots_ready_event)
                        slots.record_stream(buffer_state.stream)
                    return slots

                for region_index, remote_base in enumerate(remote_bases):
                    layouts = [
                        layout
                        for layout in remote_layouts
                        if layout.region_index == region_index and group_id in layout.group_ids
                    ]
                    if not layouts:
                        continue

                    # A producer may advertise draft cache layouts that the
                    # consumer did not instantiate. Skip only those MTP aliases;
                    # missing target-model caches would leave incomplete KV.
                    missing_layouts = [layout for layout in layouts if layout.name not in self.kv_caches]
                    missing_target_layouts = [
                        layout for layout in missing_layouts if not layout.name.startswith("mtp.")
                    ]
                    if missing_target_layouts:
                        names = sorted({layout.name for layout in missing_target_layouts})
                        raise RuntimeError(f"Remote target KV layouts have no matching local cache: {names}")
                    for layout in missing_layouts:
                        if layout.name not in skipped_mtp_layouts:
                            logger.info(
                                "Skipping remote MTP KV layout %s because consumer has no matching cache",
                                layout.name,
                            )
                            skipped_mtp_layouts.add(layout.name)
                    layouts = [layout for layout in layouts if layout.name in self.kv_caches]
                    if not layouts:
                        continue

                    state_layouts = [layout for layout in layouts if layout.dtype == "torch.float32"]
                    if state_layouts:
                        self._transfer_deepseek_v4_compressor_state(
                            session_id,
                            state_layouts,
                            remote_base,
                            batch_spans,
                        )
                    layouts_by_name: dict[str, list[KVCacheTensorLayout]] = {}
                    for layout in layouts:
                        if layout.dtype != "torch.float32":
                            layouts_by_name.setdefault(layout.name, []).append(layout)

                    for cache_name, cache_layouts in layouts_by_name.items():
                        if "indexer.k_cache" in cache_name:
                            quant_layouts = [layout for layout in cache_layouts if layout.dtype == "torch.int8"]
                            scale_layouts = [layout for layout in cache_layouts if layout.dtype == "torch.float16"]
                            if len(quant_layouts) != 1 or len(scale_layouts) != 1 or len(cache_layouts) != 2:
                                raise RuntimeError(f"Invalid INT8/FP16 indexer layout pair for {cache_name}")
                            quant_layout, scale_layout = quant_layouts[0], scale_layouts[0]
                            local_cache = self.kv_caches[cache_name]
                            if not isinstance(local_cache, (tuple, list)) or len(local_cache) not in (2, 3):
                                raise RuntimeError(f"Invalid A5 indexer cache components for {cache_name}")
                            if len(local_cache) == 3:
                                packed_indexer_cache = local_cache[2]
                            else:
                                key_cache, scale_cache = local_cache
                                # Same packed-page ABI as
                                # vllm_ascend.attention.utils.combine_cache_components:
                                # the int8 rows and their fp16 scales are strided
                                # views into the same physical pages, with the
                                # scales starting right behind the first page's
                                # rows.  Any other layout would make the alias
                                # below read unrelated memory, so fail instead.
                                if (
                                    key_cache.untyped_storage().data_ptr() != scale_cache.untyped_storage().data_ptr()
                                    or scale_cache.data_ptr() - key_cache.data_ptr()
                                    != math.prod(key_cache.shape[1:]) * key_cache.element_size()
                                    or key_cache.stride(0) * key_cache.element_size()
                                    != scale_cache.stride(0) * scale_cache.element_size()
                                ):
                                    raise RuntimeError(
                                        f"Indexer key/scale components are not packed page views for {cache_name}"
                                    )
                                packed_shape = (
                                    *key_cache.shape[:-1],
                                    key_cache.shape[-1]
                                    + scale_cache.shape[-1] * scale_cache.element_size() // key_cache.element_size(),
                                )
                                packed_inner_strides = tuple(
                                    math.prod(packed_shape[dim + 1 :]) for dim in range(1, len(packed_shape))
                                )
                                packed_indexer_cache = torch.as_strided(
                                    key_cache,
                                    packed_shape,
                                    (key_cache.stride(0), *packed_inner_strides),
                                    storage_offset=key_cache.storage_offset(),
                                )
                            buffer_state = self._acquire_staging_buffer()
                            staging = buffer_state.storage
                            canonical_capacity = max_tokens * DSA_CANONICAL_KV_DIM * torch.bfloat16.itemsize
                            canonical_storage = staging[:canonical_capacity]
                            raw_storage = staging[canonical_capacity:]
                            writeback_submitted = False
                            try:
                                segment_addrs = [
                                    remote_base + span[0] * remote_strides[region_index] for span in batch_spans
                                ]
                                quant_bytes = batch_tokens * 128
                                scale_bytes = batch_tokens * torch.float16.itemsize
                                local_addrs: list[int] = []
                                remote_addrs: list[int] = []
                                lengths: list[int] = []
                                quant_cursor = 0
                                for segment_addr, span in zip(segment_addrs, batch_spans):
                                    local_addrs.append(raw_storage.data_ptr() + quant_cursor)
                                    remote_addrs.append(segment_addr + quant_layout.offset + span[1] * 128)
                                    lengths.append(span[4] * 128)
                                    quant_cursor += span[4] * 128
                                scale_cursor = 0
                                for segment_addr, span in zip(segment_addrs, batch_spans):
                                    local_addrs.append(raw_storage.data_ptr() + quant_bytes + scale_cursor)
                                    remote_addrs.append(segment_addr + scale_layout.offset + span[1] * 2)
                                    lengths.append(span[4] * 2)
                                    scale_cursor += span[4] * 2
                                ret = self._batch_transfer_sync_read(session_id, local_addrs, remote_addrs, lengths)
                                if ret < 0:
                                    raise RuntimeError(f"Mooncake indexer span transfer failed, ret={ret}")
                                quant = raw_storage[:quant_bytes].view(torch.int8).view(batch_tokens, 1, 128)
                                scale = (
                                    raw_storage[quant_bytes : quant_bytes + scale_bytes]
                                    .view(torch.float16)
                                    .view(batch_tokens, 1, 1)
                                )
                                canonical = (
                                    canonical_storage[: batch_tokens * 128 * torch.bfloat16.itemsize]
                                    .view(torch.bfloat16)
                                    .view(batch_tokens, 128)
                                )
                                with self._stream_context(buffer_state.stream):
                                    slots = ensure_slots(buffer_state)
                                    canonical.copy_(
                                        quant.to(torch.float32).view(batch_tokens, 128)
                                        * scale.to(torch.float32).view(batch_tokens, 1)
                                    )
                                    torch.ops._C_ascend.indexer_compress_epilog_v2(
                                        indexer_compress_cache=packed_indexer_cache.view(torch.uint8),
                                        x=canonical,
                                        slot_mapping=slots,
                                        layout=2,
                                    )
                                writeback_submitted = True
                                if len(self.heterogeneous_staging_buffers) == 1:
                                    torch.npu.current_stream().synchronize()
                            finally:
                                event = self._release_staging_buffer(buffer_state, writeback_submitted)
                                if event is not None:
                                    pending_events[id(buffer_state)] = event
                            continue

                        bf16_layouts = [layout for layout in cache_layouts if layout.dtype == "torch.bfloat16"]
                        if len(bf16_layouts) != 1 or len(cache_layouts) != 1:
                            raise RuntimeError(f"Unsupported remote KV layouts for {cache_name}: {cache_layouts}")
                        bf16_layout = bf16_layouts[0]
                        local_value = self.kv_caches[cache_name]
                        if isinstance(local_value, (tuple, list)):
                            tensor_index = bf16_layout.tensor_index if bf16_layout.tensor_index >= 0 else 0
                            if not 0 <= tensor_index < len(local_value):
                                raise RuntimeError(f"Invalid local tensor index for {cache_name}")
                            local_cache = local_value[tensor_index]
                        else:
                            local_cache = local_value
                        row_bytes = math.prod(bf16_layout.shape[2:]) * torch.bfloat16.itemsize
                        if row_bytes != DSA_CANONICAL_KV_DIM * torch.bfloat16.itemsize:
                            raise RuntimeError(
                                f"Unsupported BF16 DSA source row width for {cache_name}: remote={row_bytes}"
                            )
                        if str(local_cache.dtype) == "torch.bfloat16":
                            local_row_bytes = math.prod(local_cache.shape[2:]) * local_cache.element_size()
                            if local_row_bytes != row_bytes:
                                raise RuntimeError(
                                    f"BF16 cache row width mismatch for {cache_name}: "
                                    f"remote={row_bytes}, local={local_row_bytes}"
                                )
                            if str(bf16_layout.dtype) != str(local_cache.dtype):
                                raise RuntimeError(f"BF16 cache dtype mismatch for {cache_name}")
                            local_addrs = []
                            remote_addrs = []
                            lengths = []
                            for segment_addr, span in zip(
                                [remote_base + item[0] * remote_strides[region_index] for item in batch_spans],
                                batch_spans,
                            ):
                                if local_cache.stride(1) != math.prod(local_cache.shape[2:]):
                                    raise RuntimeError(f"Non-contiguous local BF16 cache rows for {cache_name}")
                                local_addrs.append(
                                    local_cache.data_ptr()
                                    + (span[2] * local_cache.stride(0) + span[3] * local_cache.stride(1)) * 2
                                )
                                remote_addrs.append(segment_addr + bf16_layout.offset + span[1] * row_bytes)
                                lengths.append(span[4] * row_bytes)
                            ret = self._batch_transfer_sync_read(session_id, local_addrs, remote_addrs, lengths)
                            if ret < 0:
                                raise RuntimeError(f"Mooncake BF16 direct span transfer failed, ret={ret}")
                            continue

                        if str(local_cache.dtype) != "torch.float8_e4m3fn":
                            raise RuntimeError(
                                f"Unsupported local cache dtype for BF16 conversion {cache_name}: {local_cache.dtype}"
                            )
                        buffer_state = self._acquire_staging_buffer()
                        staging = buffer_state.storage
                        canonical_storage = staging[: max_tokens * row_bytes]
                        writeback_submitted = False
                        try:
                            local_addrs = []
                            remote_addrs = []
                            lengths = []
                            canonical_cursor = 0
                            segment_addrs = [
                                remote_base + span[0] * remote_strides[region_index] for span in batch_spans
                            ]
                            for segment_addr, span in zip(segment_addrs, batch_spans):
                                local_addrs.append(canonical_storage.data_ptr() + canonical_cursor)
                                remote_addrs.append(segment_addr + bf16_layout.offset + span[1] * row_bytes)
                                lengths.append(span[4] * row_bytes)
                                canonical_cursor += span[4] * row_bytes
                            ret = self._batch_transfer_sync_read(session_id, local_addrs, remote_addrs, lengths)
                            if ret < 0:
                                raise RuntimeError(f"Mooncake BF16 span transfer failed, ret={ret}")
                            canonical = (
                                canonical_storage[: batch_tokens * row_bytes]
                                .view(torch.bfloat16)
                                .view(batch_tokens, DSA_CANONICAL_KV_DIM)
                            )
                            with self._stream_context(buffer_state.stream):
                                slots = ensure_slots(buffer_state)
                                torch.ops.cann_ops_transformer.kv_compress_epilog(
                                    cache=local_cache.view(torch.uint8),
                                    x=canonical,
                                    slot_mapping=slots,
                                    quant_group_size=64,
                                    quant_mode="fp8_bf16",
                                    round_scale=True,
                                    x_scale=1.0,
                                )
                            writeback_submitted = True
                            if len(self.heterogeneous_staging_buffers) == 1:
                                torch.npu.current_stream().synchronize()
                        finally:
                            event = self._release_staging_buffer(buffer_state, writeback_submitted)
                            if event is not None:
                                pending_events[id(buffer_state)] = event

        # ``update_done_task_count`` is called by the owning receiver thread
        # after this method returns.  Until Mooncake exposes an Ascend stream
        # dependency, the host event wait below is the only ordering that
        # covers both the conversion stream and a potentially different
        # scheduler/attention stream.  Enqueuing ``wait_event`` on the current
        # stream alone would be a no-op when the event was recorded there and
        # could mark KV ready before another consumer stream observes it.
        for event in pending_events.values():
            if self._event_query(event) is True:
                continue
            event.synchronize()
