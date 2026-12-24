# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Split HiSparse selection and asynchronous eviction for fused decode."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import get_current_hardware_profile

if TYPE_CHECKING:
    from vllm_ascend.hisparse.fused_ops import AscendHiSparseFusedOps

_MAX_ROUTES = 4
_MAX_SLOTS = 32768
_CANDIDATES = 1024


class EvictionStream:
    """Share scratch across sequential selectors, retaining each group's maps.

    QLIH and all Copy-SFA consumers execute on the model stream. FE reads
    QLIH's entire copy-list storage (including the hot-key suffix) on its
    own stream. The next selector must join FE before reusing scores, even
    if it belongs to a different group. Each graph closes its own fork.
    """

    def __init__(
        self, device: torch.device, max_reqs: int, request_state_indices: torch.Tensor, index_dtype: torch.dtype
    ) -> None:
        self.index_dtype = index_dtype
        self.request_state_indices = request_state_indices
        self.stream = torch.npu.Stream()
        self.device = device
        self.max_reqs = max_reqs
        self.epochs = torch.zeros(max_reqs + 1, device=device, dtype=torch.int32)
        self.epochs[-1] = -1  # Unbound graph rows share this sink.
        self.generation = 0
        self.scores: dict[int, torch.Tensor] = {}
        self.snapshot = torch.empty((max_reqs, 8), device=device, dtype=torch.int32)
        self.pending: Any = None

    def prepare_dummy(self) -> None:
        # The connector normally stages this shared tensor before graph replay.
        # An idle DP rank runs with the connector disabled. Leave all synthetic
        # queries unbound, without changing live pool ownership or generations.
        self.request_state_indices.fill_(-1)

    def admit(self, rows: torch.Tensor) -> None:
        # Admissions run outside capture, after the previous graph has joined.
        # Keep IDs in pool order. QLIH gathers the generation by pool row.
        self.generation = self.generation % 0x7FFFFFFF + 1
        self.epochs.index_fill_(0, rows, self.generation)

    def score_buffer(self, width: int) -> torch.Tensor:
        if width not in self.scores:
            self.scores[width] = torch.empty(
                (self.max_reqs, _MAX_ROUTES, width), device=self.device, dtype=torch.uint16
            )
        return self.scores[width]

    def join(self) -> None:
        if self.pending is not None:
            torch.npu.current_stream().wait_event(self.pending)
            self.pending = None


class QlihFeGroup:
    """State for one index group, including a separate group for MTP step 0."""

    def __init__(self, worker: EvictionStream, hot_slots: int) -> None:
        if not 0 < hot_slots <= _MAX_SLOTS or hot_slots % 32:
            raise ValueError(f"QLIH requires a multiple of 32 hot slots in [32, {_MAX_SLOTS}], got {hot_slots}")
        self.worker = worker
        pool = worker.max_reqs + 1
        device = worker.device
        self.reverse = torch.full((pool, hot_slots), -1, dtype=torch.int32, device=device)
        self.state = torch.zeros((pool, 4), dtype=torch.int32, device=device)
        self.candidates = torch.empty((pool, _CANDIDATES), dtype=torch.int32, device=device)
        self.counts = torch.zeros(pool, dtype=torch.int32, device=device)
        self.bitmap = torch.zeros((pool, hot_slots // 32), dtype=torch.int32, device=device)
        self.eager_events = (torch.npu.Event(), torch.npu.Event())
        self.capture_events: list[tuple[Any, Any]] = []

    def select(self, native: Any, args: dict[str, Any]) -> None:
        worker = self.worker
        batch = args["req_pool_entries"].numel()
        if args["query"].shape[0] > _MAX_ROUTES * batch:
            raise ValueError("HiSparse QLIH supports at most four query tokens per request")
        worker.join()
        pool = args["cache_slots_pool"]
        scores = worker.score_buffer(pool.shape[1])[:batch]
        snap = worker.snapshot[:batch]
        native.hisparse_fused_quant_lightning_indexer_hit(
            **args,
            req_epochs=worker.epochs,
            row_state=self.state,
            evict_slots=self.candidates,
            evict_counts=self.counts,
            used_slot_bitmap=self.bitmap,
            slot_src_pool=self.reverse,
            score_keys=scores,
            snapshot=snap,
        )
        if torch.npu.is_current_stream_capturing():
            ready, done = torch.npu.Event(), torch.npu.Event()
            self.capture_events.append((ready, done))
        else:
            ready, done = self.eager_events
        ready.record(torch.npu.current_stream())
        with torch.npu.stream(worker.stream):
            worker.stream.wait_event(ready)
            try:
                native.hisparse_find_evict(
                    snap,
                    scores,
                    self.bitmap,
                    args["miss_src_ids"],
                    args["miss_dst_slots"],
                    args["miss_counts"],
                    pool,
                    self.reverse,
                    self.state,
                    self.candidates,
                    self.counts,
                )
            finally:
                done.record(worker.stream)
                worker.pending = done


def bind_qlih_fe(layers: dict[str, Any]) -> EvictionStream:
    """Bind after Core has assigned the real hot tables, before any capture."""
    variant = get_current_hardware_profile().hisparse_qlih_dtype
    if variant is None:
        raise RuntimeError("HiSparse QLIH is unavailable on this device")
    index_dtype = torch.int8 if variant == "int8" else torch.float8_e4m3fn
    worker = None
    groups = 0
    for name, layer in layers.items():
        cache = getattr(getattr(layer, "impl", None), "hisparse_cache", None)
        if cache is None:
            continue
        runtime = cache.runtime
        # Check the logical dtype on followers and draft layers too. Both C8
        # payload formats expose the same INT8 byte view to Copy-SFA.
        if index_dtype == torch.int8 and runtime.kv_dtype != torch.int8:
            raise ValueError(f"A3 HiSparse QLIH requires an INT8 KV cache at {name}")
        ops: AscendHiSparseFusedOps | None = getattr(runtime.cache_ops, "fused", None)
        if ops is None or runtime.hot_block_table is None:
            raise RuntimeError(f"HiSparse QLIH requires bound fused caches at {name}")
        if not runtime.is_group_leader:
            continue
        native = ops._load_native()
        for op in ("hisparse_fused_quant_lightning_indexer_hit", "hisparse_find_evict"):
            if not hasattr(native, op):
                raise RuntimeError(f"Missing {op}. Rebuild the HiSparse operators and extension.")
        if worker is None:
            worker = EvictionStream(ops.device, ops.max_num_reqs, runtime.request_state_indices, index_dtype)
        if runtime.request_state_indices is None or runtime.request_state_indices is not worker.request_state_indices:
            raise RuntimeError("HiSparse QLIH requires a shared request state mapping across all groups")
        if ops.max_num_reqs != worker.max_reqs or ops.device != worker.device or ops.qlih_fe is not None:
            raise RuntimeError(f"HiSparse QLIH requires independent groups with matching request capacity at {name}")
        ops.qlih_fe = QlihFeGroup(worker, runtime.hot_block_table.shape[1] * runtime.hot.block_size)
        groups += 1
    if worker is None:
        raise RuntimeError("HiSparse QLIH found no bound index group")
    label = "A3 INT8" if index_dtype == torch.int8 else "A5"
    logger.info("[hisparse] %s QLIH + asynchronous FE enabled for %d index groups", label, groups)
    return worker
