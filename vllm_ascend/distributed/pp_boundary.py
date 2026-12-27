# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""One persistent activation send slot per PP link for every forward."""

from __future__ import annotations

import copy
from collections import deque
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.parallel_state import get_world_group
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator


class PPBoundaryTransport:
    """Keep the original Gloo metadata and TP slicing, isolate HCCL by edge."""

    def __init__(self, pp: GroupCoordinator):
        from vllm_ascend.utils import create_hccl_pg_options

        self._groups: list[Any] = []
        self._pending: list[Any] = []
        self._slot: dict[str, torch.Tensor] = {}
        self._closing = False
        self.slot_memory_bytes = 0
        self._send_stream = None if pp.is_last_rank else torch.npu.Stream()
        self._recv_stream = None if pp.is_first_rank else torch.npu.Stream()
        # Private views preserve global peer IDs and the original CPU group.
        # Do not mutate the coordinator used by sampled-token broadcast.
        self._tx = copy.copy(pp)
        self._rx = copy.copy(pp)
        self._tx._pending_isends = deque()
        try:
            # All global ranks must create every pair in identical order, even
            # nonmembers. Do not assume PP ranks are contiguous (PCP / TP).
            # The upstream coordinator only exposes the local PP lane.
            # Exchange lanes on the world CPU group to obtain a stable global order.
            world = get_world_group()
            lanes: list[tuple[int, ...]] = [()] * world.world_size
            torch.distributed.all_gather_object(lanes, tuple(pp.ranks), group=world.cpu_group)
            for ranks in sorted(set(lanes)):
                for src, dst in zip(ranks, ranks[1:]):
                    name = f"pp_edge_{src}_{dst}"
                    pg = torch.distributed.new_group(
                        ranks=[src, dst], backend="hccl", pg_options=create_hccl_pg_options(name)
                    )
                    if pp.rank in (src, dst):
                        self._groups.append(pg)
                        view = self._tx if pp.rank == src else self._rx
                        view.device_group = pg
            if len(self._groups) != 2 - int(pp.is_first_rank) - int(pp.is_last_rank):
                raise RuntimeError("Incomplete PP edge group assignment")
        except Exception:
            self.close()
            raise
        logger.info("PP boundary overlap rank=%d PP=%s edge_groups=%d", pp.rank, pp.ranks, len(self._groups))

    def _drain(self) -> None:
        # Work.wait orders the CURRENT compute stream before storage reuse.
        # Include Gloo metadata here, never on the deferred step's entry.
        for handle in self._pending:
            handle.wait()
        self._pending = []
        # The private coordinator retains source views for fire-and-forget
        # callers. All its sends have now been explicitly waited.
        self._tx._pending_isends.clear()

    @torch.inference_mode()
    def reserve(self, model: Any, config: VllmConfig, device: torch.device) -> None:
        """Allocate the model's intermediate schema before profiling KV capacity."""
        if self._closing:
            raise RuntimeError("PP boundary transport is closing")
        if self._send_stream is None or self._slot:
            return
        from vllm_ascend.utils import get_pcp_profile_num_tokens

        scheduler = config.scheduler_config
        # PCP rounds per request, then pads to the busiest rank. Dividing the
        # global token budget by PCP size underallocates for ragged batches.
        capacity = get_pcp_profile_num_tokens(config, scheduler.max_num_batched_tokens, scheduler.max_num_seqs)
        make_tensors = getattr(model, "make_empty_intermediate_tensors", None)
        if not callable(make_tensors):
            raise ValueError("PP boundary overlap requires model.make_empty_intermediate_tensors")
        before = torch.npu.memory_allocated(device)
        slot = make_tensors(batch_size=capacity, dtype=config.model_config.dtype, device=device).tensors
        if not slot:
            raise ValueError("PP boundary overlap requires nonempty intermediate tensors")
        for key, buf in slot.items():
            if not isinstance(buf, torch.Tensor) or buf.ndim < 1 or not buf.is_contiguous():
                raise ValueError(f"Invalid PP send buffer layout for {key}")
        self.slot_memory_bytes = torch.npu.memory_allocated(device) - before
        self._slot = slot
        logger.info(
            "PP persistent send rank=%d capacity=%d slot_bytes=%d allocated_bytes=%d",
            self._tx.rank,
            capacity,
            sum(t.numel() * t.element_size() for t in self._slot.values()),
            self.slot_memory_bytes,
        )

    def recv(self, all_gather_group: GroupCoordinator | None):
        if self._closing:
            raise RuntimeError("PP boundary transport is closing")
        compute = torch.npu.current_stream()
        assert self._recv_stream is not None
        # Only post after a real scheduled forward. The model's existing
        # AsyncIntermediateTensors waits and gathers at first consumption.
        with torch.npu.stream(self._recv_stream):
            result = self._rx.irecv_tensor_dict(all_gather_group=all_gather_group)
            tensors = result[0]
            assert tensors is not None
            for value in tensors.values():
                if isinstance(value, torch.Tensor) and not value.is_cpu:
                    value.record_stream(compute)
        return result

    def _views(self, tensors: dict[str, Any]) -> dict[str, Any]:
        # Preserve dictionary order, non-tensor metadata and individual extents
        # (including model padding). Never silently truncate or convert dtype.
        result = {}
        for key, value in tensors.items():
            if not isinstance(value, torch.Tensor):
                result[key] = value
                continue
            buf = self._slot.get(key)
            if (
                buf is None
                or value.ndim < 1
                or value.shape[0] > buf.shape[0]
                or value.shape[1:] != buf.shape[1:]
                or value.dtype != buf.dtype
                or value.device != buf.device
            ):
                raise RuntimeError(
                    f"PP send slot mismatch for {key}: output={value.shape}/{value.dtype}/{value.device}, "
                    f"slot={None if buf is None else (buf.shape, buf.dtype, buf.device)}"
                )
            result[key] = buf[: value.shape[0]]
        return result

    @torch.inference_mode()
    def send(self, tensors: dict[str, Any], all_gather_group: GroupCoordinator | None) -> None:
        if self._closing:
            raise RuntimeError("PP boundary transport is closing")
        assert self._send_stream is not None
        views = self._views(tensors)
        # No wait on entry or on an empty scheduler step. Join the prior
        # Gloo/HCCL works on the producer stream just before overwriting.
        self._drain()
        for key, value in tensors.items():
            if isinstance(value, torch.Tensor):
                views[key].copy_(value)
        self._send_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(self._send_stream):
            self._pending = self._tx.isend_tensor_dict(views, all_gather_group=all_gather_group)

    def close(self) -> None:
        self._closing = True
        if not (self._groups or self._slot or self._pending):
            return
        errors: list[Exception] = []
        # Keep source storage and metadata alive until every wait and the
        # producer-stream sync confirm completion, even on a teardown error.
        for handle in self._pending:
            try:
                handle.wait()
            except Exception as exc:
                errors.append(exc)
        try:
            torch.npu.current_stream().synchronize()
        except Exception as exc:
            errors.append(exc)
        for group in reversed(self._groups.copy()):
            try:
                torch.distributed.destroy_process_group(group)
            except Exception as exc:
                errors.append(exc)
            else:
                self._groups.remove(group)
        if errors:
            for error in errors[1:]:
                logger.error("Additional PP transport shutdown error", exc_info=error)
            raise errors[0]
        self._pending.clear()
        self._tx._pending_isends.clear()
        self._slot.clear()
        self.slot_memory_bytes = 0
