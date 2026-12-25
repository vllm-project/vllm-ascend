# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Rank-local URMA plan publication and dual-port CCU payload prefetch."""

from __future__ import annotations

import ctypes
import mmap
from importlib import import_module

import torch

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES

_HEADER = 64


def _eligible(leader) -> bool:
    runtime = leader.runtime
    group = runtime.index_group
    return (
        runtime is group.leader
        and not leader.draft_layer
        and len(group.followers) == 3
        and all(
            member.kv_dtype == torch.float8_e4m3fn
            and member.row_width == C8_ROW_BYTES
            and getattr(member, "rows_per_unit", 1) == 1
            for member in (runtime, *group.followers)
        )
    )


class CcuGroup:
    def __init__(self, owner, leader):
        self.owner = owner
        self.leader = leader
        runtime = leader.runtime
        shared = runtime.index_group.shared_topk
        self.capacity = shared.swap_host_physical_rows.numel()
        size = _HEADER + 8 * self.capacity
        if not self.capacity or size >= 2**31:
            raise ValueError("Invalid HiSparse CCU plan capacity")
        # A separate cache line carries the low byte of the generation. One
        # outstanding plan per group makes wraparound unambiguous.
        mailbox = owner.mailbox(size + _HEADER)
        self.plan = torch.zeros(size // 8, dtype=torch.int64, device=runtime.device)
        self.ready = torch.zeros((3, 8), dtype=torch.int64, device=runtime.device)
        owner.engine.add_group(mailbox, self.plan.data_ptr(), self.capacity)
        for i, follower in enumerate(runtime.index_group.followers):
            host, hot = follower.host_cache, follower.hot.cache
            mapping = follower.cache_ops.host_mapping
            mapping.address_of(host)
            if not host.is_contiguous() or hot.stride(1) != C8_ROW_BYTES or hot.stride(2) != 1:
                raise ValueError("CCU requires dense FP8 HiSparse rows")
            slab = hot.untyped_storage()
            owner.engine.add_layer(
                mapping.host_address,
                mapping.nbytes,
                host.data_ptr(),
                host.size(0),
                slab.data_ptr(),
                slab.nbytes(),
                hot.data_ptr(),
                hot.size(0),
                hot.stride(0),
                hot.size(1),
                self.ready[i].data_ptr(),
            )

        def descriptor(dst, length):
            return (
                torch.tensor([self.plan.data_ptr()], dtype=torch.int64, device=runtime.device),
                torch.tensor([dst], dtype=torch.int64, device=runtime.device),
                torch.tensor([length], dtype=torch.int32, device=runtime.device),
                torch.ones(1, dtype=torch.int32, device=runtime.device),
            )

        self.body = descriptor(mailbox + _HEADER, _HEADER)
        self.flag = descriptor(mailbox, 1)

    def gather(self, index, host_rows, hot_rows, counts):
        # Older Core releases store the forward state directly on the handle.
        state = getattr(self.leader, "forward", self.leader)
        if not state.prefetch_decode_group or getattr(state, "microbatch", False):
            return False
        stream = torch.npu.current_stream().npu_stream
        if index == 0:
            rows, cols = host_rows.shape
            if rows * cols > self.capacity or hot_rows.shape != host_rows.shape or counts.shape != (rows,):
                raise ValueError("Unexpected HiSparse CCU plan geometry")
            for tensor in (host_rows, hot_rows, counts):
                if tensor.dtype != torch.int32 or tensor.device != self.plan.device or not tensor.is_contiguous():
                    raise ValueError("Expected contiguous NPU int32 HiSparse indices")
            self.owner.native.pack(
                stream,
                self.plan.data_ptr(),
                self.body[2].data_ptr(),
                counts.data_ptr(),
                host_rows.data_ptr(),
                hot_rows.data_ptr(),
                rows,
                cols,
            )
            for descriptor in (self.body, self.flag):
                rc = self.owner.arena.sparse_copy(*descriptor, self.plan.device)
                if rc not in (None, 0):
                    raise RuntimeError(f"HiSparse URMA plan transfer failed with status {rc}")
        # The leader can compute independently. Core records each follower's
        # event after this wait on the group's copy stream.
        self.owner.native.wait(stream, self.plan.data_ptr(), self.ready[index].data_ptr())
        return True


class CcuPrefetch:
    """Own all registrations until the connector unbinds its caches."""

    @classmethod
    def bind(cls, handles):
        leaders = [handle for handle in handles if _eligible(handle)]
        if not leaders:
            return None
        owner = cls()
        try:
            for leader in leaders:
                group = CcuGroup(owner, leader)
                for index, follower in enumerate(leader.runtime.index_group.followers):
                    ops = follower.cache_ops
                    owner.bindings.append(ops)
                    ops.ccu_prefetch = (group, index)
            owner.engine.start()
            return owner
        except Exception:
            owner.close()
            raise

    def __init__(self):
        from memfabric_hybrid import offload

        self.native = import_module("_hisparse_ccu")
        self.engine = self.native.Prefetch()
        self.bindings = []
        self.allocations = []
        cfg = offload.OffloadConfig()
        cfg.device_id = torch.npu.current_device()
        cfg.scene = offload.Scene.LOCAL
        if hasattr(cfg, "executor"):
            cfg.executor = offload.Offload.Executor.AICPU
        cfg.reserve_size = cfg.alloc_size = 1 << 30
        cfg.flags = 0
        self.arena = offload.Offload()
        if self.arena.initialize(cfg):
            raise RuntimeError("HiSparse MemFabric LOCAL initialization failed")

    def mailbox(self, size):
        raw = self.arena.malloc(size + mmap.PAGESIZE)
        if not raw:
            raise MemoryError("HiSparse CCU mailbox allocation failed")
        self.allocations.append(raw)
        address = (raw + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        if self.arena.host_register(address):
            raise RuntimeError("HiSparse URMA mailbox registration failed")
        ctypes.memset(address, 0, size)
        return address

    def close(self):
        torch.npu.synchronize()
        # Join the poller before releasing device tensors, registrations or mailboxes.
        del self.engine
        for ops in self.bindings:
            ops.ccu_prefetch = None
        for ptr in self.allocations:
            self.arena.free(ptr)
        self.arena.uninitialize()
