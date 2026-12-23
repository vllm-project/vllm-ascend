#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Atlas A5 Echo decode runtime with two-stage o_proj + Prolog KV prefetch.

Integrates:
- Per-IndexShare-group EchoPlan / EchoGroup residency tracking (road2 / tiled / path2).
- CUTOFF_BIT-aware row packing & native-SFA-order slot restoration via
  ``vllm_ascend.ops.triton.ordered_pack``.
- Full (``kv_decode.paged_load``) and sliced (``kv_decode_split.paged_load_slice``)
  host-to-device MTE KV transfer.
- Two-stage non-MoE cross-layer history KV prefetch:
    Stage 1: pred layer ``self_attn.o_proj`` (post-quant, pre-MatMul)
    Stage 2: succ layer ``self_attn.fused_qkv_a_proj`` (post-quant, pre-MatMul)
  keeping CANN MegaMoE completely free of side-stream contention.
"""

from __future__ import annotations

import ctypes
import os
import re
from enum import IntEnum
from pathlib import Path
from typing import Any

import torch
from vllm.logger import logger

from vllm_ascend.ops.triton.ordered_pack import pack_rows, restore_slots

TOPK = 2048
CAPACITY = 8192
_LAYER_NUMBER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

# Fast-path guard checked by AscendW8A8MXFP8DynamicLinearMethod.apply so
# non-Echo runs incur a single global bool check with zero overhead.
_ACTIVE_ECHO_DECODE: EchoDecode | None = None


class EchoLoadSource(IntEnum):
    ALL_READY = 0
    HISTORY = 1
    DECODE_TAIL = 2
    DESCRIPTORS = 3


def set_active_echo_decode(echo: EchoDecode | None) -> None:
    global _ACTIVE_ECHO_DECODE
    _ACTIVE_ECHO_DECODE = echo


def get_active_echo_decode() -> EchoDecode | None:
    return _ACTIVE_ECHO_DECODE


def is_echo_split_prefetch_active() -> bool:
    return _ACTIVE_ECHO_DECODE is not None and _ACTIVE_ECHO_DECODE.split_prefetch_enabled


def workspace_elements(batch: int, width: int, capacity: int = CAPACITY) -> int:
    topk = TOPK
    elements = batch * (capacity + 5 + width * 3 * topk)
    elements = (elements + 7) & ~7
    elements += batch * (3 * ((capacity + 31) // 32) + 8) + 2 * batch
    elements = (elements + 7) & ~7
    elements += batch * (2 * capacity + 1)
    shard = 4 * (1 << capacity.bit_length()) + 2 * 64 * 256 + 256 + 8192
    return ((elements + 1) & ~1) + batch * shard


def load_echo_library(library: str | os.PathLike[str] | None = None) -> None:
    """Load the Echo planner custom operator library if not already registered."""
    if hasattr(torch.ops, "sparse_kv_plan_op") and (
        hasattr(torch.ops.sparse_kv_plan_op, "echo_lru_qli")
        or hasattr(torch.ops.sparse_kv_plan_op, "echo_lru")
    ):
        return
    lib_path = library or os.environ.get("KV_ROAD2_SO")
    if not lib_path:
        raise RuntimeError(
            "Echo decode requires torch.ops.sparse_kv_plan_op or KV_ROAD2_SO to be set."
        )
    path = Path(lib_path).resolve(strict=True)
    if str(path) not in torch.ops.loaded_libraries:
        torch.ops.load_library(str(path))


def _load_paged_load_libraries(*, need_slice: bool = False) -> None:
    if not hasattr(torch.ops, "kv_decode") or not hasattr(torch.ops.kv_decode, "paged_load"):
        custom_kernel = os.environ.get("KV_PAGED_LOAD_SO")
        if custom_kernel:
            ctypes.CDLL(str(custom_kernel), mode=ctypes.RTLD_GLOBAL)
        dispatcher = os.environ.get("KV_PAGED_DISPATCH_SO")
        if not dispatcher:
            raise RuntimeError(
                "Echo decode requires torch.ops.kv_decode.paged_load or KV_PAGED_DISPATCH_SO to be set."
            )
        if str(dispatcher) not in torch.ops.loaded_libraries:
            torch.ops.load_library(str(dispatcher))
    if need_slice and (
        not hasattr(torch.ops, "kv_decode_split")
        or not hasattr(torch.ops.kv_decode_split, "paged_load_slice")
    ):
        split_kernel = os.environ.get("KV_PLAN_SPLIT_KERNEL_SO")
        split_dispatch = os.environ.get("KV_PLAN_SPLIT_DISPATCH_SO")
        if not split_dispatch:
            raise RuntimeError(
                "Echo split prefetch requires torch.ops.kv_decode_split.paged_load_slice "
                "or KV_PLAN_SPLIT_DISPATCH_SO (and KV_PLAN_SPLIT_KERNEL_SO) to be set."
            )
        if split_kernel:
            ctypes.CDLL(str(split_kernel), mode=ctypes.RTLD_GLOBAL)
        if str(split_dispatch) not in torch.ops.loaded_libraries:
            torch.ops.load_library(str(split_dispatch))


def pack_decode_rows(
    indices: torch.Tensor,
    request_ids: torch.Tensor,
    token_to_req: torch.Tensor,
    query_ends: torch.Tensor,
    visible: torch.Tensor,
    pages: torch.Tensor,
    width: int,
    block_size: int,
    host_blocks: int,
    token_columns: int,
    path2: bool = False,
    *,
    gather_pages: bool = False,
):
    """Mask invalid pages and sort ragged causal query rows by request (unordered fallback)."""
    ends = query_ends.long()
    starts = torch.cat((ends.new_zeros(1), ends[:-1]))
    lengths = ends - starts
    n = indices.shape[0]
    batch = request_ids.shape[0]
    request = token_to_req.long().clamp(0, batch - 1)
    row = torch.arange(n, device=indices.device)
    lane = torch.arange(width, device=indices.device)
    source = starts[:, None] + lane
    actual = source.clamp(0, n - 1).flatten()
    live = (source < ends[:, None]) & (source < n) & (request_ids[:, None] != 0)
    live = live.flatten() & (
        token_to_req[actual] == torch.arange(batch, device=indices.device).repeat_interleave(width)
    )
    page = indices.long().div(block_size, rounding_mode="floor")
    column = page.clamp(0, pages.shape[1] - 1)
    if gather_pages:
        physical = pages.index_select(0, request).gather(1, column)
    else:
        physical = pages[request[:, None], column]
    valid = (
        (indices >= 0)
        & (indices < visible[:, None])
        & (indices < token_columns - 1)
        & (page < pages.shape[1])
        & (physical >= 0)
        & (physical < host_blocks)
        & (token_to_req[:, None] == request[:, None])
        & (request_ids[request, None] != 0)
        & (row[:, None] >= starts[request, None])
        & (row[:, None] < ends[request, None])
        & (lengths[request, None] <= width)
    )
    padding = 0 if path2 else token_columns
    masked = torch.where(valid, indices + 1 if path2 else indices, padding)
    packed = torch.where(live[:, None], masked[actual], padding)
    ordered, permutation = packed.sort(dim=-1)
    row_index = (request * width + row - starts[request]).clamp(0, batch * width - 1)
    return ordered, permutation, row_index, valid, starts, lengths


class EchoPlan:
    """Persistent per-IndexShare-group Echo residency planner."""

    def __init__(
        self,
        batch: int,
        width: int,
        token_columns: int,
        device: torch.device,
        library: str | None = None,
        *,
        capacity: int = CAPACITY,
        path2_library: str | None = None,
        bookkeeping_stream: Any = None,
    ):
        if not (1 <= batch <= 32 and 1 <= width <= 4 and 2 <= token_columns <= 1 << 24):
            raise ValueError("Echo requires B=1..32, P=1..4 and at most 2^24 token columns")
        if not width * TOPK <= capacity <= CAPACITY:
            raise ValueError("Echo capacity must hold all MTP rows and be at most 8192")
        self.path2 = path2_library is not None
        if self.path2 and width not in (1, 2, 4):
            raise ValueError("Path2 supports verify widths 1, 2 and 4")
        load_echo_library(path2_library or library)
        self.tiled = os.environ.get("KV_ECHO_TILED_BOOKKEEPING")
        self.book_stream = bookkeeping_stream
        if self.tiled == "side" and self.book_stream is None:
            self.book_stream = torch.npu.Stream(device=device)
        if self.book_stream is not None:
            self.book_ready, self.book_done = torch.npu.Event(), torch.npu.Event()
        self.capacity = capacity
        self.batch, self.width, self.token_columns = batch, width, token_columns
        i32 = dict(device=device, dtype=torch.int32)
        self.htd = torch.full(
            (batch, token_columns),
            torch.iinfo(torch.int32).max if self.path2 else -1,
            device=device,
            dtype=torch.int32 if self.path2 else torch.int16,
        )
        self.htd[:, 0] = 0
        self.dth = torch.full((batch, capacity + 1), torch.iinfo(torch.int32).max, **i32)
        self.lru = torch.zeros((batch, capacity + 8), **i32)
        self.free_slots = torch.zeros((batch, capacity + TOPK), **i32)
        self.free_slots[:, :capacity] = torch.arange(capacity, 0, -1, **i32)
        self.avail = torch.full((batch,), capacity, **i32)
        self.fifo = torch.ones((batch,), **i32)
        self.fresh = torch.ones((batch,), device=device, dtype=torch.uint8)
        self.spl = torch.full((batch,), token_columns, **i32)
        self.reset = torch.zeros_like(self.fresh)
        self.current_slots = torch.empty((batch * width, TOPK), **i32)
        self.buffers = dict(
            htd=self.htd,
            dth=self.dth,
            miss_count=torch.empty((batch,), **i32),
            miss_tokens=torch.empty((batch, width * TOPK), **i32),
            miss_slots=torch.empty((batch, width * TOPK), **i32),
        )
        self.workspace = torch.empty(workspace_elements(batch, width, capacity), **i32)

    def run_ordered(self, ordered: torch.Tensor, batch: int, *, defer_bookkeeping: bool = False) -> None:
        rows = slice(0, batch)
        out = self.buffers
        op = torch.ops.sparse_kv_plan_op.echo_lru if self.path2 else torch.ops.sparse_kv_plan_op.echo_lru_qli
        if self.tiled:
            op = torch.ops.sparse_kv_plan_op.echo_lru_qli_split
        op(
            ordered,
            self.spl[rows],
            self.reset[rows],
            self.htd[rows],
            self.dth[rows],
            self.lru[rows],
            self.free_slots[rows],
            self.avail[rows],
            self.fifo[rows],
            self.fresh[rows],
            self.current_slots[: batch * self.width],
            out["miss_count"][rows],
            out["miss_tokens"][rows],
            out["miss_slots"][rows],
            self.workspace,
            batch,
            False,
        )
        if self.tiled and not defer_bookkeeping:
            self.finish_bookkeeping(batch)

    def finish_bookkeeping(self, batch: int) -> None:
        rows = slice(0, batch)
        args = (
            self.lru[rows],
            self.free_slots[rows],
            self.avail[rows],
            self.fifo[rows],
            self.fresh[rows],
            self.buffers["miss_slots"][rows],
            self.workspace,
        )
        if self.book_stream is None:
            torch.ops.sparse_kv_plan_op.echo_tiled_bookkeeping(*args)
        else:
            self.book_ready.record(torch.npu.current_stream(self.htd.device))
            with torch.npu.stream(self.book_stream):
                self.book_stream.wait_event(self.book_ready)
                torch.ops.sparse_kv_plan_op.echo_tiled_bookkeeping(*args)
                self.book_done.record(self.book_stream)

    def join_bookkeeping(self) -> None:
        if self.book_stream is not None:
            torch.npu.current_stream(self.htd.device).wait_event(self.book_done)


class PagedPlanLoad:
    """Full and percentage-sliced paged H2D KV transfer driven by EchoPlan."""

    def __init__(
        self,
        *,
        block_size: int,
        host_blocks: int,
        k_bytes: int,
        v_bytes: int,
        blocks: int = 32,
        need_slice: bool = False,
    ):
        packed_c8 = v_bytes == 0 and k_bytes == 656
        if min(block_size, host_blocks, blocks) < 1 or (
            not packed_c8
            and any(not 32 <= size <= 1024 or size % 32 for size in (k_bytes, v_bytes))
        ):
            raise ValueError("invalid block geometry or split K/V row size")
        self.block_size = block_size
        self.host_blocks = host_blocks
        self.k_bytes = k_bytes
        self.v_bytes = v_bytes
        self.blocks = blocks
        _load_paged_load_libraries(need_slice=need_slice or packed_c8)

    def __call__(
        self,
        plan: EchoPlan,
        dvas: tuple[int, int],
        resident: tuple[torch.Tensor, torch.Tensor],
        pages: torch.Tensor,
        stable: torch.Tensor,
        lengths: torch.Tensor,
        source: EchoLoadSource,
    ) -> None:
        if self.v_bytes == 0:
            self.copy_slice(plan, dvas, resident, pages, stable, lengths, source, 0, 100, self.blocks)
            return
        if pages.stride(1) != 1:
            raise ValueError("paged load requires consecutive block indices")
        if min(dvas) <= 0:
            raise ValueError("paged load requires mapped Host K/V addresses")
        state = [
            plan.buffers["miss_count"],
            plan.buffers["miss_tokens"],
            plan.buffers["miss_slots"],
            pages,
            stable,
            lengths,
            plan.htd,
            plan.dth,
        ]
        geometry = [
            stable.numel(),
            plan.width * TOPK,
            resident[0].size(1),
            self.block_size,
            pages.stride(0),
            pages.size(1),
            self.host_blocks,
            self.k_bytes,
            self.v_bytes,
            plan.token_columns,
            int(source),
            self.blocks,
        ]
        torch.ops.kv_decode.paged_load(*resident, state, *dvas, geometry)

    def copy_slice(
        self,
        plan: EchoPlan,
        dvas: tuple[int, int],
        resident: tuple[torch.Tensor, torch.Tensor],
        pages: torch.Tensor,
        stable: torch.Tensor,
        lengths: torch.Tensor,
        source: EchoLoadSource,
        start_pct: int,
        end_pct: int,
        aivs: int,
    ) -> None:
        if pages.stride(1) != 1:
            raise ValueError("paged load slice requires consecutive block indices")
        if min(dvas) <= 0:
            raise ValueError("paged load slice requires mapped Host K/V addresses")
        state = [
            plan.buffers["miss_count"],
            plan.buffers["miss_tokens"],
            plan.buffers["miss_slots"],
            pages,
            stable,
            lengths,
            plan.htd,
            plan.dth,
        ]
        geometry = [
            stable.numel(),
            plan.width * TOPK,
            resident[0].size(1),
            self.block_size,
            pages.stride(0),
            pages.size(1),
            self.host_blocks,
            self.k_bytes,
            self.v_bytes,
            plan.token_columns,
            int(source),
            int(aivs),
            int(start_pct),
            int(end_pct),
        ]
        torch.ops.kv_decode_split.paged_load_slice(*resident, state, *dvas, geometry)


class EchoGroup:
    """One EchoPlan per IndexShare owner, shared by its successor layers."""

    def __init__(self, plan: EchoPlan, *, gather_pages: bool = False, ordered_input: bool = False):
        self.plan = plan
        self.gather_pages = gather_pages
        self.ordered_input = ordered_input
        device = plan.htd.device
        self.last_ids = torch.zeros(plan.batch, dtype=torch.long, device=device)
        self.direct: Any = None
        self.slots: torch.Tensor | None = None
        self.stable: torch.Tensor | None = None
        self.lengths: torch.Tensor | None = None

    def prepare(
        self,
        indices: torch.Tensor,
        req_ids: torch.Tensor,
        token_to_req: torch.Tensor,
        query_ends: torch.Tensor,
        stable_by_row: torch.Tensor,
        visible: torch.Tensor,
        pages: torch.Tensor,
        load: PagedPlanLoad,
    ) -> None:
        batch = req_ids.numel()
        plan = self.plan
        if batch > plan.batch:
            raise ValueError("decode batch exceeds the allocated Echo state")
        indices = indices.reshape(-1, TOPK)
        if self.ordered_input:
            floor = None
            if self.direct is not None:
                floor = self.direct.advance(req_ids, query_ends, stable_by_row, self.last_ids, plan)
            ordered, inverse = pack_rows(
                indices,
                req_ids,
                token_to_req,
                query_ends,
                visible,
                pages,
                plan.width,
                load.block_size,
                load.host_blocks,
                plan.token_columns,
                recent_floor=floor,
                capacity=plan.capacity,
            )
            if self.direct is None:
                starts = torch.cat((query_ends.new_zeros(1), query_ends[:-1])).long()
                lengths = query_ends - starts
            else:
                starts = None
                lengths = None
            permutation = None
            packed_row = None
            valid = None
        else:
            ordered, permutation, packed_row, valid, starts, lengths = pack_decode_rows(
                indices,
                req_ids,
                token_to_req,
                query_ends,
                visible,
                pages,
                plan.width,
                load.block_size,
                load.host_blocks,
                plan.token_columns,
                plan.path2,
                gather_pages=self.gather_pages,
            )
            inverse = None

        ids = self.last_ids[:batch]
        if self.direct is None:
            plan.reset[:batch].copy_(ids != req_ids)
            ids.copy_(req_ids)
        plan.run_ordered(ordered, batch)
        slots = plan.current_slots[: batch * plan.width]
        if self.ordered_input:
            assert inverse is not None
            self.slots = restore_slots(slots, inverse, token_to_req, query_ends, plan.width)
        else:
            assert permutation is not None and packed_row is not None and valid is not None
            restored = torch.empty_like(ordered).scatter_(1, permutation, slots - 1)
            self.slots = torch.where(valid, restored.index_select(0, packed_row), -1)
        if self.direct is not None:
            self.stable = self.lengths = self.direct.low[:batch]
        else:
            self.lengths = torch.where(req_ids != 0, lengths.clamp(0, plan.width), 0).int()
            self.stable = stable_by_row[starts.clamp(0, indices.shape[0] - 1)].clamp_min(0).int()


class EchoDecode:
    """Cross-layer Echo decode and two-stage o_proj + Prolog prefetch coordinator."""

    def __init__(self, manager: Any, device: torch.device):
        self.manager = manager
        self.device = device
        cfg = manager.sparse_kv_offload_config
        self.prefetch_mode: str = cfg.echo_prefetch_mode
        self.split_prefetch_enabled: bool = self.prefetch_mode == "split_oproj_prolog"
        self.megamoe_prefetch_enabled: bool = self.prefetch_mode == "megamoe"
        self.split_pct: int = int(cfg.oproj_split_pct)
        self.oproj_aivs: int = int(cfg.oproj_prefetch_aivs)
        self.prolog_aivs: int = int(cfg.prolog_prefetch_aivs)
        self.wait_oproj_after_matmul: bool = bool(cfg.wait_oproj_prefetch_after_matmul)
        self.ordered_input: bool = bool(cfg.use_ordered_indexer)
        env_direct = os.environ.get("KV_DIRECT_DECODE_SLOTS")
        self.direct_slots_enabled: bool = (
            env_direct == "1"
            if env_direct is not None
            else bool(getattr(cfg, "use_direct_decode_slots", True))
        )
        self.direct: Any = None
        if self.direct_slots_enabled:
            if not self.ordered_input:
                raise ValueError("Direct decode slots requires use_ordered_indexer=True")
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.direct_slots import (
                DirectKV,
                PackedDirectKV,
            )
            if manager.token_size_bytes_v == 0:
                self.direct = PackedDirectKV(manager, load_library=False)
            else:
                self.direct = DirectKV(manager)
        self.side = torch.npu.Stream(device=device) if self.prefetch_mode != "serial" else None

        host_blocks = manager.k_caches_cpu[0].size(0)
        # Synchronous owner-layer load runs alone on the main stream; use all 64 AIVs.
        self.owner_load_aivs: int = int(getattr(cfg, "owner_load_aivs", 64))
        self.load = PagedPlanLoad(
            block_size=manager.block_size,
            host_blocks=host_blocks,
            k_bytes=manager.token_size_bytes_k,
            v_bytes=manager.token_size_bytes_v,
            blocks=self.owner_load_aivs,
            need_slice=(self.split_prefetch_enabled or self.megamoe_prefetch_enabled) and 0 < self.split_pct <= 100,
        )
        self._validate_cache_layout(manager, host_blocks)

        hf_config = manager.vllm_config.model_config.hf_text_config
        self.owner: dict[int, int] = {}
        self.successor: dict[int, int] = {}
        self.model_layers: dict[int, int] = {}
        self._build_index_share_topology(manager, hf_config)

        self.split_o_proj_layers: set[int] = set()
        self.split_prolog_layers: set[int] = set()
        mlp_layer_types = getattr(hf_config, "mlp_layer_types", None)
        if self.split_prefetch_enabled:
            if mlp_layer_types is not None and len(mlp_layer_types) == manager.num_target_layers:
                self.split_o_proj_layers = {
                    self.model_layers[n]
                    for n, kind in enumerate(mlp_layer_types)
                    if kind == "sparse" and self.model_layers[n] in self.successor
                }
            else:
                self.split_o_proj_layers = set(self.successor.keys())
            self.split_prolog_layers = {self.successor[pred] for pred in self.split_o_proj_layers}

        max_batch = min(manager.max_num_reqs, manager.max_num_topk_rows)
        self.groups: dict[int, EchoGroup] = {
            owner_layer: EchoGroup(
                EchoPlan(
                    max_batch,
                    manager.decode_width,
                    manager.max_model_len + 1,
                    device,
                    capacity=manager.topk_buffer_size,
                ),
                ordered_input=self.ordered_input,
            )
            for owner_layer in set(self.owner.values())
        }
        if self.direct is not None:
            from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.direct_slots import RecentPositions
            for grp in self.groups.values():
                grp.direct = RecentPositions(grp.plan, manager.block_size)
        self.events = (
            {layer: (torch.npu.Event(), torch.npu.Event()) for layer in self.successor.values()}
            if self.side is not None
            else {}
        )
        self.oproj_events = (
            {layer: (torch.npu.Event(), torch.npu.Event()) for layer in self.successor.values()}
            if self.side is not None
            else {}
        )
        self.pending: tuple[int, EchoGroup, torch.Tensor] | None = None
        self.partial_prefetched: int | None = None
        self.prefetched: int | None = None
        self.stage1_enqueued: int = 0
        self.stage2_enqueued: int = 0
        self.mtp_step0_slots: torch.Tensor | None = None
        self.mtp_reuse_slots: torch.Tensor | None = None
        if manager.mtp_layer_id >= 0:
            self.mtp_step0_slots = torch.full(
                (max_batch * manager.decode_width, TOPK), -1, dtype=torch.int32, device=device
            )
            self.mtp_reuse_slots = torch.full(
                (max_batch, TOPK), -1, dtype=torch.int32, device=device
            )
        logger.info(
            "EchoDecode initialized: mode=%s ordered=%s groups=%d edges=%d "
            "split_edges=%d split_pct=%d oproj_aivs=%d prolog_aivs=%d wait_oproj=%s",
            self.prefetch_mode,
            self.ordered_input,
            len(self.groups),
            len(self.successor),
            len(self.split_o_proj_layers),
            self.split_pct,
            self.oproj_aivs,
            self.prolog_aivs,
            self.wait_oproj_after_matmul,
        )

    @staticmethod
    def _validate_cache_layout(manager: Any, host_blocks: int) -> None:
        min_rows = min(manager.max_num_reqs, manager.max_num_topk_rows)
        packed_c8 = manager.token_size_bytes_v == 0
        expected_dtype = torch.float8_e4m3fn if packed_c8 else torch.bfloat16
        for k, v, hot_k, hot_v in zip(
            manager.k_caches_cpu,
            manager.v_caches_cpu,
            manager.topk_buffers_k,
            manager.topk_buffers_v,
            strict=True,
        ):
            pairs = (
                ((k, hot_k, manager.token_size_bytes_k),)
                if packed_c8
                else (
                    (k, hot_k, manager.token_size_bytes_k),
                    (v, hot_v, manager.token_size_bytes_v),
                )
            )
            for host, resident, size in pairs:
                if (
                    not host.is_contiguous()
                    or not resident.is_contiguous()
                    or host.shape[:2] != (host_blocks, manager.block_size)
                    or host.dtype != expected_dtype
                    or resident.dtype != host.dtype
                    or host.numel() * host.element_size() != host_blocks * manager.block_size * size
                    or resident.numel() * resident.element_size() < min_rows * manager.topk_buffer_size * size
                ):
                    raise ValueError("Echo expects contiguous BF16 paged Host KV and rank-local resident rows")

    def _build_index_share_topology(self, manager: Any, hf_config: Any) -> None:
        target_layers: dict[int, int] = {}
        for layer, name in enumerate(manager.offload_layer_names):
            if layer != manager.mtp_layer_id:
                match = _LAYER_NUMBER.search(name)
                if match is None:
                    raise ValueError(f"unexpected offload layer name {name!r}")
                target_layers[int(match[1])] = layer
        indexer_types = getattr(hf_config, "indexer_types", None)
        if indexer_types is None:
            # Fallback when model has no explicit indexer_types: every layer owns its own group.
            for number, layer in sorted(target_layers.items()):
                self.model_layers[number] = layer
                self.owner[layer] = layer
        else:
            if (
                len(target_layers) != manager.num_target_layers
                or set(target_layers) != set(range(manager.num_target_layers))
                or len(indexer_types) != manager.num_target_layers
            ):
                raise ValueError("Echo requires the complete target layer and IndexShare mapping")
            owner = -1
            for number, kind in enumerate(indexer_types):
                layer = target_layers[number]
                self.model_layers[number] = layer
                kind_lower = str(kind).lower()
                if kind_lower == "full":
                    owner = layer
                elif kind_lower == "shared" and number > 0 and owner >= 0:
                    self.successor[target_layers[number - 1]] = layer
                else:
                    raise ValueError(f"unexpected indexer type {kind!r} at layer {number}")
                self.owner[layer] = owner
        if manager.mtp_layer_id >= 0:
            self.owner[manager.mtp_layer_id] = manager.mtp_layer_id

    def reset_owners(self) -> None:
        for group in self.groups.values():
            group.last_ids.zero_()
        self.pending = None
        self.partial_prefetched = None
        self.prefetched = None

    def copy(self, layer: int, group: EchoGroup, pages: torch.Tensor, source: EchoLoadSource) -> None:
        m = self.manager
        assert group.stable is not None and group.lengths is not None
        if self.direct is not None:
            source = EchoLoadSource.DESCRIPTORS
        self.load(
            group.plan,
            (m.dvas_k_bases[layer], m.dvas_v_bases[layer]),
            (m.topk_buffers_k[layer], m.topk_buffers_v[layer]),
            pages,
            group.stable,
            group.lengths,
            source,
        )

    def copy_slice(
        self,
        layer: int,
        group: EchoGroup,
        pages: torch.Tensor,
        source: EchoLoadSource,
        start_pct: int,
        end_pct: int,
        aivs: int,
    ) -> None:
        m = self.manager
        assert group.stable is not None and group.lengths is not None
        if self.direct is not None:
            source = EchoLoadSource.DESCRIPTORS
        self.load.copy_slice(
            group.plan,
            (m.dvas_k_bases[layer], m.dvas_v_bases[layer]),
            (m.topk_buffers_k[layer], m.topk_buffers_v[layer]),
            pages,
            group.stable,
            group.lengths,
            source,
            start_pct,
            end_pct,
            aivs,
        )

    def resolve_linear_stage_role(self, layer: torch.nn.Module) -> tuple[int, int]:
        """Return ``(stage, offload_layer_id)`` for ``o_proj`` (1) or ``fused_qkv_a_proj`` (2)."""
        cached = getattr(layer, "_echo_split_stage_role", None)
        if cached is not None:
            return cached
        prefix = getattr(layer, "prefix", "") or ""
        role = (0, -1)
        match = _LAYER_NUMBER.search(prefix)
        if match is not None:
            lid = self.model_layers.get(int(match[1]))
            if lid is not None:
                if prefix.endswith(".o_proj") and lid in self.split_o_proj_layers:
                    role = (1, lid)
                elif prefix.endswith(".fused_qkv_a_proj") and lid in self.split_prolog_layers:
                    role = (2, lid)
        layer._echo_split_stage_role = role
        return role

    def prefetch_stage1_oproj(self, pred_layer: int) -> bool:
        if (
            self.side is None
            or not self.split_prefetch_enabled
            or self.pending is None
            or self.partial_prefetched is not None
            or self.prefetched is not None
            or not (0 < self.split_pct <= 100)
        ):
            return False
        following, group, pages = self.pending
        if self.successor.get(pred_layer) != following:
            return False
        if self.split_pct >= 100:
            start_ev, done_ev = self.events[following]
            start_ev.record(torch.npu.current_stream(self.device))
            with torch.npu.stream(self.side):
                self.side.wait_event(start_ev)
                self.copy_slice(following, group, pages, EchoLoadSource.HISTORY, 0, 100, self.oproj_aivs)
                done_ev.record(self.side)
            self.prefetched = following
            self.stage1_enqueued += 1
            return True
        start_ev, done_ev = self.oproj_events[following]
        start_ev.record(torch.npu.current_stream(self.device))
        with torch.npu.stream(self.side):
            self.side.wait_event(start_ev)
            self.copy_slice(following, group, pages, EchoLoadSource.HISTORY, 0, self.split_pct, self.oproj_aivs)
            if self.wait_oproj_after_matmul:
                done_ev.record(self.side)
        self.partial_prefetched = following
        self.stage1_enqueued += 1
        return True

    def wait_stage1_oproj(self, pred_layer: int) -> None:
        if not self.wait_oproj_after_matmul or self.side is None or self.partial_prefetched is None:
            return
        following = self.successor.get(pred_layer)
        if following is not None and self.partial_prefetched == following:
            torch.npu.current_stream(self.device).wait_event(self.oproj_events[following][1])

    def prefetch_stage2_prolog(self, succ_layer: int) -> bool:
        if (
            self.side is None
            or not self.split_prefetch_enabled
            or self.pending is None
            or self.prefetched is not None
        ):
            return False
        following, group, pages = self.pending
        if following != succ_layer:
            return False
        start_ev, done_ev = self.events[following]
        start_ev.record(torch.npu.current_stream(self.device))
        with torch.npu.stream(self.side):
            self.side.wait_event(start_ev)
            if self.partial_prefetched == following:
                self.copy_slice(
                    following,
                    group,
                    pages,
                    EchoLoadSource.HISTORY,
                    self.split_pct,
                    100,
                    self.prolog_aivs,
                )
                self.partial_prefetched = None
                self.stage2_enqueued += 1
            else:
                self.copy(following, group, pages, EchoLoadSource.HISTORY)
            done_ev.record(self.side)
        self.prefetched = following
        return True

    def prefetch_at_megamoe(self) -> bool:
        """Launch full next-layer history prefetch right before MegaMoe, after aclnnMm + TopK."""
        if (
            self.side is None
            or not self.megamoe_prefetch_enabled
            or self.pending is None
            or self.prefetched is not None
        ):
            return False
        following, group, pages = self.pending
        start_ev, done_ev = self.events[following]
        start_ev.record(torch.npu.current_stream(self.device))
        with torch.npu.stream(self.side):
            self.side.wait_event(start_ev)
            self.copy_slice(
                following,
                group,
                pages,
                EchoLoadSource.HISTORY,
                0,
                100,
                self.oproj_aivs,
            )
            done_ev.record(self.side)
        self.prefetched = following
        self.stage1_enqueued += 1
        return True

    def prefetch_history(self, pred_layer: int) -> bool:
        """Single-stage history prefetch fallback (when echo_prefetch_mode == "overlap")."""
        if self.side is None or self.pending is None or self.prefetched is not None:
            return False
        following, group, pages = self.pending
        if self.successor.get(pred_layer) != following:
            return False
        start_ev, done_ev = self.events[following]
        start_ev.record(torch.npu.current_stream(self.device))
        with torch.npu.stream(self.side):
            self.side.wait_event(start_ev)
            self.copy(following, group, pages, EchoLoadSource.HISTORY)
            done_ev.record(self.side)
        self.prefetched = following
        return True

    def onload(
        self,
        layer_name: str,
        num_tokens: int,
        num_reqs: int,
        block_table: torch.Tensor,
        topk_indices_npu: torch.Tensor,
        current_slots_npu: torch.Tensor,
        req_ids_npu: torch.Tensor,
        stable_prefix_lens_npu: torch.Tensor,
        visible_seq_lens_npu: torch.Tensor,
        token_to_req_npu: torch.Tensor | None = None,
        capturing: bool = False,
        skip_topk: bool = False,
        query_ends: torch.Tensor | None = None,
    ) -> None:
        layer = self.manager._get_offload_layer_id(layer_name)
        is_mtp = layer == getattr(self.manager, "mtp_layer_id", -1)
        if is_mtp and skip_topk and getattr(self, "mtp_reuse_slots", None) is not None:
            reused = self.mtp_reuse_slots[:num_tokens]
            if current_slots_npu is not None and current_slots_npu.data_ptr() != reused.data_ptr():
                current_slots_npu.copy_(reused)
            self.pending = None
            return reused
        owner = self.owner[layer]
        group = self.groups[owner]
        if owner == layer:
            if token_to_req_npu is None or query_ends is None:
                raise RuntimeError("Echo onload requires token_to_req_npu and query_ends")
            group.prepare(
                topk_indices_npu,
                req_ids_npu,
                token_to_req_npu,
                query_ends,
                stable_prefix_lens_npu,
                visible_seq_lens_npu,
                block_table,
                self.load,
            )
        elif self.pending is None or self.pending[0] != layer:
            raise RuntimeError("Echo shared attention arrived without the preceding layer's plan")

        skip_load = False
        if self.prefetched == layer:
            torch.npu.current_stream(self.device).wait_event(self.events[layer][1])
            self.prefetched = None
            self.partial_prefetched = None
            if self.direct is not None:
                skip_load = True
            source = EchoLoadSource.DECODE_TAIL
        elif self.partial_prefetched == layer:
            # Stage 1 ran on side stream but Stage 2 was skipped; finish remaining history + tail.
            if self.side is not None:
                torch.npu.current_stream(self.device).wait_stream(self.side)
            self.partial_prefetched = None
            source = EchoLoadSource.ALL_READY
        else:
            source = EchoLoadSource.ALL_READY

        assert group.slots is not None
        if current_slots_npu is not None and current_slots_npu.data_ptr() != group.slots.data_ptr():
            current_slots_npu.copy_(group.slots)
        if not skip_load:
            self.copy(layer, group, block_table, source)
        if is_mtp and not skip_topk and getattr(self, "mtp_step0_slots", None) is not None:
            self.mtp_step0_slots[: group.slots.shape[0]].copy_(group.slots)
        following = self.successor.get(layer)
        if following is None:
            # Let LRU updates overlap all loads in this IndexShare group.
            # Rejoin before graph capture ends or the next step reuses the plan.
            group.plan.join_bookkeeping()
        self.pending = (following, group, block_table) if following is not None else None
        return group.slots

    def compact_mtp_slots(self, slot_ids: torch.Tensor) -> None:
        if self.mtp_step0_slots is None or self.mtp_reuse_slots is None:
            return
        num_slots = slot_ids.numel()
        if num_slots > 0:
            self.mtp_reuse_slots[:num_slots].copy_(self.mtp_step0_slots.index_select(0, slot_ids))


def maybe_dispatch_echo_split_prefetch(layer: torch.nn.Module) -> tuple[int, int]:
    """Invoke Stage 1 (o_proj) or Stage 2 (fused_qkv_a_proj) prefetch before W8A8 MatMul."""
    echo = _ACTIVE_ECHO_DECODE
    if echo is None or not echo.split_prefetch_enabled or echo.pending is None or echo.prefetched is not None:
        return (0, -1)
    stage, lid = echo.resolve_linear_stage_role(layer)
    if stage == 1:
        if echo.prefetch_stage1_oproj(lid):
            return (1, lid)
    elif stage == 2:
        if echo.prefetch_stage2_prolog(lid):
            return (2, lid)
    return (0, -1)


def maybe_dispatch_echo_megamoe_prefetch() -> bool:
    """Invoke next-layer KV prefetch right before MegaMoe when echo_prefetch_mode == 'megamoe'."""
    echo = _ACTIVE_ECHO_DECODE
    if echo is None or not echo.megamoe_prefetch_enabled or echo.pending is None or echo.prefetched is not None:
        return False
    return echo.prefetch_at_megamoe()


def maybe_wait_echo_oproj_prefetch(stage_role: tuple[int, int]) -> None:
    """Optionally fence Stage 1 o_proj prefetch after MatMul before entering MegaMoE."""
    if stage_role[0] != 1:
        return
    echo = _ACTIVE_ECHO_DECODE
    if echo is not None and echo.wait_oproj_after_matmul:
        echo.wait_stage1_oproj(stage_role[1])
