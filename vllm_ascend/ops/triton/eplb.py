# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.distributed.eplb.tensor_ops import EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_SMALL_ASSIGNMENT_LIMIT = 2048
_MEDIUM_ASSIGNMENT_LIMIT = 8192
_SMALL_TILE = 64
_MEDIUM_TILE = 128
_LARGE_TILE = 1024
_MAX_RECORD_BLOCK_SIZE = 256
_MAX_REFRESH_PROGS = 64
_REFRESH_ROW_BLOCK_SIZE = 256


def _mapping_block_size(numel: int) -> int:
    # Small tiles distribute decode and small prefills across more cores.
    # Large tiles amortize launch and memory-access setup in large prefills.
    if numel <= _SMALL_ASSIGNMENT_LIMIT:
        return _SMALL_TILE
    return _MEDIUM_TILE if numel <= _MEDIUM_ASSIGNMENT_LIMIT else _LARGE_TILE


@triton.jit(do_not_specialize=["numel"])
def _map_to_physical_kernel(
    topk_ids_ptr,
    routing_table_ptr,
    physical_ids_ptr,
    num_logical_experts,
    numel,
    routing_table_rows,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    logical_id = tl.load(topk_ids_ptr + offsets, mask=mask, other=-1)
    valid_logical_id = (logical_id >= 0) & (logical_id < num_logical_experts)
    safe_logical_id = tl.where(valid_logical_id, logical_id, 0)
    routing_row = (offsets // TOPK) % routing_table_rows
    routing_index = routing_row * num_logical_experts + safe_logical_id
    physical_id = tl.load(
        routing_table_ptr + routing_index,
        mask=mask & valid_logical_id,
        other=-1,
    )
    tl.store(physical_ids_ptr + offsets, physical_id, mask=mask)


class EplbMapKernel(AscendTritonJitKernel["EplbMapKernel.CompileKey"]):
    kernel = _map_to_physical_kernel
    # Explicit binding avoids Python signature binding on each routing call.
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        num_logical_experts: int
        topk: int
        block_size: int
        ids_dtype: torch.dtype

    def dispatch(self, *, num_logical_experts: int, topk: int, block_size: int, ids_dtype: torch.dtype) -> CompileKey:
        return self.CompileKey(
            num_logical_experts=num_logical_experts,
            topk=topk,
            block_size=block_size,
            ids_dtype=ids_dtype,
        )

    def get_warmup_keys(self, num_logical_experts: int, topk: int) -> list[CompileKey]:
        # Cover eager prefills beyond the graph buckets and both router ID types.
        return self._trace_dispatch(self.dispatch)(
            num_logical_experts=num_logical_experts,
            topk=topk,
            block_size=(_SMALL_TILE, _MEDIUM_TILE, _LARGE_TILE),
            ids_dtype=(torch.int32, torch.int64),
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        return dict(
            topk_ids=TritonWarmupTensor(compile_key.ids_dtype),
            routing_table=TritonWarmupTensor(torch.int32),
            physical_ids=TritonWarmupTensor(compile_key.ids_dtype),
            num_logical_experts=compile_key.num_logical_experts,
            numel=compile_key.block_size,
            routing_table_rows=EXPERT_REPLICA_ROUTING_TABLE_NUM_ROWS,
            topk=compile_key.topk,
            block_size=compile_key.block_size,
        )

    @kernel_launcher
    def __call__(
        self,
        topk_ids,
        routing_table,
        physical_ids,
        num_logical_experts: int,
        numel: int,
        routing_table_rows: int,
        topk: int,
        block_size: int,
    ) -> LaunchSpec:
        return (triton.cdiv(numel, block_size),), dict(
            topk_ids_ptr=topk_ids,
            routing_table_ptr=routing_table,
            physical_ids_ptr=physical_ids,
            num_logical_experts=num_logical_experts,
            numel=numel,
            routing_table_rows=routing_table_rows,
            TOPK=topk,
            BLOCK_SIZE=block_size,
        )


_EPLB_MAP_KERNEL = EplbMapKernel()


def map_to_physical_triton(
    topk_ids: torch.Tensor,
    expert_replica_routing_table: torch.Tensor,
) -> torch.Tensor:
    """Map contiguous [T, K] logical expert IDs through the periodic table."""
    numel = topk_ids.numel()
    if numel == 0:
        return topk_ids

    physical_ids = torch.empty_like(topk_ids)
    _EPLB_MAP_KERNEL(
        topk_ids,
        expert_replica_routing_table,
        physical_ids,
        expert_replica_routing_table.shape[1],
        numel,
        expert_replica_routing_table.shape[0],
        topk=topk_ids.shape[1],
        block_size=_mapping_block_size(numel),
    )
    return physical_ids


@triton.jit
def _record_expert_tokens_kernel(
    expert_tokens_ptr,
    expert_load_ptr,
    record_enabled_ptr,
    num_local_experts,
    local_expert_start,
    group_list_type: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if tl.load(record_enabled_ptr) != 0:
        mask = offsets < num_local_experts
        current = tl.load(expert_tokens_ptr + offsets, mask=mask, other=0)
        # Narrow before arithmetic when the destination is narrower: integer
        # add/subtract has the same result modulo the destination width.
        if current.dtype.primitive_bitwidth > expert_load_ptr.dtype.element_ty.primitive_bitwidth:
            current = current.to(expert_load_ptr.dtype.element_ty)
        if group_list_type == 1:
            local_load = current
        else:
            previous_offset = tl.maximum(offsets - 1, 0)
            previous = tl.load(expert_tokens_ptr + previous_offset, mask=mask & (offsets > 0), other=0)
            if previous.dtype.primitive_bitwidth > expert_load_ptr.dtype.element_ty.primitive_bitwidth:
                previous = previous.to(expert_load_ptr.dtype.element_ty)
            local_load = current - previous
        load_offsets = local_expert_start + offsets
        previous_load = tl.load(expert_load_ptr + load_offsets, mask=mask, other=0)
        tl.store(expert_load_ptr + load_offsets, previous_load + local_load, mask=mask)


def record_expert_tokens_triton(
    expert_tokens: torch.Tensor,
    expert_load_view: torch.Tensor,
    record_enabled: torch.Tensor,
    group_list_type: int,
    local_expert_start: int,
) -> None:
    """Accumulate operator-provided local counts when collection is enabled."""
    num_local_experts = expert_tokens.numel()
    if num_local_experts == 0:
        return
    block_size = min(_MAX_RECORD_BLOCK_SIZE, triton.next_power_of_2(num_local_experts))
    _record_expert_tokens_kernel[(triton.cdiv(num_local_experts, block_size),)](
        expert_tokens,
        expert_load_view,
        record_enabled,
        num_local_experts,
        local_expert_start,
        group_list_type=group_list_type,
        BLOCK_SIZE=block_size,
    )


@triton.jit(do_not_specialize=["num_cols", "ep_rank"])
def _refresh_replica_routing_table_kernel(
    routing_table_ptr,
    logical_to_physical_ptr,
    replica_counts_ptr,
    changed_cols_ptr,
    ep_rank,
    num_cols,
    num_logical_experts,
    l2p_stride_e,
    l2p_stride_r,
    routing_table_rows,
    HAS_CHANGED_COLS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    """Refresh periodic routing-table columns in place (full or changed-column)."""
    pid = tl.program_id(0).to(tl.int64)
    col_prog = pid
    while col_prog < num_cols:
        lid = tl.load(changed_cols_ptr + col_prog).to(tl.int64) if HAS_CHANGED_COLS else col_prog
        valid_col = (lid >= 0) & (lid < num_logical_experts)
        safe_lid = tl.where(valid_col, lid, 0)
        cnt = tl.load(replica_counts_ptr + safe_lid, mask=valid_col, other=1).to(tl.int64)
        cnt_safe = tl.maximum(cnt, 1)
        r_base = tl.zeros((), dtype=tl.int64)
        while r_base < routing_table_rows:
            r_offs = r_base + tl.arange(0, BLOCK_R).to(tl.int64)
            r_mask = valid_col & (r_offs < routing_table_rows)
            rep_idx = (r_offs + ep_rank + safe_lid) % cnt_safe
            phys = tl.load(
                logical_to_physical_ptr + safe_lid * l2p_stride_e + rep_idx * l2p_stride_r,
                mask=r_mask,
                other=-1,
            ).to(tl.int32)
            tl.store(
                routing_table_ptr + r_offs * num_logical_experts + safe_lid,
                phys,
                mask=r_mask,
            )
            r_base += BLOCK_R
        col_prog += NUM_PROGS


def refresh_replica_routing_table_triton(
    routing_table: torch.Tensor,
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    ep_rank: int = 0,
    changed_experts: torch.Tensor | None = None,
) -> None:
    """Refresh periodic replica routing-table columns in place in one Triton launch.

    When ``changed_experts`` is provided, only those logical-expert columns are
    recomputed; otherwise every logical-expert column is refreshed.
    """
    if routing_table.ndim != 2 or logical_to_physical_map.ndim != 2 or logical_replica_count.ndim != 1:
        raise ValueError("routing_table, logical_to_physical_map and logical_replica_count have invalid rank")
    if not routing_table.is_contiguous():
        raise ValueError("routing_table must be contiguous")
    rows, num_logical = map(int, routing_table.shape)
    if logical_to_physical_map.shape[0] != num_logical or logical_replica_count.shape[0] != num_logical:
        raise ValueError("logical_to_physical_map and logical_replica_count must match routing_table columns")
    if rows == 0 or num_logical == 0:
        return

    has_changed = changed_experts is not None
    if routing_table.device.type != "npu":
        if has_changed:
            assert changed_experts is not None
            cols = changed_experts.to(device=routing_table.device, dtype=torch.int64).reshape(-1)
            cols = cols[(cols >= 0) & (cols < num_logical)]
            if cols.numel() == 0:
                return
        else:
            cols = torch.arange(num_logical, dtype=torch.int64, device=routing_table.device)
        row_ids = torch.arange(rows, dtype=torch.int64, device=routing_table.device)[:, None]
        counts = logical_replica_count.index_select(0, cols).to(torch.int64).clamp_min(1)[None, :]
        rep_idx = (row_ids + int(ep_rank) + cols[None, :]) % counts
        phys = logical_to_physical_map.index_select(0, cols).gather(1, rep_idx.T).T.to(routing_table.dtype)
        routing_table[:, cols] = phys
        return

    if has_changed:
        assert changed_experts is not None
        cols_t = changed_experts.to(device=routing_table.device, dtype=torch.int32).reshape(-1).contiguous()
        num_cols = int(cols_t.numel())
        if num_cols == 0:
            return
    else:
        cols_t = routing_table
        num_cols = num_logical

    block_r = _REFRESH_ROW_BLOCK_SIZE if rows >= _REFRESH_ROW_BLOCK_SIZE else triton.next_power_of_2(rows)
    num_progs = min(_MAX_REFRESH_PROGS, num_cols)
    _refresh_replica_routing_table_kernel[(num_progs,)](
        routing_table,
        logical_to_physical_map,
        logical_replica_count,
        cols_t,
        int(ep_rank),
        num_cols,
        num_logical,
        int(logical_to_physical_map.stride(0)),
        int(logical_to_physical_map.stride(1)),
        rows,
        HAS_CHANGED_COLS=has_changed,
        BLOCK_R=block_r,
        NUM_PROGS=num_progs,
        multibuffer=True,
    )
