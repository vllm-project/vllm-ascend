# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, get_group_layout
from vllm_ascend.ops.triton.spec_decode.tree.tree_commit import fused_tree_commit, update_tree_acceptance_history_

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


class AscendMambaCommit:
    """Own accepted paths by request slot and consume a fused update exactly once."""

    def __init__(self, cursor: torch.Tensor, path_width: int):
        self.cursor = cursor
        self.prev_path = cursor.new_zeros((cursor.shape[0], path_width), dtype=torch.int32)
        self.prev_sampled = torch.zeros_like(cursor, dtype=torch.int32)
        self.committed: torch.Tensor | None = None

    def reset(self, req_index: int) -> None:
        self.prev_path[req_index].zero_()
        self.prev_sampled[req_index] = 0

    def postprocess(self, idx_mapping: torch.Tensor) -> bool:
        """Skip the linear cursor update only for the batch just committed."""
        committed, self.committed = self.committed, None
        if committed is idx_mapping:
            return True
        update_tree_acceptance_history_(self.prev_path, self.prev_sampled, idx_mapping)
        return False


class AscendKeyValueCommit:
    """Bind target KV pages once, excluding draft and recurrent layers."""

    def __init__(
        self, kv_cache_config, block_tables, kernel_block_sizes, context, draft_names, num_computed, max_model_len
    ):
        self.tables = _build_kv_tables(kv_cache_config, block_tables, kernel_block_sizes, context, draft_names)
        self.num_computed = num_computed
        self.max_model_len = max_model_len
        self._query_tables = None
        self._query_key = None

    def prepare_queries(self, batch: AscendInputBatch, graph_mode: CUDAGraphMode, num_sampled: torch.Tensor):
        """Compact eager outputs directly or bind the persistent FULL graph views."""
        tensors = batch.spec_tree_hidden_states
        assert batch.spec_tree_path is not None and tensors
        if graph_mode != CUDAGraphMode.FULL:
            _compact_accepted_query_rows(
                tensors, batch.query_start_loc, batch.spec_tree_path, num_sampled > 0, batch.positions
            )
            return None
        key = tuple((tensor.data_ptr(), tensor.stride(0), tensor.shape[1]) for tensor in tensors)
        if key != self._query_key:
            self._query_tables = _build_query_tables(tensors)
            self._query_key = key
        return self._query_tables

    def commit(
        self,
        batch: AscendInputBatch,
        num_sampled: torch.Tensor,
        graph_mode: CUDAGraphMode,
        mamba: AscendMambaCommit,
    ) -> None:
        """Relocate KV rows before the runner advances the computed-token cursor."""
        query = self.prepare_queries(batch, graph_mode, num_sampled)
        fused_tree_commit(
            batch.idx_mapping,
            batch.spec_tree_path,
            num_sampled,
            batch.cu_num_logits,
            self.num_computed,
            self.max_model_len,
            self.tables,
            query,
            batch.query_start_loc,
            batch.positions,
            batch.num_tokens - 1,
            mamba.cursor,
            mamba.prev_path,
            mamba.prev_sampled,
        )
        mamba.committed = batch.idx_mapping


def _int64(values, device):
    return torch.tensor(values, dtype=torch.int64, device=device)


def _group_is_linear_token_cache(group) -> bool:
    """Only ordinary token caches participate in slot relocation."""
    if any("state_cache" in name for name in group.layer_names):
        return False
    spec = get_group_layout(group)
    if isinstance(spec, (CircularBufferSpec, MambaSpec)) or getattr(spec, "cache_role", None):
        return False
    inner = getattr(spec, "kv_cache_specs", None)
    for item in inner.values() if inner else [spec]:
        if isinstance(item, (CircularBufferSpec, MambaSpec)) or getattr(item, "cache_role", None):
            return False
        ratio = getattr(item, "tokens_per_state", 1)
        if ratio is not None and ratio > 1:
            return False
    return True


def iter_unique_kv_cache_tensors(kv_cache) -> list[torch.Tensor]:
    """Yield slot-major K/V tensors from a layer ``kv_cache`` binding."""
    if kv_cache is None:
        return []
    if isinstance(kv_cache, (tuple, list)):
        out: list[torch.Tensor] = []
        for item in kv_cache:
            if isinstance(item, torch.Tensor) and item.ndim >= 2:
                out.append(item)
            elif isinstance(item, (tuple, list)):
                out.extend(iter_unique_kv_cache_tensors(item))
        return out
    if isinstance(kv_cache, torch.Tensor) and kv_cache.ndim >= 2:
        if kv_cache.shape[0] == 2 and kv_cache.ndim >= 3:
            return [kv_cache[0], kv_cache[1]]
        return [kv_cache]
    return []


def _build_kv_tables(kv_cache_config, block_tables, kernel_block_sizes, ctx, draft_names):
    """Build pointer and stride tables for each distinct non-draft cache view."""
    groups = []  # (block table gpu tensor, manager block size, kernel block size)
    layers = []  # (cache tensor, group slot)
    seen = set()
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        if not _group_is_linear_token_cache(group):
            continue
        block_table = block_tables.block_tables[group_id].gpu
        block_size = block_tables.block_sizes[group_id]
        kernel_block_size = kernel_block_sizes[group_id]
        if block_size % kernel_block_size:
            raise RuntimeError("Target KV manager block size must be a multiple of the kernel block size")
        slot = len(groups)
        groups.append((block_table, block_size, kernel_block_size))
        for layer_name in group.layer_names:
            if layer_name in draft_names:
                continue
            layer = ctx.get(layer_name)
            if layer is None:
                continue
            for tensor in iter_unique_kv_cache_tensors(layer.kv_cache):
                key = (
                    group_id,
                    tensor.data_ptr(),
                    tuple(tensor.shape),
                    tuple(tensor.stride()),
                    tensor.dtype,
                )
                if key in seen:
                    continue
                seen.add(key)
                if tensor.shape[1] != kernel_block_size:
                    raise RuntimeError("Target KV page size differs from block-table metadata")
                if tensor.stride(1) != math.prod(tensor.shape[2:]):
                    raise RuntimeError("Target KV cache rows are not contiguous")
                layers.append((tensor, slot))
    if layers:
        dtype = layers[0][0].dtype
        if any(t.dtype != dtype for t, _ in layers):
            raise RuntimeError("Target KV caches must share one dtype")
        device = layers[0][0].device
    else:
        dtype = torch.float16
        device = torch.device("npu", torch.npu.current_device())
    width = max((math.prod(t.shape[2:]) for t, _ in layers), default=0)
    return {
        "bases": _int64([t.data_ptr() for t, _ in layers], device),
        "stride0": _int64([t.stride(0) for t, _ in layers], device),
        "stride1": _int64([t.stride(1) for t, _ in layers], device),
        "widths": torch.tensor([math.prod(t.shape[2:]) for t, _ in layers], dtype=torch.int32, device=device),
        "capacity": torch.tensor([t.shape[0] for t, _ in layers], dtype=torch.int32, device=device),
        "group": torch.tensor([slot for _, slot in layers], dtype=torch.int32, device=device),
        "bt_bases": _int64([bt.data_ptr() for bt, _, _ in groups], device),
        "bt_strides": _int64([bt.stride(0) for bt, _, _ in groups], device),
        "bt_block_size": torch.tensor([bs for _, bs, _ in groups], dtype=torch.int32, device=device),
        "bt_kernel_block_size": torch.tensor([bs for _, _, bs in groups], dtype=torch.int32, device=device),
        "bt_width": torch.tensor([bt.shape[1] for bt, _, _ in groups], dtype=torch.int32, device=device),
        "layers": len(layers),
        "max_row": width,
        # Resolve once when the tree runner binds its caches. CPU-only imports
        # use a Triton stub without device dtypes.
        "triton_dtype": {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[dtype],
    }


def _build_query_tables(tensors):
    """Base/stride tables of the target FULL graph's persistent outputs."""
    dtype = tensors[0].dtype
    if any(t.dtype != dtype for t in tensors):
        raise RuntimeError("Target graph outputs must share one dtype")
    device = tensors[0].device
    for tensor in tensors:
        if tensor.ndim != 2 or tensor.stride(1) != 1:
            raise RuntimeError("Target graph outputs must be row-contiguous")
    return {
        "bases": _int64([t.data_ptr() for t in tensors], device),
        "strides": _int64([t.stride(0) for t in tensors], device),
        "widths": torch.tensor([t.shape[1] for t in tensors], dtype=torch.int32, device=device),
        "max_row": max(t.shape[1] for t in tensors),
    }


def _compact_accepted_query_rows(
    tensors: tuple[torch.Tensor, ...],
    query_start_loc: torch.Tensor,
    path_node_ids: torch.Tensor,
    active: torch.Tensor,
    query_positions: torch.Tensor,
) -> bool:
    """Move accepted-path query rows onto each request's prefix, in place.

    The pre-fusion ① semantics, for steps whose output rows are not the
    FULL graph manager's persistent buffers: every source row is
    gathered before any destination store, moves stay inside each
    request's query interval, and the accepted rows' positions become
    root_pos + 1..k so the drafter reads a contiguous accepted prefix.
    Rejected rows keep their packed positions and content.
    """
    num_reqs, spec_len = path_node_ids.shape
    if num_reqs == 0 or not tensors or tensors[0].shape[0] == 0:
        return False
    device = path_node_ids.device
    node = path_node_ids.to(dtype=torch.long)
    qsl = query_start_loc[:num_reqs].to(dtype=torch.long)
    root = torch.zeros((num_reqs, 1), dtype=torch.long, device=device)
    dst_off = torch.arange(spec_len + 1, dtype=torch.long, device=device)
    dst_off = dst_off.unsqueeze(0).expand(num_reqs, -1)
    src_off = torch.cat([root, node.clamp(min=0)], dim=1)
    valid = torch.cat([torch.ones((num_reqs, 1), dtype=torch.bool, device=device), node >= 0], dim=1)
    valid = valid & active.unsqueeze(1)
    src_off = torch.where(valid, src_off, dst_off)
    src_idx = qsl.unsqueeze(1) + src_off
    dst_idx = qsl.unsqueeze(1) + dst_off
    last = tensors[0].shape[0] - 1
    end = query_start_loc[1 : num_reqs + 1].to(dtype=torch.long).unsqueeze(1)
    q = qsl.unsqueeze(1)
    in_bound = (
        (src_idx >= q) & (src_idx < end) & (dst_idx >= q) & (dst_idx < end) & (src_idx <= last) & (dst_idx <= last)
    )
    valid = valid & in_bound
    src_flat = src_idx.clamp(0, last).reshape(-1)
    dst_flat = torch.where(valid, dst_idx, -1).reshape(-1)
    mask = dst_flat >= 0
    safe_dst = dst_flat.clamp(min=0)
    base = query_positions[qsl.clamp(min=0, max=last)]
    positions = (base.unsqueeze(1) + dst_off.to(query_positions.dtype)).reshape(-1)
    for tensor in tensors:
        moved = tensor.index_select(0, src_flat)
        tensor[safe_dst[mask]] = moved[mask]
    query_positions[safe_dst[mask]] = positions[mask]
    return True
