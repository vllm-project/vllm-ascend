# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import triton
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu

from vllm_ascend.ops.triton.spec_decode.tree.input_prep import (
    fused_tree_spec_prep,
    prepare_tree_decode_inputs,
    prepare_tree_spec_pos_seq_lens,
)
from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator, TreeDraftTokensHandler
from vllm_ascend.worker.v2.utils import torch_cuda_wrapper

if TYPE_CHECKING:
    import numpy as np
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState

    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.attention.tree_attention.common_tree import TreeShape


class AscendTreeSpecManager:
    """Connect tree speculation to the v2 model runner lifecycle."""

    @staticmethod
    def resolve_shape(vllm_config) -> TreeShape | None:
        from vllm_ascend.attention.tree_attention.common_tree import TreeShape

        return TreeShape.from_config(vllm_config)

    @classmethod
    def maybe_create(cls, runner, tree_shape) -> AscendTreeSpecManager | None:
        if tree_shape is None:
            return None
        return cls(runner, tree_shape)

    def __init__(self, runner: "NPUModelRunner", shape: "TreeShape") -> None:
        self.runner = runner
        self.shape = shape
        tree_layout = runner.req_states.tree_layout
        assert tree_layout is not None
        self.tree_layout = tree_layout
        self._commit: TreeCommitCoordinator | None = None
        self._sample_state: ExecuteModelState | None = None

    def install_draft_tokens_handler(self) -> None:
        runner = self.runner
        if isinstance(runner.speculator, AscendDFlash2TreeSpeculator):
            # Both scheduler modes publish the full tree budget. Async
            # scheduling still keeps the draft-depth generation contract.
            with torch_cuda_wrapper():
                runner.draft_tokens_handler = TreeDraftTokensHandler(runner.device, runner.req_states)

    def bind_model(self) -> None:
        from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState

        runner = self.runner
        assert isinstance(runner.speculator, AscendDFlash2TreeSpeculator)
        assert isinstance(runner.model_state, AscendTreeMambaHybridModelState)
        # Upstream load_model sizes the target from the draft depth.
        runner.decode_query_len = self.shape.target_verification_width
        # Keep the structured-outputs mirror consistent: the core builds the
        # worker with the chain-shaped decode_query_len before bind_model
        # widens it to the tree verification width.
        if runner.structured_outputs_worker is not None:
            runner.structured_outputs_worker.mask_stride = runner.decode_query_len
        self._commit = TreeCommitCoordinator(runner, runner.model_state)
        with runner.jit_warmup_registry.activate():
            fused_tree_spec_prep.register_warmup(
                draft_tokens_stride=runner.req_states.draft_tokens.stride(0),
                tree_depths_stride=self.tree_layout.depths.stride(0),
                max_num_reqs=runner.input_buffers.seq_lens.shape[0],
                num_new_sampled_tokens=runner.model_state.num_new_sampled_tokens_per_step,
                block_t=triton.next_power_of_2(runner.decode_query_len),
            )

    def prepare_decode_inputs(
        self,
        idx_mapping: torch.Tensor,
        cu_num_logits: torch.Tensor,
        query_start_loc: torch.Tensor,
        total_num_logits: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        runner = self.runner
        req_states = runner.req_states
        buffers = runner.input_buffers
        return prepare_tree_decode_inputs(
            idx_mapping,
            cu_num_logits,
            query_start_loc,
            req_states.num_computed_tokens.gpu,
            req_states.prefill_len.gpu,
            req_states.last_sampled_tokens,
            req_states.draft_tokens,
            self.tree_layout.depths,
            buffers.positions,
            buffers.kv_cache_positions,
            buffers.seq_lens,
            buffers.input_ids,
            total_num_logits,
            runner.model_state.num_new_sampled_tokens_per_step,
            block_t=triton.next_power_of_2(runner.decode_query_len),
        )

    def prepare_positions(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        is_prefilling_np: "np.ndarray",
    ) -> None:
        runner = self.runner
        buffers = runner.input_buffers
        is_prefilling = async_copy_to_gpu(torch.from_numpy(is_prefilling_np), device=runner.device)
        prepare_tree_spec_pos_seq_lens(
            idx_mapping,
            query_start_loc,
            is_prefilling,
            runner.req_states.num_computed_tokens.gpu,
            self.tree_layout.depths,
            buffers.positions,
            buffers.kv_cache_positions,
            buffers.seq_lens,
        )

    def requires_exact_host_seq_lens(self) -> bool:
        return self.runner.speculator is not None and not self.runner._can_skip_spec_cpu_length_sync()

    def populate_batch(self, input_batch: "AscendInputBatch", batch_desc: "BatchExecutionDescriptor") -> None:
        input_batch.tree_target_graph_desc = batch_desc
        input_batch.tree_layout = self.tree_layout.gather(input_batch.idx_mapping)
        input_batch.kv_cache_positions = self.runner.input_buffers.kv_cache_positions[
            : input_batch.num_tokens_after_padding
        ]

    def prepare_attn(self, input_batch: "AscendInputBatch") -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Use unique KV positions for slot mapping and retain RoPE positions."""
        runner = self.runner
        kv_cache_positions = input_batch.kv_cache_positions
        assert kv_cache_positions is not None
        block_tables = runner.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            num_computed_tokens=runner.req_states.num_computed_tokens.gpu,
        )
        slot_mappings = runner.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            kv_cache_positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def begin_sampling(self, state: "ExecuteModelState | None") -> None:
        # Upstream clears execute_model_state before calling postprocess_sampled.
        self._sample_state = state

    def end_sampling(self) -> None:
        self._sample_state = None

    def commit_accepted(self, idx_mapping: torch.Tensor, num_rejected: torch.Tensor) -> None:
        if self._commit is None:
            return
        sampler = self.runner.rejection_sampler
        acceptance = sampler.acceptance
        if acceptance is None:
            return
        state = self._sample_state
        self._commit.commit(
            idx_mapping,
            acceptance,
            num_rejected=num_rejected,
            input_batch=state.input_batch if state is not None else None,
            hidden_states=state.hidden_states if state is not None else None,
            aux_hidden_states=state.aux_hidden_states if state is not None else None,
        )
        sampler.acceptance = None

    def publish_proposal(self, state: "ExecuteModelState | None") -> None:
        runner = self.runner
        if (
            isinstance(runner.speculator, AscendDFlash2TreeSpeculator)
            and state is not None
            and state.num_spec_tokens_to_schedule
            and runner.is_last_pp_rank
        ):
            # The runner's draft step already writes the shared draft token tensor.
            self.tree_layout.publish(state.input_batch.idx_mapping, runner.speculator.tree)


# SPDX-License-Identifier: Apache-2.0
"""Fused accepted-path commit for the MegaTree step.


One Triton kernel (ops/triton/spec_decode/tree/fused_commit.py) runs ⑦ KV
compaction, ⑥ recurrent-state bookkeeping and ① query-row compaction in a
single launch, here at postprocess_sampled time: before post_update
increments num_computed (⑦ reads the pre-increment prefix) and before the
next propose consumes the compacted rows. ① runs on the target FULL graph's
persistent output rows; a tree step whose target ran without that graph
compacts the step's own output rows eagerly instead.
"""

import math
from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, get_group_layout
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeAcceptance

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_states.tree_mamba_hybrid import AscendTreeMambaHybridModelState

_TRITON_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}
_BLOCK = 256


class TreeCommitCoordinator:
    """Commit accepted token caches and recurrent state on one stream."""

    def __init__(self, runner, model_state: "AscendTreeMambaHybridModelState"):
        self.runner = runner
        self.model_state = model_state
        self._kv_tables = None
        self._query_tables = None

    def commit(
        self,
        idx_mapping,
        acceptance: TreeAcceptance,
        *,
        num_rejected,
        input_batch: "AscendInputBatch | None" = None,
        hidden_states: torch.Tensor | None = None,
        aux_hidden_states: list[torch.Tensor] | None = None,
    ) -> None:
        # Compose the RecoverSSM replay records of the accepted path into the
        # destination checkpoint pages before advancing the state cursor.
        callback = getattr(self.model_state, "commit_tree_recoverssm", None)
        if callable(callback):
            callback(acceptance)
        # Deferred PP outputs carry no batch, so only ⑦ and ⑥ run there.
        # ⑥ of this step's tree rows runs inside the fused kernel; the
        # postprocess_state call becomes a no-op.
        self.model_state._tree_step_committed = True
        fold = input_batch is not None and self._target_replayed(input_batch)
        if not fold and input_batch is not None:
            self._compact_queries_eager(input_batch, acceptance, hidden_states, aux_hidden_states)
        self._launch(idx_mapping, acceptance, num_rejected, input_batch, fold)

    def _compact_queries_eager(
        self,
        input_batch: "AscendInputBatch",
        acceptance: TreeAcceptance,
        hidden_states: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> bool:
        """① for a tree step whose target did not replay its FULL graph.

        The next proposal reads the step's own output rows. Compact these
        tensors in place before the proposal consumes them.
        """
        if hidden_states is None:
            return False
        tensors = [hidden_states, *aux_hidden_states] if aux_hidden_states else [hidden_states]
        return _compact_accepted_query_rows(
            tensors,
            input_batch.query_start_loc,
            acceptance.path_node_ids,
            acceptance.active,
            input_batch.positions,
        )

    def _target_replayed(self, input_batch) -> bool:
        desc = input_batch.tree_target_graph_desc
        manager = self.runner.cudagraph_manager
        return (
            manager is not None
            and manager.hidden_states is not None
            and desc is not None
            and desc.cg_mode == CUDAGraphMode.FULL
        )

    def _launch(self, idx_mapping, acceptance, num_rejected, input_batch, fold) -> None:
        from vllm_ascend.ops.triton.spec_decode.tree.fused_commit import _fused_tree_commit_kernel

        kv = self._kv()
        path = acceptance.path_node_ids
        num_reqs = path.shape[0]
        if num_reqs == 0:
            return
        model_state = self.model_state
        prev_path, prev_sampled = model_state._tree_buffers(path.device)
        num_computed = self.runner.req_states.num_computed_tokens.gpu
        device = path.device
        if fold:
            qsl = input_batch.query_start_loc
            positions = input_batch.positions
            last_row = input_batch.num_tokens - 1
            query = self._query()
            q_bases, q_strides, q_widths = (
                query["bases"],
                query["strides"],
                query["widths"],
            )
            max_row = max(kv["max_row"], query["max_row"])
        else:
            qsl = torch.empty(0, dtype=torch.int32, device=device)
            positions = torch.empty(0, dtype=torch.int64, device=device)
            last_row = 0
            q_bases = torch.empty(0, dtype=torch.int64, device=device)
            q_strides = q_bases
            q_widths = torch.empty(0, dtype=torch.int32, device=device)
            max_row = kv["max_row"]
        num_states = num_computed.shape[0]
        num_tensors = q_bases.shape[0]
        grid = (
            num_reqs,
            kv["layers"] + num_tensors + 1,
            max(1, triton.cdiv(max_row, _BLOCK)),
        )
        _fused_tree_commit_kernel[grid](
            idx_mapping,
            path,
            path.stride(0),
            path.stride(1),
            acceptance.active,
            acceptance.num_sampled,
            num_rejected,
            acceptance.last_accepted_node_id,
            num_computed,
            qsl,
            positions,
            kv["bases"],
            kv["stride0"],
            kv["stride1"],
            kv["widths"],
            kv["capacity"],
            kv["group"],
            kv["bt_bases"],
            kv["bt_strides"],
            kv["bt_block_size"],
            kv["bt_kernel_block_size"],
            kv["bt_width"],
            q_bases,
            q_strides,
            q_widths,
            model_state.num_accepted_tokens_gpu,
            prev_path,
            prev_path.stride(0),
            prev_sampled,
            num_reqs,
            num_states,
            self.runner.max_model_len - 1,
            last_row,
            1 if fold else 0,
            K=self.runner.num_speculative_steps,
            W=prev_path.shape[1],
            L=kv["layers"],
            T=num_tensors,
            BLOCK=_BLOCK,
            DTYPE=_TRITON_DTYPE[kv["dtype"]],
        )

    def _kv(self):
        if self._kv_tables is None:
            self._kv_tables = _build_kv_tables(self.runner)
        return self._kv_tables

    def _query(self):
        if self._query_tables is None:
            manager = self.runner.cudagraph_manager
            self._query_tables = _build_query_tables([manager.hidden_states, *manager.aux_hidden_states])
        return self._query_tables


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


def _build_kv_tables(runner):
    """Layer/base/stride tables of every target linear-token KV cache.

    The same binding walk the segmented compactor used: per KV group, every
    distinct cache view of its non-draft layers, with the group's persistent
    block table.
    """
    ctx = runner.compilation_config.static_forward_context
    draft_names = set(runner.speculator.draft_attn_layer_names)
    groups = []  # (block table gpu tensor, manager block size, kernel block size)
    layers = []  # (cache tensor, group slot)
    seen = set()
    for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        if not _group_is_linear_token_cache(group):
            continue
        block_table = runner.block_tables.block_tables[group_id].gpu
        block_size = runner.block_tables.block_sizes[group_id]
        kernel_block_size = runner.kernel_block_sizes[group_id]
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
        "dtype": dtype,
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
    tensors: list[torch.Tensor],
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


def remap_graph_capture_candidates(graph_manager) -> None:
    from dataclasses import replace

    from vllm.config.compilation import CUDAGraphMode

    from vllm_ascend.attention.tree_attention.common_tree import TreeShape

    tree_shape = TreeShape.from_config(graph_manager.vllm_config)
    if tree_shape is None:
        return

    query_len = tree_shape.target_verification_width
    remap = {}
    for desc in graph_manager._capture_descs.get(CUDAGraphMode.FULL, ()):
        if desc.uniform_token_count == query_len:
            remap[desc] = desc
        elif desc.uniform_token_count is None and desc.num_tokens % query_len == 0:
            num_reqs = desc.num_tokens // query_len
            if 0 < num_reqs <= graph_manager.max_num_reqs:
                remap[desc] = replace(desc, num_reqs=num_reqs, uniform_token_count=query_len)
    graph_manager._capture_descs.pop(CUDAGraphMode.PIECEWISE, None)
    if CUDAGraphMode.FULL in graph_manager._capture_descs:
        graph_manager._capture_descs[CUDAGraphMode.FULL] = list(remap.values())
    for key, candidates in graph_manager._candidates.items():
        graph_manager._candidates[key] = [remap[desc] for desc in candidates if desc in remap]
    # Newer vLLM also dispatches uniform decode through a request-indexed
    # table. Keep entire tables so request indices retain their meaning.
    decode_descs = getattr(graph_manager, "_decode_descs", None)
    if decode_descs is not None:
        for key, candidates in tuple(decode_descs.items()):
            if all(desc in remap for desc in candidates):
                decode_descs[key] = [remap[desc] for desc in candidates]
            else:
                del decode_descs[key]
