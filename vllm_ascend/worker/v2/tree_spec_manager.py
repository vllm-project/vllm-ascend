# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from vllm_ascend.attention.tree_attention.common_tree import TreeShape
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.ops.triton.spec_decode.tree.input_prep import (
    fused_tree_spec_prep,
    prepare_tree_decode_inputs,
    prepare_tree_spec_pos_seq_lens,
)
from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeLayout
from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator

if TYPE_CHECKING:
    import numpy as np
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState

    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner
    from vllm_ascend.worker.v2.spec_decode.tree.layout import TreeAcceptance


class AscendTreeSpecManager:
    """Connect tree speculation to the v2 model runner lifecycle."""

    @staticmethod
    def resolve_shape(vllm_config) -> TreeShape | None:
        return TreeShape.from_config(vllm_config)

    @classmethod
    def maybe_create(cls, runner, tree_shape) -> AscendTreeSpecManager | None:
        if tree_shape is None:
            return None
        return cls(runner, tree_shape)

    def __init__(self, runner: NPUModelRunner, shape: TreeShape) -> None:
        self.runner = runner
        self.shape = shape
        # W16 has one draft slot per non-root node. Reuse the upstream
        # token buffer and DraftTokensHandler, including skip_drafts steps.
        tokens = runner.req_states.draft_tokens
        if tokens.shape != (runner.max_num_reqs, shape.draft_node_budget):
            raise ValueError("GLM MegaTree requires one request-state slot per draft node")
        self.tree_layout = TreeLayout.for_requests(tokens)
        self._commit: TreeCommitCoordinator | None = None

    def bind_model(self) -> None:
        from vllm_ascend.worker.v2.model_states.tree_sampling import TreeSamplingMixin

        runner = self.runner
        assert isinstance(runner.speculator, AscendDFlash2TreeSpeculator)
        assert isinstance(runner.model_state, TreeSamplingMixin)
        self._commit = TreeCommitCoordinator(runner)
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
        is_prefilling_np: np.ndarray,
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

    def populate_batch(self, input_batch: AscendInputBatch, batch_desc: BatchExecutionDescriptor) -> None:
        input_batch.tree_target_graph_desc = batch_desc
        input_batch.tree_layout = self.tree_layout.gather(input_batch.idx_mapping)
        input_batch.kv_cache_positions = self.runner.input_buffers.kv_cache_positions[
            : input_batch.num_tokens_after_padding
        ]

    def prepare_attn(self, input_batch: AscendInputBatch) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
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

    def commit_accepted(self, state: ExecuteModelState, acceptance: TreeAcceptance) -> None:
        """Consume this batch's path before post_update advances the KV cursor."""
        assert self._commit is not None
        self._commit.commit(
            state.input_batch.idx_mapping,
            acceptance,
            input_batch=state.input_batch,
            hidden_states=state.hidden_states,
            aux_hidden_states=state.aux_hidden_states,
        )

    def publish_proposal(self, state: ExecuteModelState | None) -> None:
        runner = self.runner
        if (
            isinstance(runner.speculator, AscendDFlash2TreeSpeculator)
            and state is not None
            and state.num_spec_tokens_to_schedule
            and runner.is_last_pp_rank
        ):
            # The runner's draft step already writes the shared draft token tensor.
            self.tree_layout.publish(state.input_batch.idx_mapping, runner.speculator.tree)


_BLOCK = 256


class TreeCommitCoordinator:
    """Compact accepted KV, positions and hidden states before the next draft.

    The target graph owns stable output buffers. An eager step supplies
    different pointers, so build its small query table on each invocation.
    """

    def __init__(self, runner):
        self.runner = runner
        self._kv_tables = None
        self._query_tables = None

    def commit(
        self,
        idx_mapping,
        acceptance: TreeAcceptance,
        *,
        input_batch: AscendInputBatch | None = None,
        hidden_states: torch.Tensor | None = None,
        aux_hidden_states: list[torch.Tensor] | None = None,
    ) -> None:
        query = None
        if input_batch is not None:
            if self._target_replayed(input_batch):
                query = self._query()
            elif hidden_states is not None:
                query = _packed_step_queries(input_batch, hidden_states, aux_hidden_states)
                if query is None:
                    self._compact_queries_eager(input_batch, acceptance, hidden_states, aux_hidden_states)
        self._launch(idx_mapping, acceptance, input_batch, query)

    def _compact_queries_eager(
        self,
        input_batch: AscendInputBatch,
        acceptance: TreeAcceptance,
        hidden_states: torch.Tensor | None,
        aux_hidden_states: list[torch.Tensor] | None,
    ) -> bool:
        """Fallback for eager requests without compatible packed GLM outputs.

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

    def _launch(self, idx_mapping, acceptance, input_batch, query) -> None:
        from vllm_ascend.ops.triton.spec_decode.tree.tree_commit import _fused_tree_commit_kernel

        kv = self._kv()
        path = acceptance.path_node_ids
        num_reqs = path.shape[0]
        if num_reqs == 0:
            return
        num_computed = self.runner.req_states.num_computed_tokens.gpu
        device = path.device
        if query is not None:
            qsl = input_batch.query_start_loc
            positions = input_batch.positions
            last_row = input_batch.num_tokens - 1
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
        # Each packed W16 MLA key, index key or scale fits in one tile.
        # Allocate extra tiles only for the wide hidden states, without
        # replicating every KV layer across the hidden-state tile count.
        tiles = max(1, triton.cdiv(max_row, _BLOCK))
        query_tiles = tiles if num_tensors and kv["max_row"] <= _BLOCK else 0
        if query_tiles:
            grid = (num_reqs, kv["layers"] + num_tensors * query_tiles, 1)
        else:
            grid = (num_reqs, kv["layers"] + num_tensors, tiles)
        _fused_tree_commit_kernel[grid](
            idx_mapping,
            path,
            path.stride(0),
            path.stride(1),
            acceptance.active,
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
            num_reqs,
            num_states,
            self.runner.max_model_len - 1,
            last_row,
            int(query is not None),
            K=self.runner.num_speculative_steps,
            L=kv["layers"],
            T=num_tensors,
            BLOCK=_BLOCK,
            DTYPE=kv["triton_dtype"],
            QUERY_TILES=query_tiles,
        )

    def _kv(self):
        if self._kv_tables is None:
            self._kv_tables = _build_kv_tables(self.runner)
        return self._kv_tables

    def _query(self):
        if self._query_tables is None:
            manager = self.runner.cudagraph_manager
            tensors = [manager.hidden_states, *manager.aux_hidden_states]
            tensors = [as_cache_words(t) for t in tensors]
            self._query_tables = _build_query_tables(tensors)
        return self._query_tables


def _int64(values, device):
    return torch.tensor(values, dtype=torch.int64, device=device)


def _glm_commit_layers(group, draft_names: set[str]) -> dict[str, bool]:
    """Return target token caches and whether each is an indexer.

    A GLM group can combine sparse MLA and indexer roles with the draft.
    Both target roles store one record per token, unlike a compressed
    sparse cache or a recurrent state. Select each binding independently.
    """
    layers = {}
    for name, spec in get_group_layer_layouts(group, excluded_layers=draft_names).items():
        if not isinstance(spec, MLAAttentionSpec) or getattr(spec, "is_draft", False):
            continue
        if spec.tokens_per_state != 1 or spec.cache_role not in (None, SparseCacheRole.SPARSE, SparseCacheRole.INDEXER):
            continue
        layers[name] = isinstance(spec, AscendSFAIndexerCacheSpec) or spec.cache_role == SparseCacheRole.INDEXER
    return layers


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


def as_cache_words(tensor: torch.Tensor) -> torch.Tensor:
    """Move packed FP8 keys, FP32 scales and BF16 features without casting."""
    if tensor.stride(-1) != 1 or (tensor.shape[-1] * tensor.element_size()) % 4:
        raise RuntimeError("GLM tree records must contain whole 32-bit words")
    return tensor.view(torch.int32)


def _build_kv_tables(runner):
    """Bind target MLA rows, index keys and scales to their owning block tables."""
    ctx = runner.compilation_config.static_forward_context
    draft_names = set(runner.speculator.draft_attn_layer_names)
    groups = []  # (block table gpu tensor, manager block size, kernel block size)
    layers = []  # (cache tensor, group slot)
    seen = set()
    target_layers: set[str] = set()
    index_layers: set[str] = set()
    for group_id, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        glm_layers = _glm_commit_layers(group, draft_names)
        if not glm_layers:
            continue
        block_table = runner.block_tables.block_tables[group_id].gpu
        block_size = runner.block_tables.block_sizes[group_id]
        kernel_block_size = runner.kernel_block_sizes[group_id]
        if block_size % kernel_block_size:
            raise RuntimeError("Target KV manager block size must be a multiple of the kernel block size")
        slot = len(groups)
        groups.append((block_table, block_size, kernel_block_size))
        for layer_name in glm_layers:
            layer = ctx.get(layer_name)
            if layer is None:
                continue
            for tensor in iter_unique_kv_cache_tensors(layer.kv_cache):
                if not tensor.numel():
                    continue
                if glm_layers[layer_name]:
                    index_layers.add(layer_name)
                else:
                    target_layers.add(layer_name)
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
                layers.append((as_cache_words(tensor), slot))
    config = runner.vllm_config.model_config.hf_text_config
    expected = getattr(config, "indexer_types", None)
    if (
        len(target_layers) != config.num_hidden_layers
        or not index_layers
        or (expected and len(index_layers) != expected.count("full"))
    ):
        raise RuntimeError(
            f"Incomplete GLM tree commit metadata: {len(target_layers)} target and "
            f"{len(index_layers)} index layers in {len(groups)} cache groups"
        )
    logger.info(
        "GLM DSA tree commit: %d MLA layers, %d index layers, %d tensors, %d block tables",
        len(target_layers),
        len(index_layers),
        len(layers),
        len(groups),
    )
    device = layers[0][0].device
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
        "triton_dtype": tl.int32,
    }


def _packed_step_queries(input_batch: AscendInputBatch, hidden: torch.Tensor, aux: list[torch.Tensor] | None):
    """Collect references to the current GLM target outputs without reading the NPU."""
    tensors = [hidden, *(aux or ())]
    if (
        input_batch.num_tokens <= 0
        or input_batch.positions.ndim != 1
        or not input_batch.positions.is_contiguous()
        or input_batch.positions.numel() < input_batch.num_tokens
        or not input_batch.query_start_loc.is_contiguous()
        or any(
            t.ndim != 2
            or t.shape[0] < input_batch.num_tokens
            or not t.shape[1]
            or t.dtype != torch.bfloat16
            or t.device != hidden.device
            or t.stride(1) != 1
            or t.shape[1] % 2
            or t.stride(0) % 2
            or t.storage_offset() % 2
            for t in tensors
        )
    ):
        return None
    return _build_query_tables([as_cache_words(t) for t in tensors])


def _build_query_tables(tensors):
    """Use the persistent FULL buffers or the eager step's own outputs."""
    dtype = tensors[0].dtype
    if any(t.dtype != dtype for t in tensors):
        raise RuntimeError("Target graph outputs must share one dtype")
    device = tensors[0].device
    for tensor in tensors:
        if tensor.ndim != 2 or tensor.stride(1) != 1:
            raise RuntimeError("Target graph outputs must be row-contiguous")
    if dtype == torch.int32:
        # Packed GLM outputs. Copy one small table on the current stream.
        # All three views share its lifetime through the commit launch.
        bases, strides, widths = async_copy_to_gpu(
            [[t.data_ptr() for t in tensors], [t.stride(0) for t in tensors], [t.shape[1] for t in tensors]],
            device=device,
            dtype=torch.int64,
        ).unbind(0)
        return {"bases": bases, "strides": strides, "widths": widths, "max_row": max(t.shape[1] for t in tensors)}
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
    """Restrict FULL replay to uniform tree rows and keep token-keyed PIECEWISE graphs."""
    tree_shape = TreeShape.from_config(graph_manager.vllm_config)
    if tree_shape is None or CUDAGraphMode.FULL not in graph_manager._capture_descs:
        return

    query_len = tree_shape.target_verification_width
    remap = {}
    for desc in graph_manager._capture_descs[CUDAGraphMode.FULL]:
        if desc.uniform_token_count == query_len:
            remap[desc] = desc
        elif desc.uniform_token_count is None and desc.num_tokens % query_len == 0:
            num_reqs = desc.num_tokens // query_len
            if 0 < num_reqs <= graph_manager.max_num_reqs:
                remap[desc] = replace(desc, num_reqs=num_reqs, uniform_token_count=query_len)
    graph_manager._capture_descs[CUDAGraphMode.FULL] = list(remap.values())
    # Prefill and mixed batches still use their original token buckets.
    remap.update((desc, desc) for desc in graph_manager._capture_descs.get(CUDAGraphMode.PIECEWISE, ()))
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
