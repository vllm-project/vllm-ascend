# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.utils.torch_utils import async_tensor_h2d as async_copy_to_gpu
from vllm.v1.kv_cache_interface import MLAAttentionSpec, SparseCacheRole

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.ops.triton.spec_decode.tree.tree_commit import fused_tree_commit
from vllm_ascend.worker.utils import iter_kv_cache_copy_tensors
from vllm_ascend.worker.v2.spec_decode.tree_utils.commit import compact_draft_inputs

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState

    from vllm_ascend.worker.v2.input_batch import AscendInputBatch
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner


class TreeCommitCoordinator:
    """Compact accepted KV, positions and hidden states before the next draft.

    The target graph owns stable output buffers. An eager step supplies
    different pointers, so build its small query table on each invocation.
    """

    def __init__(self, runner: NPUModelRunner):
        self.runner = runner
        self._kv_tables = None
        self._query_tables = None
        self._step: ExecuteModelState | None = None

    @contextmanager
    def sampling(self, state: ExecuteModelState):
        # sample_tokens clears execute_model_state before invoking the tree commit hook.
        # Hold the step's main and auxiliary hidden states only until sampling returns.
        assert self._step is None
        self._step = state
        try:
            yield
        finally:
            self._step = None

    def commit(self, batch: AscendInputBatch) -> None:
        path = batch.spec_tree_path
        if path is None:
            return
        state = self._step
        assert state is not None and state.input_batch is batch
        desc = batch.tree_target_graph_desc
        manager = self.runner.cudagraph_manager
        if (
            desc is not None
            and desc.cg_mode == CUDAGraphMode.FULL
            and manager is not None
            and manager.hidden_states is not None
        ):
            if self._query_tables is None:
                self._query_tables = _build_query_tables([manager.hidden_states, *manager.aux_hidden_states])
            query = self._query_tables
        else:
            assert state.hidden_states is not None
            query = _packed_step_queries(batch, state.hidden_states, state.aux_hidden_states)
            if query is None:
                compact_draft_inputs(batch, path, state.hidden_states, state.aux_hidden_states)

        # The shared sampler includes the root and fills inactive rows with -1.
        # The fused mover reads the strided non-root view and skips the root slot.
        if self._kv_tables is None:
            self._kv_tables = _build_kv_tables(self.runner)
        fused_tree_commit(
            batch.idx_mapping,
            path[:, 1:],
            path[:, 0] >= 0,
            self.runner.req_states.num_computed_tokens.gpu,
            self._kv_tables,
            max_model_len=self.runner.max_model_len,
            query=query,
            query_start_loc=batch.query_start_loc,
            positions=batch.positions,
            num_tokens=batch.num_tokens,
        )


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
        for layer_name, is_indexer in glm_layers.items():
            layer = ctx.get(layer_name)
            if layer is None:
                continue
            # Use the block-copy iterator for MLA records and indexer key/scale planes.
            for tensor in iter_kv_cache_copy_tensors((layer.kv_cache,)):
                if tensor.ndim < 2 or not tensor.numel():
                    continue
                (index_layers if is_indexer else target_layers).add(layer_name)
                key = (group_id, tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype)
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

    def column(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device=layers[0][0].device)

    widths = [math.prod(t.shape[2:]) for t, _ in layers]
    return {
        "bases": column([t.data_ptr() for t, _ in layers], torch.int64),
        "stride0": column([t.stride(0) for t, _ in layers], torch.int64),
        "stride1": column([t.stride(1) for t, _ in layers], torch.int64),
        "widths": column(widths),
        "capacity": column([t.shape[0] for t, _ in layers]),
        "group": column([slot for _, slot in layers]),
        "bt_bases": column([bt.data_ptr() for bt, _, _ in groups], torch.int64),
        "bt_strides": column([bt.stride(0) for bt, _, _ in groups], torch.int64),
        "bt_block_size": column([bs for _, bs, _ in groups]),
        "bt_kernel_block_size": column([bs for _, _, bs in groups]),
        "bt_width": column([bt.shape[1] for bt, _, _ in groups]),
        "layers": len(layers),
        "max_row": max(widths),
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
    return _build_query_tables(tensors)


def _build_query_tables(tensors):
    """Use the persistent FULL buffers or the eager step's own outputs."""
    tensors = [as_cache_words(t) for t in tensors]
    if any(t.ndim != 2 for t in tensors):
        raise RuntimeError("Target graph outputs must be row-contiguous 32-bit words")
    bases, strides, widths = async_copy_to_gpu(
        [[t.data_ptr() for t in tensors], [t.stride(0) for t in tensors], [t.shape[1] for t in tensors]],
        device=tensors[0].device,
        dtype=torch.int64,
    ).unbind(0)
    return {"bases": bases, "strides": strides, "widths": widths, "max_row": max(t.shape[1] for t in tensors)}
