# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Export selected GDN chunk-start recurrent states to prefix-cache pages."""

from dataclasses import dataclass

import torch
from vllm.logger import logger

from vllm_ascend import envs
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule_checkpoint
from vllm_ascend.ops.triton.mamba.joint_state import try_store_gdn_states

GDN_CHECKPOINT_ALIGNMENT = 64


def _supports_checkpoint_boundary_policy(config) -> bool:
    # Ascend's connector-specific split rules and legacy EAGLE block-drop
    # overrides can disagree with the upstream worker checkpoint planner.
    # Never advertise a cache page whose token boundary we cannot reproduce.
    if config.kv_transfer_config is not None:
        return False
    spec = config.speculative_config
    return spec is None or bool(getattr(config, "num_hash_lookahead_tokens", 0)) or not spec.use_eagle_block_drop()


def _supports_chunk32_export(layer) -> bool:
    profile = get_current_hardware_profile()
    if not (
        profile.supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32)
        and profile.supports(HardwareCapability.FLA_GDN_PREFILL)
    ):
        return False
    from vllm_ascend.attention.gdn import _fla_prefill_exports_checkpoints, _get_fla_gdn_prefill_op

    return _fla_prefill_exports_checkpoints(_get_fla_gdn_prefill_op(), layer.get_state_dtype()[1])


def _checkpoint_alignment(layer) -> int:
    # Only PMU32 needs sub-64 boundaries. Workspace reuse does not change this grid.
    config = layer.vllm_config
    if (
        getattr(config.cache_config, "prefix_match_unit", None) == 32
        and config.speculative_config is None
        and _supports_chunk32_export(layer)
    ):
        return 32
    return GDN_CHECKPOINT_ALIGNMENT


def initialize_gdn_checkpoints(layer) -> None:
    if not get_ascend_config().gdn_internal_prefill_checkpoints:
        return
    # Do not advertise unsupported layers: the upstream all-layer capability
    # check keeps the scheduler's split fallback when any layer cannot export.
    config = layer.vllm_config
    if (
        config.cache_config.mamba_cache_mode != "align"
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.model_config.dtype != torch.bfloat16
        or config.parallel_config.use_ubatching
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
    ):
        return
    if not _supports_checkpoint_boundary_policy(config):
        logger.warning_once(
            "GDN internal prefill checkpoints use existing prefill scheduling with "
            "KV transfer or legacy EAGLE block dropping without lookahead hashes."
        )
        return
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
    from vllm.v1.kv_cache_interface import MambaSpec

    if "num_prefill_checkpoint_blocks" not in MambaSpec.__dataclass_fields__:
        raise ValueError("GDN internal checkpoints require vLLM with PR #60050")
    layer._ascend_internal_checkpoint_enabled = True
    layer.register_buffer("_ascend_checkpoint_workspace", None, persistent=False)
    layer._checkpoint_alignment = _checkpoint_alignment(layer)

    if (
        envs.VLLM_ASCEND_GDN_PREFILL_REUSE
        and config.cache_config.enable_prefix_caching
        and config.speculative_config is None
        and config.parallel_config.tensor_parallel_size == 1
        and config.parallel_config.prefill_context_parallel_size == 1
        and layer.head_k_dim == layer.head_v_dim == 128
        and layer.num_v_heads == 32
        and layer.num_k_heads == 16
        and _supports_chunk32_export(layer)
    ):
        layer._reuse_gdn_prefill = True
        if getattr(get_ascend_config(), "gdn_indexed_checkpoint_pages", False):
            # A BF16 intermediate-state kernel alone cannot accept snapshot outputs.
            from vllm_ascend.attention.gdn import _fla_prefill_exports_checkpoints, _get_fla_gdn_prefill_op

            if not _fla_prefill_exports_checkpoints(_get_fla_gdn_prefill_op(), torch.float32):
                raise ValueError("Indexed GDN pages require a matching A5 CHUNK32 FLA wheel and OPP")
            layer._gdn_indexed_pages = True
        logger.info_once("Enabled A5 GDN prefill workspace reuse for checkpoint layers")
    layer._max_num_batched_tokens = config.scheduler_config.max_num_batched_tokens
    layer._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=layer.conv_kernel_size - 1)


def ensure_gdn_checkpoint_workspace(layer, tensor):
    if getattr(layer, "_exports_checkpoints", False) and layer._ascend_checkpoint_workspace is None:
        # Allocate during the profiling forward, including when its metadata is
        # None, so KV-cache sizing accounts for the persistent snapshots.
        dtype = layer.get_state_dtype()[1] if getattr(layer, "_gdn_indexed_pages", False) else torch.float32
        shape = (
            layer.vllm_config.scheduler_config.max_num_seqs,
            layer.num_v_heads // layer.tp_size,
            layer.head_v_dim,
            layer.head_k_dim,
        )
        # With ubatching excluded, layer export is ordered before the next
        # layer's recurrence on the worker stream. Share scratch, not KV state.
        context = getattr(layer.vllm_config.compilation_config, "static_forward_context", None) or {}
        for candidate in context.values():
            workspace = getattr(candidate, "_ascend_checkpoint_workspace", None)
            if (
                workspace is not None
                and getattr(candidate, "vllm_config", None) is layer.vllm_config
                and tuple(workspace.shape) == shape
                and workspace.dtype == dtype
                and workspace.device == tensor.device
            ):
                layer._ascend_checkpoint_workspace = workspace
                return
        layer._ascend_checkpoint_workspace = tensor.new_empty(shape, dtype=dtype)


@dataclass(frozen=True)
class FlaCheckpointSelection:
    chunk_count: int
    indices: torch.Tensor
    is_final: torch.Tensor | None


def prepare_fla_checkpoint_selection(
    query_lens: list[int],
    offsets: list[int],
    chunk_size: int,
    device: torch.device,
) -> FlaCheckpointSelection | None:
    """Prepare row-local chunk positions once for all layers in this cache group."""
    chunk_count = sum((length + chunk_size - 1) // chunk_size for length in query_lens)
    if chunk_count == 0:
        return None
    indices, is_final = [], []
    start_chunk = 0
    for length, offset in zip(query_lens, offsets, strict=True):
        indices.append(min(start_chunk + offset // chunk_size, chunk_count - 1))
        is_final.append(offset == length)
        start_chunk += (length + chunk_size - 1) // chunk_size
    return FlaCheckpointSelection(
        chunk_count,
        torch.tensor(indices, dtype=torch.int32).to(device, non_blocking=True),
        torch.tensor(is_final, dtype=torch.bool).to(device, non_blocking=True).view(-1, 1, 1, 1)
        if any(is_final)
        else None,
    )


def select_fla_checkpoint_states(
    chunk_states: torch.Tensor,
    final_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    offsets: torch.Tensor,
    chunk_size: int,
    *,
    selection: FlaCheckpointSelection | None = None,
) -> torch.Tensor:
    if (
        selection is not None
        and selection.chunk_count == chunk_states.shape[1]
        and selection.indices.numel() == final_state.shape[0]
    ):
        selected = chunk_states[0].index_select(0, selection.indices)
        if selection.is_final is None:
            return selected
        return torch.where(selection.is_final, final_state, selected)

    # FLA emits the state before each chunk, concatenating chunks across
    # sequences. Empty sequences contribute no chunks. A checkpoint at the
    # end of a sequence uses its final state, not the next sequence's h.
    lengths = cu_seqlens.diff()
    num_chunks = (lengths + chunk_size - 1) // chunk_size
    first_chunk = num_chunks.cumsum(0) - num_chunks
    chunk_index = first_chunk + offsets // chunk_size
    # Zero offsets are ignored by the cache exporter. Clamp the unused
    # gathers for empty sequences and sequence-end checkpoints.
    chunk_index = chunk_index.clamp_max(chunk_states.shape[1] - 1)
    selected = chunk_states[0].index_select(0, chunk_index)
    return torch.where((offsets == lengths).view(-1, 1, 1, 1), final_state, selected)


def _write_gdn_checkpoint(layer, checkpoint, raw_qkv, states, cu_seqlens) -> None:
    # Ascend's conv state is [page, history, channel]; the shared exporter
    # accepts [page, channel, history]. Preserve its padded page strides.
    layer._checkpoint_exporter.export(
        checkpoint,
        raw_qkv=raw_qkv,
        conv_state=layer.kv_cache[0].transpose(-1, -2),
        recurrent_checkpoint=states,
        recurrent_state=layer.kv_cache[1],
        cu_seqlens=cu_seqlens,
    )


def export_fla_fp32_checkpoint(layer, metadata, raw_qkv, states, final_state) -> None:
    # The fused kernel stores interior chunk boundaries only. A sequence-end
    # checkpoint is already available as final_state, including partial chunks.
    checkpoint = metadata.checkpoint
    starts = metadata.prefill_query_start_loc
    offsets = getattr(checkpoint, "offsets", None)
    lengths = getattr(checkpoint, "query_lens", None)
    if offsets is None or lengths is None or any(o == n for o, n in zip(offsets, lengths, strict=True)):
        is_final = checkpoint.checkpoint_offsets == starts.diff()
        states = torch.where(is_final.view(-1, 1, 1, 1), final_state, states)
    _write_gdn_checkpoint(layer, checkpoint, raw_qkv, states, starts)


def export_fla_checkpoint_states(layer, metadata, raw_qkv, chunk_states, final_state) -> bool:
    """Return True when the active states were written alongside checkpoints."""
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    chunk_size = 32 if get_current_hardware_profile().supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32) else 64
    selection = getattr(getattr(metadata, "non_spec_prefill_metadata", None), "fla_checkpoint_selection", None)
    if (
        chunk_size == 32
        and selection is not None
        and selection.is_final is None
        and selection.chunk_count == chunk_states.shape[1]
        and try_store_gdn_states(
            raw_qkv,
            layer.kv_cache[0],
            chunk_states[0],
            layer.kv_cache[1],
            final_state,
            cu_seqlens,
            checkpoint,
            selection.indices,
            metadata.prefill_state_indices,
            layer.conv_kernel_size - 1,
        )
    ):
        return True
    states = select_fla_checkpoint_states(
        chunk_states, final_state, cu_seqlens, checkpoint.checkpoint_offsets, chunk_size, selection=selection
    )
    _write_gdn_checkpoint(layer, checkpoint, raw_qkv, states, cu_seqlens)
    return False


def run_gdn_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    states = None if checkpoint is None else layer._ascend_checkpoint_workspace[: initial_state.shape[0]]
    output, final_state = chunk_gated_delta_rule_checkpoint(
        q,
        k,
        v,
        g,
        beta,
        initial_state.transpose(-1, -2),
        cu_seqlens,
        metadata.non_spec_prefill_metadata.chunk,
        states,
        None if checkpoint is None else checkpoint.checkpoint_offsets,
        checkpoint_state_dtype=layer.kv_cache[1].dtype,
    )
    if checkpoint is not None:
        _write_gdn_checkpoint(layer, checkpoint, raw_qkv, states, cu_seqlens)
    return output, final_state.transpose(-1, -2).contiguous()
