# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""GDN checkpoint export from FP32 chunk-start recurrent states."""

from functools import lru_cache

import torch
from vllm.logger import logger
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.qwen4_exp.recoverssm_config import is_qwen4_exp_gdn_model
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule_checkpoint
from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is

GDN_CHECKPOINT_ALIGNMENT = 64


def _supports_checkpoint_boundary_policy(config) -> bool:
    transfer = config.kv_transfer_config
    if transfer is None:
        # Local prefill keeps the original checkpoint eligibility. Layer
        # initialization performs the model and cache capability checks.
        return True

    # Limit PD to the non-pooled pull producer. Its prefix lookup and final
    # state transfer share the same truncated prompt endpoint.
    extra_config = transfer.kv_connector_extra_config or {}
    return not (
        transfer.kv_connector != "MooncakeConnectorV2"
        or transfer.kv_role != "kv_producer"
        or not {"prefill", "decode"} <= set(extra_config)
        or "pool" in extra_config
        or extra_config.get("use_layerwise", False)
        or not getattr(config.model_config, "enforce_eager", False)
        or not getattr(config.cache_config, "enable_prefix_caching", False)
        or getattr(config.cache_config, "prefix_cache_retention_interval", None) != 0
        or getattr(config.parallel_config, "prefill_context_parallel_size", 1) != 1
        or getattr(config.parallel_config, "decode_context_parallel_size", 1) != 1
        or getattr(config.parallel_config, "use_ubatching", False)
    )


def initialize_gdn_checkpoints(layer) -> None:
    if not get_ascend_config().gdn_internal_prefill_checkpoints:
        return
    profile = get_current_hardware_profile()
    chunk32 = profile.device_adaptor_family == DeviceAdaptorFamily.FP8_OPTIMIZED
    if chunk32:
        from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op

        # Chunk32 consumes raw beta. Never advertise this path without its fused kernel.
        if (
            layer.vllm_config.kv_transfer_config is None
            or not profile.supports(HardwareCapability.FLA_GDN_PREFILL)
            or not profile.supports(HardwareCapability.FLA_GDN_PREFILL_CHUNK32)
            or _get_fla_gdn_prefill_op() is None
        ):
            return
    elif profile.device_adaptor_family != DeviceAdaptorFamily.STANDARD:
        return
    # Do not advertise unsupported layers: the upstream all-layer capability
    # check keeps the scheduler's split fallback when any layer cannot export.
    config = layer.vllm_config
    if (
        get_mamba_cache_mode(config.cache_config) != "align"
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.model_config.dtype != torch.bfloat16
        or config.parallel_config.use_ubatching
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
    ):
        return
    if not _supports_checkpoint_boundary_policy(config):
        logger.warning_once("GDN internal prefill checkpoints are disabled for this KV transfer configuration.")
        return
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter

    layer._ascend_internal_checkpoint_enabled = True
    layer._ascend_checkpoint_chunk32 = chunk32
    # Only the Qwen4Exp/Qwen3.8 path on the standard A2/A3 adaptor opts into
    # the CANN builtin segmented prefill; other GDN models keep FLA/Triton.
    layer._ascend_cann_gdn_prefill = not chunk32 and is_qwen4_exp_gdn_model(config)
    layer.register_buffer("_ascend_checkpoint_workspace", None, persistent=False)
    layer._checkpoint_alignment = GDN_CHECKPOINT_ALIGNMENT
    layer._max_num_batched_tokens = config.scheduler_config.max_num_batched_tokens
    layer._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=layer.conv_kernel_size - 1)


def ensure_gdn_checkpoint_workspace(layer, tensor):
    if getattr(layer, "_exports_checkpoints", False) and layer._ascend_checkpoint_workspace is None:
        # Allocate during the profiling forward, including when its metadata is
        # None, so KV-cache sizing accounts for the persistent FP32 snapshots.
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
                and workspace.dtype == torch.float32
                and workspace.device == tensor.device
            ):
                layer._ascend_checkpoint_workspace = workspace
                return
        layer._ascend_checkpoint_workspace = tensor.new_empty(shape, dtype=torch.float32)


@lru_cache(maxsize=32)
def _segment_metadata(lengths: tuple[int, ...]):
    # All GDN layers in a batch share the same host descriptors.
    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata

    starts = torch.tensor((0, *lengths), dtype=torch.int32, device="cpu").cumsum(0, dtype=torch.int32)
    return _build_non_spec_chunked_prefill_metadata(None, starts, starts.device, build_device_metadata=False)


def _actual_seq_lengths(meta, device: torch.device) -> torch.Tensor:
    """Return device-side segment lengths cached on the shared metadata."""
    lengths = getattr(meta, "_ascend_actual_seq_lengths", None)
    if lengths is None or lengths.device != device:
        cu_seqlens = meta.cu_seqlens_host
        lengths = torch.tensor(
            [end - start for start, end in zip(cu_seqlens, cu_seqlens[1:])],
            dtype=torch.int32,
            device=device,
        )
        meta._ascend_actual_seq_lengths = lengths
    return lengths


def _cache_rounding_needed(final_dtype: torch.dtype, cache_dtype: torch.dtype) -> bool:
    """Whether a cache-dtype round trip can change the exported state values."""
    if final_dtype == cache_dtype:
        return False
    # An FP32 cache represents every BF16/FP16 value exactly; writing the
    # lower-precision state into the FP32 workspace is already lossless.
    return not (cache_dtype == torch.float32 and final_dtype in (torch.bfloat16, torch.float16))


def _copy_checkpoint_states(checkpoint, offsets, final, states, cache_dtype) -> list[int] | None:
    """Store prefix states in the FP32 workspace with cache-dtype rounding."""
    if not _cache_rounding_needed(final.dtype, cache_dtype):
        states.copy_(final)
        return None
    # The checkpoint metadata is shared by all GDN layers in the batch.
    # Materialize this host view only on the mixed-dtype path and retain it
    # for subsequent layers instead of synchronizing every layer.
    valid_offsets = getattr(checkpoint, "valid_offsets", None)
    if valid_offsets is None:
        valid_state_mask = getattr(checkpoint, "valid_state_mask", None)
        if valid_state_mask is not None:
            valid_offsets = [
                offset if valid else 0 for offset, valid in zip(offsets, valid_state_mask.detach().cpu().tolist())
            ]
        else:
            valid_offsets = checkpoint.checkpoint_offsets.detach().cpu().tolist()
        checkpoint.valid_offsets = valid_offsets
    valid = checkpoint.checkpoint_offsets.to(device=final.device).view(-1, 1, 1, 1) > 0
    states.copy_(torch.where(valid, final.to(cache_dtype).to(final.dtype), final))
    return valid_offsets


def _run_checkpoint_prefill(inputs, initial_state, chunk, checkpoint, states, cache_dtype, run):
    """Run prefix/suffix segmented prefill around one exported checkpoint offset."""
    if checkpoint is None or not any(checkpoint.offsets):
        return run(inputs, initial_state, chunk)

    # Split only rows with a checkpoint. A single request uses tensor views.
    offsets = checkpoint.offsets
    starts = chunk.cu_seqlens_host
    prefixes, suffixes, rows = [], [], []
    for row, offset in enumerate(offsets):
        start, end = starts[row], starts[row + 1]
        prefixes.append((start, start + offset if offset else end))
        if offset:
            rows.append(row)
            suffixes.append((start + offset, end))

    def segments(spans):
        if len(spans) == 1:
            start, end = spans[0]
            return tuple(t[:, start:end] for t in inputs)
        return tuple(torch.cat([t[:, start:end] for start, end in spans], dim=1) for t in inputs)

    lengths = tuple(end - start for start, end in prefixes)
    output, final = run(segments(prefixes), initial_state, _segment_metadata(lengths))
    # Continue from the same rounded state that a prefix-cache hit restores.
    # The builder masks offsets for rows without a reserved cache page.
    valid_offsets = _copy_checkpoint_states(checkpoint, offsets, final, states, cache_dtype)
    suffix_lengths = tuple(end - start for start, end in suffixes)
    suffix_state = states if len(rows) == len(offsets) else states[rows]
    all_valid_offsets = valid_offsets is None or all(valid_offsets[row] > 0 for row in rows)
    if all_valid_offsets:
        tail, tail_final = run(
            segments(suffixes), suffix_state.to(initial_state.dtype), _segment_metadata(suffix_lengths)
        )
    else:
        assert valid_offsets is not None
        tail_parts: list[torch.Tensor | None] = [None] * len(rows)
        tail_states: list[torch.Tensor | None] = [None] * len(rows)
        for use_cache_dtype in (True, False):
            selected = [index for index, row in enumerate(rows) if (valid_offsets[row] > 0) == use_cache_dtype]
            if not selected:
                continue
            selected_spans = [suffixes[index] for index in selected]
            selected_lengths = tuple(end - start for start, end in selected_spans)
            selected_index = torch.tensor(selected, device=suffix_state.device, dtype=torch.long)
            selected_state = suffix_state.index_select(0, selected_index)
            if use_cache_dtype:
                selected_state = selected_state.to(initial_state.dtype)
            selected_tail, selected_final = run(
                segments(selected_spans), selected_state, _segment_metadata(selected_lengths)
            )
            for index, part in zip(selected, selected_tail.split(selected_lengths, dim=1)):
                tail_parts[index] = part
            for index, state in zip(selected, selected_final.unbind(0)):
                tail_states[index] = state.to(final.dtype)
        assert all(part is not None for part in tail_parts)
        assert all(state is not None for state in tail_states)
        tail = torch.cat([part for part in tail_parts if part is not None], dim=1)
        tail_final = torch.stack([state for state in tail_states if state is not None])
    if len(offsets) == 1:
        return torch.cat((output, tail), dim=1), tail_final

    parts = []
    tails = iter(tail.split(suffix_lengths, dim=1))
    for prefix, offset in zip(output.split(lengths, dim=1), offsets):
        parts.append(prefix)
        if offset:
            parts.append(next(tails))
    final[rows] = tail_final
    return torch.cat(parts, dim=1), final


def _run_fla_prefill(inputs, initial_state, chunk, checkpoint, states, cache_dtype, fused_fwd):
    """Run checkpointed prefill with the FLA NPU fused kernel."""
    scale = inputs[1].shape[-1] ** -0.5

    def run(tensors, state, meta):
        return DeviceOperator.fla_gdn_prefill(
            q=tensors[0],
            k=tensors[1],
            v=tensors[2],
            g=tensors[3],
            beta=tensors[4],
            initial_state=state,
            scale=scale,
            prebuilt_meta=meta,
            fused_fwd=fused_fwd,
            disable_recompute=True,
        )

    return _run_checkpoint_prefill(inputs, initial_state, chunk, checkpoint, states, cache_dtype, run)


def _run_cann_prefill(inputs, initial_state, chunk, checkpoint, states, cache_dtype):
    """Run checkpointed prefill with the CANN builtin ChunkGatedDeltaRule."""
    q, k, v, g, beta = inputs
    # Normalize the whole batch once so prefix and suffix segments do not
    # repeat the L2 normalization. The builtin operator has no norm inside.
    # l2norm_fwd returns a contiguous tensor for contiguous input.
    q = l2norm_fwd(q.contiguous())
    k = l2norm_fwd(k.contiguous())
    # Copy once up front so prefix/suffix slices remain contiguous views.
    v = v.contiguous()
    g = g.to(torch.float32).contiguous()
    beta = beta.to(v.dtype).contiguous()
    prepared = (q, k, v, g, beta)
    scale = k.shape[-1] ** -0.5

    def run(tensors, state, meta):
        return DeviceOperator.cann_gdn_prefill(
            q=tensors[0],
            k=tensors[1],
            v=tensors[2],
            g=tensors[3],
            beta=tensors[4],
            initial_state=state,
            scale=scale,
            actual_seq_lengths=_actual_seq_lengths(meta, tensors[0].device),
        )

    return _run_checkpoint_prefill(prepared, initial_state, chunk, checkpoint, states, cache_dtype, run)


def project_checkpoint_output(out_proj, hidden_states, metadata):
    # Match the original two GEMM shapes for a single prefill. Changing the
    # row count can change quantized projection rounding at the cache boundary.
    offsets = getattr(getattr(metadata, "checkpoint", None), "offsets", None)
    if (
        offsets
        and len(offsets) == 1
        and not metadata.num_decodes
        and not metadata.num_spec_decodes
        and 0 < offsets[0] < hidden_states.shape[0]
    ):
        cut = offsets[0]
        prefix, _ = out_proj(hidden_states[:cut])
        suffix, _ = out_proj(hidden_states[cut:])
        return torch.cat((prefix, suffix), dim=0)
    out, _ = out_proj(hidden_states)
    return out


def run_gdn_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    states = None if checkpoint is None else layer._ascend_checkpoint_workspace[: initial_state.shape[0]]
    chunk = metadata.non_spec_prefill_metadata.chunk
    profile = get_current_hardware_profile()
    has_offsets = checkpoint is None or getattr(checkpoint, "offsets", None) is not None
    npu_bf16 = q.device.type == "npu" and q.dtype == torch.bfloat16
    use_cann = (
        npu_bf16
        and has_offsets
        and profile.device_adaptor_family == DeviceAdaptorFamily.STANDARD
        and getattr(layer, "_ascend_cann_gdn_prefill", False)
    )
    if use_cann:
        from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention

        use_cann = AscendGatedDeltaNetAttention._probe_fused_chunk()
        if use_cann:
            logger.info_once("GDN internal checkpoint prefill uses the CANN builtin segmented path.")

    fused_fwd = None
    if not use_cann and npu_bf16 and has_offsets and profile.supports(HardwareCapability.FLA_GDN_PREFILL):
        from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op

        fused_fwd = _get_fla_gdn_prefill_op()

    if not use_cann and fused_fwd is None and getattr(layer, "_ascend_checkpoint_chunk32", False):
        raise RuntimeError("GDN checkpoint prefill with raw beta requires the chunk32 FLA kernel and host offsets")
    if use_cann:
        output, final_state = _run_cann_prefill(
            (q, k, v, g, beta), initial_state, chunk, checkpoint, states, layer.kv_cache[1].dtype
        )
    elif fused_fwd is not None:
        output, final_state = _run_fla_prefill(
            (q, k, v, g, beta), initial_state, chunk, checkpoint, states, layer.kv_cache[1].dtype, fused_fwd
        )
    else:
        output, final_state = chunk_gated_delta_rule_checkpoint(
            q,
            k,
            v,
            g,
            beta,
            initial_state.transpose(-1, -2),
            cu_seqlens,
            chunk,
            states,
            None if checkpoint is None else checkpoint.checkpoint_offsets,
            checkpoint_state_dtype=layer.kv_cache[1].dtype,
        )
        final_state = final_state.transpose(-1, -2).contiguous()
    if checkpoint is not None:
        # Ascend's conv state is [page, history, channel]; the shared exporter
        # accepts [page, channel, history]. Preserve its padded page strides.
        # TODO(vllm-ascend): Remove this version gate when v0.36.0 support ends;
        # upstream vllm commit 60d79086 added the optional `trackers` argument to
        # MambaPrefillCheckpointExporter.export on main.
        # Ascend's GDN kv_cache is (conv_state, ssm_state), plus an FP32
        # RecoverSSM state when enabled (use_replayssm is forced False there).
        # No ReplaySSM trackers are allocated, so never pass ssm_state as one.
        layer._checkpoint_exporter.export(
            checkpoint,
            raw_qkv=raw_qkv,
            conv_state=layer.kv_cache[0].transpose(-1, -2),
            recurrent_checkpoint=states,
            recurrent_state=layer.kv_cache[1],
            cu_seqlens=cu_seqlens,
            **(
                {}
                if vllm_version_is("0.36.0")
                else {"trackers": layer.kv_cache[-1] if (layer.use_replayssm and len(layer.kv_cache) > 2) else None}
            ),
        )
    return output, final_state
