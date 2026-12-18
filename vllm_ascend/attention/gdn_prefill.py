# SPDX-License-Identifier: Apache-2.0
"""A5 TP1 non-speculative GDN. No tensor retained across scheduler steps."""

import math

import torch
from vllm.logger import init_logger
from vllm.triton_utils import triton

from vllm_ascend.attention import gdn as g
from vllm_ascend.ops.gdn_checkpoint import export_fla_checkpoint_states, export_fla_fp32_checkpoint
from vllm_ascend.ops.triton.fused_gdn_gating import (
    fused_gdn_gating_kernel,
    get_vectorcore_num,
)
from vllm_ascend.ops.triton.mamba.joint_state import NULL_BLOCK_ID, _store_gdn_states
from vllm_ascend.ops.triton.mamba.state_index import (
    _gather_ssm_states_kernel,
)

# Only cache compiled handles, never device tensors or a specific stream.
# The normal Triton path remains authoritative on misses and unsupported versions.
_launchers = {}


def _launch(fn, grid, count, *args, **opts):
    tensors, scalars = args[:count], args[count:]
    key = (fn, grid, tuple((t.device, t.dtype, t.data_ptr() % 128) for t in tensors), scalars, tuple(opts.items()))
    runner = _launchers.get(key)
    if runner is not None:
        runner(*args, *(v for k, v in opts.items() if k != "num_warps"))
        return
    compiled = fn[grid](*args, **opts)
    if len(_launchers) < 256 and hasattr(compiled, "__getitem__"):
        _launchers[key] = compiled[tuple(grid) + (1,) * (3 - len(grid))]


fla_prefill = g._get_fla_gdn_prefill_op()
logger = init_logger(__name__)
logger.info_once("Dispatching A5 GDN prefill with shared batch workspace")


def _prepare_plan(metadata, decode_tokens):
    pm = metadata.non_spec_prefill_metadata
    c = pm.causal_conv1d
    starts = c.query_start_loc
    idx = c.cache_indices
    init = c.initial_state_mode
    if decode_tokens:
        dm = metadata.non_spec_decode_metadata
        dc = dm.causal_conv1d
        dec = (
            g._normalize_causal_cache_indices(dc.cache_indices[:decode_tokens]),
            dc.query_start_loc[: decode_tokens + 1],
            dm.actual_seq_lengths,
            g._flatten_recurrent_state_indices(metadata.non_spec_state_indices_tensor, decode_tokens),
        )
        starts = (
            metadata.prefill_query_start_loc
            if metadata.prefill_query_start_loc.numel() == starts.numel() - decode_tokens
            else starts[decode_tokens:] - decode_tokens
        )
        idx = idx[decode_tokens:]
        if init is not None:
            init = init[decode_tokens:]
    else:
        dec = None
    metadata._gdn_conv_plan = (dec, starts, g._normalize_causal_cache_indices(idx), init)
    return metadata._gdn_conv_plan


def run_prefill(layer, metadata, mixed_qkv, b, a, out):
    """Run the unpadded rows. Metadata owns temporaries for its serial layers only."""
    num_tokens = metadata.num_actual_tokens
    decode_tokens = metadata.num_decode_tokens
    dec, starts, idx, init = getattr(metadata, "_gdn_conv_plan", None) or _prepare_plan(metadata, decode_tokens)
    conv, state = layer.kv_cache[:2]
    w = g._get_packed_conv_weights(layer)
    bias = layer.conv1d.bias
    act = "silu" if layer.activation else None
    key_heads, value_heads = layer.num_k_heads, layer.num_v_heads
    raw = mixed_qkv[decode_tokens:num_tokens]
    if decode_tokens:
        conv_indices, decode_starts, lens, decode_indices = dec
        dx = mixed_qkv[:decode_tokens]
        y = g.causal_conv1d_update(
            dx,
            conv,
            w,
            bias=bias,
            activation=act,
            conv_state_indices=conv_indices,
            query_start_loc=decode_starts,
            max_query_len=1,
            null_block_id=0,
            out=torch.empty_like(dx),
        )
        dq, dk, dv = y.view(decode_tokens, key_heads * 2 + value_heads, 128).split(
            (key_heads, key_heads, value_heads), 1
        )
    y = g.causal_conv1d_fn(
        raw,
        w,
        bias,
        conv_states=conv,
        query_start_loc=starts,
        cache_indices=idx,
        has_initial_state=init,
        activation=act,
        pad_slot_id=g.PAD_SLOT_ID,
        null_block_id=0,
        head_num=2 * key_heads + value_heads,
    )
    # The head-first convolution already provides contiguous BNSD slices.
    q, k, v = y.unsqueeze(0).split((key_heads, key_heads, value_heads), 1)
    if decode_tokens:
        decode_output = g.recurrent_gated_delta_rule(
            dq,
            dk,
            dv,
            state,
            g=a[:decode_tokens],
            beta=b[:decode_tokens],
            scale=128**-0.5,
            actual_seq_lengths=lens,
            ssm_state_indices=decode_indices,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            A_log=layer.A_log,
            dt_bias=getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias),
        )
    prefill_a, prefill_b = a[decode_tokens:num_tokens].contiguous(), b[decode_tokens:num_tokens].contiguous()
    gate, beta, initial_state = _prepare_inputs(metadata, state, prefill_a, prefill_b, layer.A_log, layer.dt_bias)
    chunk = metadata.non_spec_prefill_metadata.chunk
    checkpoint = metadata.checkpoint is not None
    snapshot = None
    snapshot_args = {}
    if checkpoint and state.dtype == torch.float32:
        snapshot = layer._ascend_checkpoint_workspace[: initial_state.shape[0]]
        snapshot_args = dict(checkpoint_offsets=metadata.checkpoint.checkpoint_offsets, checkpoint_state=snapshot)
    return_chunks = checkpoint and snapshot is None
    if chunk.keep_meta is None and q.is_contiguous() and k.is_contiguous() and v.is_contiguous():
        res = fla_prefill(
            q,
            k,
            v,
            gate,
            beta,
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=32,
            cu_seqlens=chunk.cu_seqlens_host,
            chunk_indices=chunk.chunk_indices_chunk32_host,
            scale=128**-0.5,
            layout="BNSD",
            use_exp2=False,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            disable_recompute=False,
            state_v_first=True,
            **({"return_intermediate_states": True} if return_chunks else snapshot_args),
        )
        prefill_output, last = res[:2]
        if return_chunks:
            snapshot = res[5]
    else:
        prefill_output, last, *states = g.DeviceOperator.fla_gdn_prefill(
            q=q.transpose(1, 2),
            k=k.transpose(1, 2),
            v=v.transpose(1, 2),
            g=gate,
            beta=beta,
            initial_state=initial_state,
            scale=128**-0.5,
            prebuilt_meta=chunk,
            fused_fwd=fla_prefill,
            return_intermediate_states=return_chunks,
            **snapshot_args,
        )
        if return_chunks:
            snapshot = states[0]
    stored = False
    if snapshot_args:
        export_fla_fp32_checkpoint(layer, metadata, raw, snapshot, last)
        logger.info_once(
            "GDN prefill reuse with FLA snapshot, cache=%s initial=%s snapshot=%s final=%s",
            state.dtype,
            initial_state.dtype,
            snapshot.dtype,
            last.dtype,
        )
    elif return_chunks:
        stored = _store_states(layer, metadata, raw, snapshot, last)
    if not stored:
        g.scatter_ssm_states_(state, metadata.prefill_state_indices, last.to(state.dtype).contiguous())
    merged = (
        torch.cat((decode_output, prefill_output.squeeze(0)), dim=0) if decode_tokens else prefill_output.squeeze(0)
    )
    out[:num_tokens].copy_(merged)
    g.maybe_save_kv_layer_to_connector(layer.prefix, [])


def _prepare_inputs(metadata, state, prefill_a, prefill_b, a_log, bias):
    plan = getattr(metadata, "_gdn_workspace", None)
    # Keep rows local to the metadata object, never to a layer or global cache.
    if plan is None:
        cores = get_vectorcore_num()
        t, h = prefill_a.shape
        ids = metadata.prefill_state_indices
        has = metadata.prefill_has_initial_state
        size = math.prod(state.shape[1:])
        ts = (1, t, h)
        gate = torch.empty(ts, dtype=torch.float32, device=prefill_a.device)
        beta = torch.empty(ts, dtype=prefill_b.dtype, device=prefill_a.device)
        initial_state = torch.empty((ids.numel(), *state.shape[1:]), dtype=state.dtype, device=state.device)
        plan = metadata._gdn_workspace = (
            gate,
            beta,
            initial_state,
            ids,
            has,
            (triton.cdiv(size, 1024), ids.numel()),
            size,
            t,
            h,
            cores,
            triton.cdiv(triton.cdiv(t, cores), 64),
        )
    gate, beta, initial_state, ids, has, grid, size, t, h, cores, ri = plan
    _launch(
        fused_gdn_gating_kernel,
        (cores, 1),
        6,
        gate,
        beta,
        a_log,
        prefill_a,
        prefill_b,
        bias,
        1,
        h,
        t,
        1.0,
        20.0,
        OUTPUT_RAW_BETA=True,
        BLK_HEADS=8,
        BLK_BATCHES=64,
        ROW_ITER=ri,
    )
    _launch(
        _gather_ssm_states_kernel,
        grid,
        4,
        state,
        ids,
        has,
        initial_state,
        state.stride(0),
        ids.stride(0),
        has.stride(0),
        row_size=size,
        BLOCK_SIZE=1024,
        num_warps=8,
    )
    return gate, beta, initial_state


def _store_states(layer, metadata, raw, snapshot, last):
    conv, state = layer.kv_cache[:2]
    checkpoint = metadata.checkpoint
    active = metadata.prefill_state_indices
    sel = metadata.non_spec_prefill_metadata.fla_checkpoint_selection
    history = layer.conv_kernel_size - 1
    if (
        sel is None
        or sel.is_final is not None
        or sel.chunk_count != snapshot.shape[1]
        or last.shape[0] != active.numel()
    ):
        return export_fla_checkpoint_states(layer, metadata, raw, snapshot, last)
    # Validate the fused write on the first compatible layer. Each layer
    # still supplies its own state storage and checkpoint destination IDs.
    layout = (
        conv.stride(),
        state.stride(),
        snapshot.stride(),
        last.stride(),
        history,
        raw.shape[1],
        last.shape,
        snapshot.shape,
        last.dtype,
        snapshot.dtype,
    )
    if not getattr(metadata, "_gdn_store_layout", False):
        ok = export_fla_checkpoint_states(layer, metadata, raw, snapshot, last)
        if ok:
            metadata._gdn_store_layout = layout
        return ok
    if metadata._gdn_store_layout != layout:
        return export_fla_checkpoint_states(layer, metadata, raw, snapshot, last)
    size = last.numel() // active.numel()
    width = raw.shape[1]
    a = checkpoint.checkpoint_offsets
    _launch(
        _store_gdn_states,
        (triton.cdiv(max(size, width * history), 4096), active.numel()),
        10,
        raw,
        conv,
        snapshot[0],
        state,
        last,
        metadata.prefill_query_start_loc,
        a,
        checkpoint.state_indices,
        sel.indices,
        active,
        raw.stride(0),
        conv.stride(0),
        conv.stride(1),
        snapshot.stride(1),
        state.stride(0),
        last.stride(0),
        active.stride(0),
        a.stride(0),
        width,
        history,
        size,
        NULL_BLOCK_ID,
        4096,
    )
    return True
