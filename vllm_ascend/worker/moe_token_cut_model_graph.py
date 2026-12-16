# SPDX-License-Identifier: Apache-2.0
"""Experimental fixed-capacity Qwen decode graph, including native cut/refill.

ACLGraphWrapper owns capture/replay; this adapter supplies buffers and updates.
Host scheduling and cache selection surround the graph, never run within it.
Unlike the operator smoke, this captures embedding, every Attention, routing,
cut/rebatch, MC2 dispatch/GMM/combine and the final normalization together.
"""

import json
import os
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from itertools import islice
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torch.distributed as dist
import torch_npu

from vllm_ascend.ops.fused_moe.moe_token_cut import MAX_MOE_TOKEN_CUT_BATCH_SIZE, MoETokenCutOutput
from vllm_ascend.ops.fused_moe.moe_token_cut_native import (
    MOE_TOKEN_CUT_SCHEMA,
    REBATCH_AND_UPDATE_SCHEMA,
    invoke_native_op,
)
from vllm_ascend.worker.moe_token_cut_graph_buffers import MoETokenCutGraphBuffers
from vllm_ascend.worker.moe_token_cut_native_rebatch import (
    INT32_MAX,
    REBATCH_CAPACITY,
    NativeRebatchRows,
    NativeRebatchStore,
    NativeRestoreContext,
    NativeResumeCheckpoint,
    checked_int32,
)

# Keep native scalar writes/cache maintenance in disjoint 64-byte slots, as
# in the supplied kernel's cache-line layout; do not pack adjacent int32s.
_CACHE_COUNT_SLOT_BYTES = 64
_INT32_BYTES = 4


def pd_graph_cut_controls(state):
    """Return the local cut vote and the scheduled-restore flag for EP agreement."""
    ids = state._request_ids
    restoring = any(rid in state._resume_checkpoints for rid in ids)
    # Fresh single-token decode starts with one live row per request. With
    # no scheduled restore the live count can only shrink through the MoEs.
    # The native kernel requires batchSize > cutCountThreshold to delete.
    # Keep the original vote when a restore can change the layer's live rows.
    allow_cut = state.allow_cut_this_forward and (restoring or len(ids) > state.policy.cut_count_threshold)
    return allow_cut, restoring


def bounded_runner_slots(runner, metadata, num_rows):
    """Prove int64 slot conversion from the standard runner producer only.

    A slot is block_id * block_size + offset, or -1. Capacity alone is not
    proof for an arbitrary Tensor: require the exact owned slot/table views,
    the non-hybrid/non-DCP producer and valid committed Host block IDs too.
    No device Tensor values are read here. Unknown layouts use checked_int32.
    """
    slots = getattr(metadata, "slot_mapping", None)
    if not isinstance(slots, torch.Tensor) or slots.ndim != 1 or slots.dtype != torch.int64 or num_rows <= 0:
        return False
    table = getattr(metadata, "block_tables", None)
    if not isinstance(table, torch.Tensor) or table.ndim != 2 or table.dtype != torch.int32:
        return False
    groups = getattr(getattr(getattr(runner, "input_batch", None), "block_table", None), "block_tables", ())
    num_blocks = getattr(getattr(runner, "kv_cache_config", None), "num_blocks", None)
    if not isinstance(num_blocks, int) or num_blocks <= 0:
        return False

    def owned_prefix(value, owner):
        return (
            isinstance(value, torch.Tensor)
            and isinstance(owner, torch.Tensor)
            and value.ndim == owner.ndim
            and value.ndim > 0
            and value.dtype == owner.dtype
            and value.device == owner.device
            and value.data_ptr() == owner.data_ptr()
            and value.stride() == owner.stride()
            and num_rows <= value.shape[0] <= owner.shape[0]
            and value.shape[1:] == owner.shape[1:]
        )

    for group in groups:
        if not owned_prefix(slots, getattr(getattr(group, "slot_mapping", None), "gpu", None)):
            continue
        owned_table = getattr(group, "block_table", None)
        if not owned_prefix(table, getattr(owned_table, "gpu", None)):
            continue
        block_size = getattr(group, "block_size", None)
        if (
            getattr(group, "dcp_world_size", None) != 1
            or getattr(group, "use_hybrid_blocks", None) is not False
            or getattr(group, "is_mamba_group", None) is not False
            or not isinstance(block_size, int)
            or block_size <= 0
            or getattr(group, "physical_block_size", None) != block_size
            or getattr(group, "blocks_per_phys_block", None) != 1
            or num_blocks * block_size - 1 > INT32_MAX
        ):
            return False
        host_table = getattr(owned_table, "np", None)
        counts = getattr(group, "num_blocks_per_row", None)
        if not isinstance(host_table, np.ndarray) or not isinstance(counts, np.ndarray) or host_table.ndim != 2:
            return False
        if len(counts) < num_rows or host_table.shape[0] < num_rows or host_table.shape[1:] != table.shape[1:]:
            return False
        # CPU buffers are committed by _prepare_inputs before model execution;
        # synchronous token-cut scheduling keeps them stable until this call.
        for row in range(num_rows):
            used = int(counts[row])
            if not 0 < used <= host_table.shape[1]:
                return False
            ids = host_table[row, :used]
            if int(ids.min()) < 0 or int(ids.max()) >= num_blocks:
                return False
        return True
    return False


class CapturedReadyWait:
    """Replay only an external-event wait/reset, never any model operations.

    Value-based ExternalEvent rejects a second host wait unless host record
    was called again. A record node replayed by the model graph does not
    re-arm that host flag. Capture the consumer once as well, so both sides
    of the handshake repeat on device without issuing another host wait.
    """

    def __init__(self, ready, stream):
        self.ready = ready  # Keep the event storage alive with the graph.
        self.stream = stream
        self.graph = torch.npu.NPUGraph()
        # Startup only, after the dummy model has completed and all gates
        # are released. Seed the wait so capture cannot block the update stream.
        with torch.npu.stream(stream):
            ready.record(stream)
        with torch.npu.graph(self.graph, stream=stream):
            ready.wait(stream)
            ready.reset(stream)
        stream.synchronize()
        # Drain a known signal through the captured consumer. This also leaves
        # no dummy-capture readiness for the first real replay to consume,
        # whether this runtime executes nodes while recording or only on replay.
        with torch.npu.stream(stream):
            ready.record(stream)
            self.graph.replay()
        stream.synchronize()

    def wait(self):
        # No record here: only the current model layer may signal readiness.
        with torch.npu.stream(self.stream):
            self.graph.replay()


def drain_startup_gates(events, stream):
    """Leave external gates unsignaled after all capture work has completed.

    Value-based ExternalEvent.reset() is a no-op. Capture-time gate records
    may survive capture without being consumed by model wait nodes. Overwrite
    each signal with a known record, then consume it through a real wait.
    A new host record also rearms the single-host-wait guard. Never call this
    with a live model replay: it would release that model's gate prematurely.
    """
    with torch.npu.stream(stream):
        for event in events:
            event.record(stream)
            event.wait(stream)
            event.reset(stream)
    stream.synchronize()


def _work_graph_fusion_flags():
    """Return (fuse_norm_quant, fuse_qknorm_rope) aligned 1-to-1 with baseline mode=3."""
    from vllm.config import CompilationMode, get_current_vllm_config

    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.utils import is_310p

    vllm_config = get_current_vllm_config()
    if vllm_config.compilation_config.mode != CompilationMode.VLLM_COMPILE:
        return False, False
    ascend_comp = get_ascend_config().ascend_compilation_config
    fuse_norm_quant = bool(ascend_comp.fuse_norm_quant and not is_310p())
    fuse_qknorm_rope = bool(ascend_comp.fuse_qknorm_rope)
    return fuse_norm_quant, fuse_qknorm_rope


def _run_work_graph_norm_and_attn(
    layer,
    positions: torch.Tensor,
    hidden: torch.Tensor,
    residual: torch.Tensor | None,
    *,
    fuse_norm_quant: bool,
    fuse_qknorm_rope: bool,
):
    """Run input_layernorm + self_attn using the exact same fusions as baseline mode=3."""
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.rotary_embedding import AscendMRotaryEmbedding
    from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod

    norm = layer.input_layernorm
    attn = layer.self_attn
    qkv_proj = attn.qkv_proj
    did_nq = False
    did_qkr = False

    if residual is None:
        residual = hidden
        hidden = norm(hidden)
        if not fuse_qknorm_rope:
            return attn(positions=positions, hidden_states=hidden), residual, False, False
        qkv, _ = qkv_proj(hidden)
    else:
        norm_bias = getattr(norm, "bias", None)
        scheme = getattr(getattr(qkv_proj, "quant_method", None), "quant_method", None)
        if fuse_norm_quant and hasattr(qkv_proj, "aclnn_input_scale") and hasattr(qkv_proj, "aclnn_input_offset"):
            # Exact parity with AddRMSNormQuantFusionPass (static W8A8).
            if norm_bias is not None:
                out = torch.ops.npu.npu_add_rms_norm_quant(
                    hidden,
                    residual,
                    norm.weight,
                    qkv_proj.aclnn_input_scale,
                    qkv_proj.aclnn_input_offset,
                    epsilon=norm.variance_epsilon,
                    beta=norm_bias,
                )
            else:
                out = torch.ops.npu.npu_add_rms_norm_quant(
                    hidden,
                    residual,
                    norm.weight,
                    qkv_proj.aclnn_input_scale,
                    qkv_proj.aclnn_input_offset,
                    epsilon=norm.variance_epsilon,
                )
            qkv_input, residual = out[0], out[2]
            qkv, _ = qkv_proj(qkv_input)
            did_nq = True
        elif (
            fuse_norm_quant
            and isinstance(scheme, AscendW8A8DynamicLinearMethod)
            and getattr(scheme, "act_quant_type", None) == torch.int8
            and getattr(qkv_proj, "tp_size", 1) == 1
        ):
            # Exact parity with AddRMSNormDynamicQuantPattern (dynamic W8A8).
            if norm_bias is not None:
                out = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
                    hidden,
                    residual,
                    norm.weight,
                    epsilon=norm.variance_epsilon,
                    output_mask=[True, False],
                    beta=norm_bias,
                )
            else:
                out = torch.ops.npu.npu_add_rms_norm_dynamic_quant(
                    hidden,
                    residual,
                    norm.weight,
                    epsilon=norm.variance_epsilon,
                    output_mask=[True, False],
                )
            quantized_x, pertoken_scale, residual = out[0], out[3], out[2]
            qkv_bias = None if getattr(qkv_proj, "skip_bias_add", False) else getattr(qkv_proj, "bias", None)
            qkv = torch_npu.npu_quant_matmul(
                quantized_x,
                qkv_proj.weight,
                qkv_proj.weight_scale,
                pertoken_scale=pertoken_scale,
                bias=qkv_bias,
                output_dtype=hidden.dtype,
            )
            did_nq = True
        else:
            hidden, residual = norm(hidden, residual)
            if not fuse_qknorm_rope:
                return attn(positions=positions, hidden_states=hidden), residual, False, False
            qkv, _ = qkv_proj(hidden)

    can_fuse_qkr = (
        fuse_qknorm_rope
        and qkv.dtype == torch.bfloat16
        and hasattr(attn, "q_norm")
        and hasattr(attn, "k_norm")
        and hasattr(attn, "rotary_emb")
        and not isinstance(attn.rotary_emb, AscendMRotaryEmbedding)
        and getattr(attn, "head_dim", None) == 128
        and getattr(attn.q_norm, "variance_epsilon", None) in (1e-6, 1e-5)
        and getattr(attn.rotary_emb, "is_neox_style", True)
    )
    if can_fuse_qkr:
        # Exact parity with QKNormRopeFusionPass.
        q_bias = getattr(attn.q_norm, "bias", None) if getattr(attn.q_norm, "bias_loaded", False) else None
        k_bias = getattr(attn.k_norm, "bias", None) if getattr(attn.k_norm, "bias_loaded", False) else None
        q, k, v = DeviceOperator.split_qkv_rmsnorm_rope(
            input=qkv,
            q_weight=attn.q_norm.weight,
            k_weight=attn.k_norm.weight,
            q_hidden_size=attn.q_size,
            kv_hidden_size=attn.kv_size,
            head_dim=attn.head_dim,
            eps=attn.q_norm.variance_epsilon,
            q_bias=q_bias,
            k_bias=k_bias,
            cos_sin_cache=attn.rotary_emb.cos_sin_cache,
            positions=positions,
        )
        did_qkr = True
    else:
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q_by_head = q.view(*q.shape[:-1], q.shape[-1] // attn.head_dim, attn.head_dim)
        q = attn.q_norm(q_by_head).view(q.shape)
        k_by_head = k.view(*k.shape[:-1], k.shape[-1] // attn.head_dim, attn.head_dim)
        k = attn.k_norm(k_by_head).view(k.shape)
        q, k = attn.rotary_emb(positions, q, k)

    attn_output = attn.attn(q, k, v)
    output, _ = attn.o_proj(attn_output)
    return output, residual, did_nq, did_qkr


class ModelGraphFrame:
    """Fixed buffers and captured layer operations, independent of graph launch."""

    def __init__(self, state, capacity, device, block_columns, *, identity_only=False):
        self.state, self.capacity, self.device = state, capacity, device
        self.identity_only = identity_only
        self.input_ids = torch.zeros(capacity, dtype=torch.long, device=device)
        self.residual_zero = torch.zeros((), dtype=torch.bfloat16, device=device)
        self.ids = torch.full((capacity,), -1, dtype=torch.int32, device=device)
        self.count = torch.zeros(1, dtype=torch.int32, device=device)
        self.shared_controls = {
            "req_id_list": torch.full((REBATCH_CAPACITY,), -1, dtype=torch.int32, device=device),
            "discard_label": torch.zeros(REBATCH_CAPACITY, dtype=torch.int32, device=device),
            **{
                name: torch.zeros(1, dtype=torch.int32, device=device)
                for name in ("running_bs", "original_bs", "history_bs")
            },
        }
        # Rebatch indexes fresh metadata by original ledger slot, NOT by the
        # compact activation row of the preceding layer.
        self.original_metadata = {
            "positions": torch.zeros(REBATCH_CAPACITY, dtype=torch.long, device=device),
            "slots": torch.full((REBATCH_CAPACITY,), -1, dtype=torch.int32, device=device),
            "seq_lens": torch.zeros(REBATCH_CAPACITY, dtype=torch.int32, device=device),
            "block_tables": torch.zeros((REBATCH_CAPACITY, block_columns), dtype=torch.int32, device=device),
        }
        # The first-layer metadata and native original-ledger metadata share
        # one allocation. It stays immutable throughout a replay.
        self.positions = self.original_metadata["positions"][:capacity]
        self.slots = self.original_metadata["slots"][:capacity]
        self.lengths = self.original_metadata["seq_lens"][:capacity]
        self.blocks = self.original_metadata["block_tables"][:capacity]
        self.input_numbers_cpu = torch.empty(
            capacity, dtype=torch.int32, device="cpu", pin_memory=torch.device(device).type == "npu"
        )
        self.input_numbers_array = self.input_numbers_cpu.numpy()
        self.restore_metadata = {name: torch.zeros_like(value) for name, value in self.original_metadata.items()}
        self.restore_metadata_ids = torch.full((REBATCH_CAPACITY,), -1, dtype=torch.int32, device=device)
        self.row_numbers = torch.arange(capacity, device=device)
        self.cache_counts = torch.zeros(
            (0 if identity_only else getattr(state, "num_layers", 0), _CACHE_COUNT_SLOT_BYTES // _INT32_BYTES),
            dtype=torch.int32,
            device=device,
        )
        # One allocation per field, with disjoint, cache-line-aligned layer
        # slices. Native signatures still receive their original [96]/[1]
        # contiguous tensors; only step-boundary initialization is batched.
        layer_count = self.cache_counts.shape[0]
        # Durable controls are separate from captured native scratch. A single
        # H2D span commits ownership for all affected layers after finish().
        scalar_pitch = _CACHE_COUNT_SLOT_BYTES // _INT32_BYTES
        self.store_count_offset = 2 * REBATCH_CAPACITY
        self.store_attn_count_offset = self.store_count_offset + scalar_pitch
        self.store_controls = torch.zeros(
            (layer_count, self.store_attn_count_offset + scalar_pitch), dtype=torch.int32, device=device
        )
        self.store_controls[:, : self.store_count_offset].fill_(-1)
        self.store_controls_cpu = torch.empty(
            self.store_controls.shape, dtype=torch.int32, device="cpu", pin_memory=torch.device(device).type == "npu"
        )
        self.store_controls_array = self.store_controls_cpu.numpy()
        self.metadata_indices = torch.empty((layer_count, REBATCH_CAPACITY), dtype=torch.long, device=device)
        self.metadata_indices_cpu = torch.empty(
            self.metadata_indices.shape, dtype=torch.long, device="cpu", pin_memory=torch.device(device).type == "npu"
        )
        self.metadata_indices_array = self.metadata_indices_cpu.numpy()
        # Separate pinned sources let prepare and finish upload indices without
        # overwriting a source still being consumed by the replay stream.
        self.restore_indices_cpu = torch.empty(
            self.metadata_indices.shape, dtype=torch.long, device="cpu", pin_memory=torch.device(device).type == "npu"
        )
        self.restore_indices_array = self.restore_indices_cpu.numpy()
        self.layer_control_banks = {}
        for name, size, dtype in (
            ("active_mask", REBATCH_CAPACITY, torch.bool),
            ("cut_idx_temp", REBATCH_CAPACITY, torch.int8),
            ("prefix_index_temp", REBATCH_CAPACITY, torch.int32),
            ("actual_bs_temp", 1, torch.int32),
            ("enable_cut", 1, torch.int32),
            ("local_cut_count_temp", 1, torch.int32),
            ("en_pad", 1, torch.int32),
            ("moe_ids", REBATCH_CAPACITY, torch.int32),
            ("attn_ids", REBATCH_CAPACITY, torch.int32),
            ("attn_count", 1, torch.int32),
        ):
            item_size = torch.empty((), dtype=dtype).element_size()
            alignment = _CACHE_COUNT_SLOT_BYTES // item_size
            pitch = ((size + alignment - 1) // alignment) * alignment
            self.layer_control_banks[name] = torch.zeros((layer_count, pitch), dtype=dtype, device=device)
        self.layer_control_banks["moe_ids"].fill_(-1)
        self.layer_control_banks["attn_ids"].fill_(-1)
        self.layer_metadata_banks = {
            name: torch.zeros((layer_count, *value.shape), dtype=value.dtype, device=device)
            for name, value in self.original_metadata.items()
        }
        self.cache_counts_cpu = torch.empty(
            self.cache_counts.shape, dtype=torch.int32, device="cpu", pin_memory=torch.device(device).type == "npu"
        )
        self.summary_cpu = {
            name: torch.empty(
                value.shape, dtype=value.dtype, device="cpu", pin_memory=torch.device(device).type == "npu"
            )
            for name, value in self.shared_controls.items()
            if name in ("running_bs", "discard_label", "req_id_list")
        }
        self.output_banks = {}
        self.cache_readback_banks = {
            name: torch.empty(
                value.shape, dtype=value.dtype, device="cpu", pin_memory=torch.device(device).type == "npu"
            )
            for name, value in (
                ("moe_ids", self.layer_control_banks["moe_ids"]),
                ("attn_ids", self.layer_control_banks["attn_ids"]),
                ("seq_lens", self.layer_metadata_banks["seq_lens"]),
            )
        }
        self.cache_metadata_cpu = {}
        self.uniform_lengths_cpu = torch.empty(
            capacity, dtype=torch.int32, device="cpu", pin_memory=torch.device(device).type == "npu"
        )
        self.uniform_attention_lengths = None
        self.known_attention_lengths = {}
        self.input_attention_lengths = None
        self.layers = {}
        self.layer_ordinals = {}
        self.skip_native_layer = identity_only
        self.fresh_request_ids = ()
        self.selected = {}
        self.request_numbers = {}
        self.next_request_number = 0
        self.handles = {}
        self.events = {}
        self.capturing = False
        self.current_layer = None
        self.current_rows = None
        self.current_count = self.shared_controls["running_bs"]
        self.current_mask = None
        self.final_ids = self.shared_controls["req_id_list"]
        self.final_count = self.shared_controls["running_bs"]
        self.generation = 0
        self.allow_cut = False
        self.communicate = False
        self.metadata_templates = {}
        self.attention_tasks = {}
        self._last_length_source = None
        self.attention_workspaces = {}
        self.last_cuts = ()
        self.last_restored = ()

    def prepare_inputs(self, input_ids, positions, metadata, *, bounded_slots=False, reuse_padding=False):
        """Host boundary. Exclude parked requests from Attention on entry."""
        state = self.state
        ids = state._request_ids
        if len(ids) > self.capacity or len(set(ids)) != len(ids):
            raise RuntimeError("model graph requires unique scheduled requests within capacity")
        for rid in ids:
            if rid not in self.request_numbers:
                if self.next_request_number >= INT32_MAX - 1:
                    raise RuntimeError("model graph request ID space exhausted")
                self.request_numbers[rid] = self.next_request_number
                self.next_request_number += 1
        fresh = [i for i, rid in enumerate(ids) if rid not in state._resume_checkpoints]
        previous_n = len(self.fresh_request_ids)
        self.fresh_request_ids = tuple(ids[i] for i in fresh)
        n = len(fresh)
        self.input_attention_lengths = None if n else []
        # Replay reads these entry tensors; native row updates use separate
        # output buffers. After a completed replay only newly inactive rows
        # need their padding restored. Capture/debug still initialize all tails.
        if not reuse_padding or n < previous_n:
            tail = slice(n, previous_n if reuse_padding else None)
            self.input_ids[tail].zero_()
            for name, value in self.original_metadata.items():
                value[tail].fill_(-1 if name == "slots" else 0)
            self.ids[tail].fill_(-1)
        if not reuse_padding or n != previous_n:
            self.count.fill_(n)
        if n:
            if metadata is None:
                raise RuntimeError("scheduled decode graph has no Attention metadata")
            # The common all-fresh batch is already in Scheduler order.
            # No index tensor or gather is needed, including partial batches.
            host_indices = None if n == len(ids) else torch.tensor(fresh, dtype=torch.long, device="cpu")
            indices = None if host_indices is None else host_indices.to(self.device)
            self.input_ids[:n].copy_(input_ids[:n] if indices is None else input_ids.index_select(0, indices))
            self.positions[:n].copy_(positions[:n] if indices is None else positions.index_select(0, indices))
            # This pinned staging buffer is not reused until the preceding
            # replay has completed. Avoid a new tiny device allocation per step.
            self.input_numbers_array[:n] = [self.request_numbers[ids[i]] for i in fresh]
            self.ids[:n].copy_(self.input_numbers_cpu[:n], non_blocking=self.device.type == "npu")
            for target, source in (
                (self.slots, metadata.slot_mapping),
                (self.lengths, metadata.seq_lens),
                (self.blocks, metadata.block_tables),
            ):
                source_indices = indices
                if host_indices is not None:
                    source_indices = host_indices if source.device.type == "cpu" else indices.to(source.device)
                selected = source[:n] if source_indices is None else source.index_select(0, source_indices)
                if not (target is self.slots and bounded_slots and selected.dtype == torch.int64):
                    selected = checked_int32(selected)
                # For proven runner slots, copy_ performs the safe conversion
                # directly into the int32 destination, without round-trip
                # casts/equal or an intermediate int32 device allocation.
                if selected.shape[1:] != target.shape[1:]:
                    raise RuntimeError("model graph KV layout changed")
                if target is self.lengths and selected.device.type == "cpu":
                    # Use the exact values copied into the graph input, not a
                    # separate host estimate of the device sequence lengths.
                    self.input_attention_lengths = selected.tolist()
                target[:n].copy_(selected)

    def prepare_caches(self, *, communicate, allow_cut, allow_restore):
        """Stage only this step's eligible cache subset; durable stores survive."""
        self.communicate, self.allow_cut = communicate, allow_cut
        self.uniform_attention_lengths = None
        self.known_attention_lengths = {}
        scheduled = set(self.state._request_ids)
        restore_count = 0
        # Decide ownership before native scratch controls are reset. An entire
        # selected bucket can be restored in place. Any retained rows must be
        # moved to owned storage before this replay can write new dropped rows.
        sparse_layers = []
        self.selected.clear()
        for layer in self.layers:
            store = self.state._native_rebatch_stores.get(layer)
            if store is None or not store.pending:
                continue
            selected = tuple(rid for rid in store.pending if rid in scheduled) if allow_restore else ()
            if selected != store.pending:
                store.materialize_payload()
            if not selected:
                continue
            self.selected[layer] = selected
            if selected != store.pending[: len(selected)]:
                positions = {rid: index for index, rid in enumerate(store.pending)}
                self.restore_indices_array[layer, : len(selected)] = [positions[rid] for rid in selected]
                sparse_layers.append(layer)
        planned_restore_count = sum(map(len, self.selected.values()))
        if planned_restore_count > self.capacity:
            raise RuntimeError("selected graph restores exceed live capacity")
        if planned_restore_count:
            self.restore_metadata_ids.fill_(-1)
        self.reset_layer_controls(
            communicate=communicate, allow_cut=allow_cut, allow_restore=allow_restore, restore_count=planned_restore_count
        )
        # Each layer owns disjoint outputs and executes once per model replay.
        # Clear all layer tails together before replay, not eight times/layer.
        for bank in self.output_banks.values():
            bank.zero_()
        if sparse_layers:
            begin, end = min(sparse_layers), max(sparse_layers) + 1
            self.metadata_indices[begin:end].copy_(
                self.restore_indices_cpu[begin:end], non_blocking=torch.device(self.device).type == "npu"
            )
        sparse_layers = set(sparse_layers)
        for layer, selected in self.selected.items():
            buffers = self.layers[layer]
            store = self.state._native_rebatch_stores[layer]
            count = len(selected)
            indices = self.metadata_indices[layer, :count] if layer in sparse_layers else None
            end = restore_count + count
            borrow_payload = store.borrows_payload(buffers.cache.rows)
            for name, source in vars(store.rows).items():
                if name in self.restore_metadata:
                    target = self.restore_metadata[name][restore_count:end]
                elif borrow_payload:
                    continue
                else:
                    target = getattr(buffers.cache.rows, name)[:count]
                self.stage_restore_rows(source, target, indices)
            numbers = buffers.cache.moe_ids[:count]
            self.stage_restore_rows(store.moe_ids, numbers, indices)
            self.restore_metadata_ids[restore_count:end].copy_(numbers)
            buffers.cache.moe_count.fill_(count)
            restore_count = end
        # History slots survive across layers. Each layer's metadata kernel
        # consumes its own bucket entry, so seed the selected restore metadata
        # in every layer, including layers after the originating MoE. Payload
        # caches (hidden/routes) remain local to their restore layer.
        if restore_count:
            self.stage_restore_metadata(restore_count)
        # A local no-cut threshold prevents local deletions even when peers
        # communicate. Restoration order is host-known, so FIA lengths before
        # every layer can be planned with one input-length readback.
        lengths = self.input_attention_lengths
        if not communicate or not allow_cut:
            if lengths is None:
                self.copy_readbacks([(self.uniform_lengths_cpu, self.lengths)])
                lengths = self.uniform_lengths_cpu[: len(self.fresh_request_ids)].tolist()
            lengths = [max(length, 1) for length in lengths]
            if not restore_count:
                # Also proves identity for the finish fast path. Restore-only
                # rounds still need ownership/cache validation after replay.
                self.uniform_attention_lengths = lengths + [1] * (self.capacity - len(lengths))
            else:
                for layer in sorted(self.layers.keys() | self.attention_tasks.keys()):
                    self.known_attention_lengths[layer] = lengths + [1] * (self.capacity - len(lengths))
                    lengths.extend(
                        max(self.state._resume_checkpoints[rid].seq_len_cpu, 1) for rid in self.selected.get(layer, ())
                    )
                    if len(lengths) > self.capacity:
                        raise RuntimeError("planned graph restores exceed live capacity")
        elif lengths is not None and self.layers:
            # Attention through the first MoE still reads the entry rows.
            # Later layers need freshly compacted lengths from rebatch.
            entry_lengths = [max(length, 1) for length in lengths] + [1] * (self.capacity - len(lengths))
            first_moe = min(self.layers)
            self.known_attention_lengths = {
                layer: entry_lengths for layer in self.attention_tasks if layer <= first_moe
            }

    @staticmethod
    def stage_restore_rows(source, target, indices):
        if indices is None:
            target.copy_(source[: target.shape[0]])
        else:
            torch.index_select(source, 0, indices, out=target)

    def _active_layer_slice(self):
        if not self.layers:
            return slice(None)
        return slice(min(self.layers), max(self.layers) + 1)

    def stage_restore_metadata(self, count):
        """Broadcast selected metadata into independent native layer buckets."""
        layer_slice = self._active_layer_slice()
        for name, value in self.restore_metadata.items():
            self.layer_metadata_banks[name][layer_slice, :count].copy_(value[:count].unsqueeze(0))
        self.layer_control_banks["attn_ids"][layer_slice].copy_(self.restore_metadata_ids.unsqueeze(0))
        self.layer_control_banks["attn_count"][layer_slice].fill_(count)

    def reset_layer_controls(self, *, communicate, allow_cut=False, allow_restore, restore_count=0):
        """Reset by field; restored metadata overwrites two banks separately."""
        if self.identity_only:
            return
        layer_slice = self._active_layer_slice()
        # Device-side enable_cut mode avoids per-replay graph_task_update:
        # 0 = identity/restore-only, 1 = communicate + local cut,
        # 2 = communicate-only (peer_communication, no local deletion).
        enable_mode = 0 if not communicate else (1 if allow_cut else 2)
        for name, bank in self.layer_control_banks.items():
            if restore_count and name in ("attn_ids", "attn_count"):
                # stage_restore_metadata overwrites both complete banks before
                # replay. All other controls still need their normal reset.
                continue
            value = -1 if name in ("moe_ids", "attn_ids") else 0
            if name == "enable_cut":
                value = enable_mode
            elif name == "en_pad":
                value = int(allow_restore)
            elif name == "local_cut_count_temp":
                # Kernel computes magic = layerIdx_ + step_ + 1. Advancing
                # self.generation via this device Tensor eliminates scalar
                # layer_idx task updates before replay.
                value = self.generation if communicate else self.state.policy.local_cut_count
            bank[layer_slice].fill_(value)
        self.cache_counts[layer_slice].zero_()

    def bind_layer_storage(self, layer, buffers):
        """Bind fixed views once, before warmup/capture; never rebind on replay."""
        native_names = {
            "active_mask": "active_mask",
            "cut_idx_temp": "cutidx",
            "prefix_index_temp": "prefix_index",
            "actual_bs_temp": "actual_bs",
            "enable_cut": "enable_cut",
            "en_pad": "no_cut_rank_num",
            "local_cut_count_temp": "local_cut_count",
        }
        for name, native_name in native_names.items():
            size = buffers.controls[name].numel()
            view = self.layer_control_banks[name][layer, :size]
            buffers.controls[name] = view
            buffers.cut_arguments[native_name] = view
        buffers.rebatch_arguments.update(
            cut_idx=buffers.controls["cut_idx_temp"],
            prefix_index=buffers.controls["prefix_index_temp"],
            actual_bs=buffers.controls["actual_bs_temp"],
        )
        cache = buffers.cache
        cache.moe_ids = self.layer_control_banks["moe_ids"][layer, :REBATCH_CAPACITY]
        cache.attn_ids = self.layer_control_banks["attn_ids"][layer, :REBATCH_CAPACITY].unsqueeze(0)
        cache.attn_count = self.layer_control_banks["attn_count"][layer, :1]
        buffers.cut_arguments["discard_moe_req_id"] = cache.moe_ids
        buffers.rebatch_arguments.update(
            discard_moe_req_id_tensor=cache.moe_ids,
            discard_req_ids=cache.attn_ids,
            discard_attn_cnt=cache.attn_count,
        )
        for name, native_name in (
            ("positions", "discard_positions"),
            ("slots", "discard_slot_mapping"),
            ("seq_lens", "discard_context_lens"),
            ("block_tables", "discard_block_tables"),
        ):
            view = self.layer_metadata_banks[name][layer]
            setattr(cache.rows, name, view)
            buffers.rebatch_arguments[native_name] = view.unsqueeze(0)

    def bind_store_controls(self, layer, store):
        """Give the prewarmed durable store independent, aligned bank views."""
        bank = self.store_controls[layer]
        views = {
            "moe_ids": bank[:REBATCH_CAPACITY],
            "attn_ids": bank[REBATCH_CAPACITY : self.store_count_offset].unsqueeze(0),
            "moe_count": bank[self.store_count_offset : self.store_count_offset + 1],
            "attn_count": bank[self.store_attn_count_offset : self.store_attn_count_offset + 1],
        }
        for name, view in views.items():
            view.copy_(getattr(store, name))
            setattr(store, name, view)

    def commit_store_controls(self, dirty_layers):
        if not dirty_layers:
            return
        begin, end = min(dirty_layers), max(dirty_layers) + 1
        host = self.store_controls_array[begin:end]
        host.fill(0)
        host[:, : self.store_count_offset] = -1
        # Rebuild gaps from current Host ownership too: cancellations may have
        # changed stores outside this finish's dirty set since the last upload.
        for layer in range(begin, end):
            store = self.state._native_rebatch_stores.get(layer)
            if store is None or not store.pending:
                continue
            row = host[layer - begin]
            numbers = [store._native_ids[rid] for rid in store.pending]
            count = len(numbers)
            row[:count] = numbers
            row[REBATCH_CAPACITY : REBATCH_CAPACITY + count] = numbers
            row[self.store_count_offset] = count
            row[self.store_attn_count_offset] = count
        self.store_controls[begin:end].copy_(
            self.store_controls_cpu[begin:end], non_blocking=torch.device(self.device).type == "npu"
        )
        # This pinned source is not edited again until finish has waited for
        # the next replay; prepare/cancellation only consume or edit Device views.

    def bind_layer_outputs(self, ordinal, buffers):
        """Bind fixed, contiguous output views before capture; never rebind replay."""
        cut_names = dict(
            hidden="new_hidden", residual="new_residuals", topk_ids="new_topk", topk_weights="new_topkweight"
        )
        metadata_names = dict(
            positions="out_positions", slots="out_slots", seq_lens="out_seq_lens", block_tables="out_block_table"
        )
        # These large scratch banks are cleared on every work replay. Dense
        # layers and the suffix beyond the cut window need no native output.
        limit = self.state.config.cut_layer_limit
        bank_rows = self.cache_counts.shape[0]
        if limit is not None:
            bank_rows = min(bank_rows, limit)
        for name, value in vars(buffers.outputs).items():
            if name not in self.output_banks:
                self.output_banks[name] = torch.zeros(
                    (bank_rows, *value.shape), dtype=value.dtype, device=self.device
                )
            bank = self.output_banks[name]
            if bank.shape[1:] != value.shape or bank.dtype != value.dtype:
                raise RuntimeError("model graph layer output layout changed")
            view = bank[ordinal]
            setattr(buffers.outputs, name, view)
            if name in cut_names:
                buffers.cut_arguments[cut_names[name]] = view
            else:
                buffers.rebatch_arguments[metadata_names[name]] = view

    def dispatch(self, dispatch, *, group_ep, rank_id, rank_num, expert_num):
        """Capture the native pair only at MoEs that can create or restore a checkpoint."""
        if self.skip_native_layer:
            return None
        layer = self.current_layer
        rows = self.current_rows
        if rows is None or layer is None:
            raise RuntimeError("model graph dispatch has no layer inputs")
        if dispatch.routing.pertoken_scale is not None or dispatch.topk_weights.dtype != torch.bfloat16:
            raise RuntimeError("model graph requires BF16 routes and activations before MC2 quantization")
        context = NativeRestoreContext(
            group_ep, rank_id, rank_num, expert_num, self.state.policy.send_aiv_num, self.state.policy.recv_aiv_num
        )
        if layer not in self.layers:
            if self.capturing:
                raise RuntimeError("model graph layer was not warmed up")
            if not 0 <= layer < self.cache_counts.shape[0]:
                raise RuntimeError("model graph layer is outside the fixed cache-count table")
            example = replace(rows, topk_ids=dispatch.topk_ids, topk_weights=dispatch.topk_weights)
            self.layers[layer] = MoETokenCutGraphBuffers(
                example,
                context,
                self.state.policy,
                moe_count=self.cache_counts[layer, :1],
                shared_controls=self.shared_controls,
            )
            self.layer_ordinals[layer] = len(self.layers) - 1
            self.bind_layer_storage(layer, self.layers[layer])
            self.bind_layer_outputs(self.layer_ordinals[layer], self.layers[layer])
            # Allocate fallback stores during model warmup, not on the first
            # real cut at each layer. Graph buckets remain bound independently.
            if layer not in self.state._native_rebatch_stores:
                self.state._native_rebatch_stores[layer] = NativeRebatchStore(example, restore_context=context)
            self.bind_store_controls(layer, self.state._native_rebatch_stores[layer])
            self.layers[layer].rebatch_arguments.update(
                positions=self.original_metadata["positions"],
                slot_mapping=self.original_metadata["slots"],
                seq_lens=self.original_metadata["seq_lens"],
                block_table=self.original_metadata["block_tables"],
            )
            # Also expose the actual native metadata sources to diagnostics.
            # These are immutable for this step; do not copy/clear per layer.
            for name, value in self.original_metadata.items():
                setattr(self.layers[layer].inputs, name, value)
            self.cache_metadata_cpu[layer] = {
                "moe_ids": self.cache_readback_banks["moe_ids"][layer],
                "attn_ids": self.cache_readback_banks["attn_ids"][layer].unsqueeze(0),
                "seq_lens": self.cache_readback_banks["seq_lens"][layer],
            }

        b = self.layers[layer]
        if b.context != context:
            raise RuntimeError("model graph EP topology changed")
        c = b.controls
        # Output tails were initialized in one batch before this replay.
        # Native payload reads are bounded by running_bs (<= capacity).
        # All capacity rows are overwritten; clearing the same inputs first
        # or copying metadata already bound to original_metadata is redundant.
        if rows.hidden.data_ptr() != b.inputs.hidden.data_ptr():
            b.inputs.hidden[: self.capacity].copy_(rows.hidden)
        torch.where(
            self.current_mask[:, None], rows.residual, self.residual_zero, out=b.inputs.residual[: self.capacity]
        )
        b.inputs.topk_ids[: self.capacity].copy_(dispatch.topk_ids)
        b.inputs.topk_weights[: self.capacity].copy_(dispatch.topk_weights)
        # Generation and local cut gating flow through device control Tensors
        # (local_cut_count_temp and enable_cut mode 0/1/2), so the captured
        # moe_token_cut node keeps fixed scalar attributes and needs no
        # ExternalEvent wait or per-replay graph_task_update.
        if self.capturing:
            stream = torch.npu.current_stream()
        invoke_native_op(MOE_TOKEN_CUT_SCHEMA, self.cut_arguments(layer))
        invoke_native_op(REBATCH_AND_UPDATE_SCHEMA, b.rebatch_arguments)
        if self.capturing:
            # Wake the next FIA's updater while this layer runs dispatch/FFN/combine.
            # Only signal for a consumer of this rebatch's fixed output buffer.
            next_task = self.attention_tasks.get(layer + 1)
            if next_task is not None and next_task["device_lengths"].data_ptr() == b.outputs.seq_lens.data_ptr():
                ready = torch.npu.ExternalEvent()
                ready.record(stream)
                next_task["ready"] = ready
        # No ID compaction or count-to-mask kernels between rebatch/dispatch.
        # Each layer retains its own native mask; later layers cannot overwrite
        # an earlier mask still referenced by a captured operation.
        self.current_mask = c["active_mask"][: self.capacity]
        output = replace(
            dispatch,
            hidden_states=b.outputs.hidden[: self.capacity],
            topk_ids=b.outputs.topk_ids[: self.capacity],
            topk_weights=b.outputs.topk_weights[: self.capacity],
            routing=replace(dispatch.routing, mc2_mask=self.current_mask),
        )
        return MoETokenCutOutput(output, c["cut_idx_temp"], c["actual_bs_temp"], c["prefix_index_temp"], c["en_pad"])

    def cut_arguments(self, layer):
        # Fixed capture-time scalar attributes; runtime generation and local
        # cut suppression are delivered through device control Tensors.
        arguments = self.layers[layer].cut_arguments
        arguments["layer_idx"] = self.layer_ordinals[layer]
        arguments["cut_count_threshold"] = self.state.policy.cut_count_threshold
        return arguments

    @property
    def cut_threshold(self):
        return self.state.policy.cut_count_threshold if self.allow_cut else REBATCH_CAPACITY

    def forward(self, model, context, input_ids, positions):
        """Actual Qwen body captured as one graph. No per-layer host readback."""
        self._last_length_source = None
        c = self.shared_controls
        c["req_id_list"].fill_(-1)
        c["req_id_list"][: self.capacity].copy_(self.ids)
        c["discard_label"].zero_()
        self.current_mask = self.row_numbers < self.count
        c["discard_label"][: self.capacity].copy_(self.current_mask)
        c["running_bs"].copy_(self.count)
        c["original_bs"].copy_(self.count.clamp_min(1))
        c["history_bs"].zero_()
        hidden = model.embed_input_ids(input_ids)
        residual = None
        slots, lengths, blocks = self.slots, self.lengths, self.blocks
        original_metadata = context.attn_metadata
        moe_ordinal = 0
        limit = self.state.config.cut_layer_limit
        fuse_norm_quant, fuse_qknorm_rope = _work_graph_fusion_flags()
        norm_quant_fused_layers = 0
        qknorm_rope_fused_layers = 0
        cached_slot_mapping = None
        cached_slot_key = None
        try:
            for layer_idx, layer in enumerate(
                islice(model.layers, model.start_layer, model.end_layer), start=model.start_layer
            ):
                self.current_layer = layer_idx
                mask = self.current_mask
                meta = copy(self.metadata_templates[layer.self_attn.attn.layer_name])
                slot_key = (id(mask), id(slots))
                if cached_slot_key != slot_key:
                    cached_slot_mapping = torch.where(mask, slots, -1)
                    cached_slot_key = slot_key
                meta.slot_mapping = cached_slot_mapping
                meta.seq_lens = lengths
                meta.block_tables = blocks
                meta.moe_token_cut_model_graph = True
                context.attn_metadata = {layer.self_attn.attn.layer_name: meta}
                # Native metadata writes compact valid prefixes. Their unused
                # suffix is zero-initialized; slots retain an explicit -1 mask
                # for compatibility with kernels that clear their slots to 0.
                hidden, residual, did_nq, did_qkr = _run_work_graph_norm_and_attn(
                    layer,
                    positions,
                    hidden,
                    residual,
                    fuse_norm_quant=fuse_norm_quant,
                    fuse_qknorm_rope=fuse_qknorm_rope,
                )
                norm_quant_fused_layers += int(did_nq)
                qknorm_rope_fused_layers += int(did_qkr)
                hidden, residual = layer.post_attention_layernorm(hidden, residual)
                experts = getattr(layer.mlp, "experts", None)
                is_moe = hasattr(layer.mlp, "experts")
                self.skip_native_layer = self.identity_only or (limit is not None and moe_ordinal >= limit)
                use_native = is_moe and not self.skip_native_layer
                if is_moe:
                    moe_ordinal += 1
                buffers = self.layers.get(layer_idx)
                if buffers is not None and getattr(experts, "ascend_shared_experts", None) is None:
                    # Route from the native input prefix. The full allocation
                    # remains available for the kernel to append restored rows
                    # after routing. Shared experts may still need the input.
                    hidden = torch.where(
                        mask[:, None], hidden, self.residual_zero, out=buffers.inputs.hidden[: self.capacity]
                    )
                else:
                    hidden = torch.where(mask[:, None], hidden, 0)
                self.current_rows = None
                if use_native:
                    self.current_rows = NativeRebatchRows(
                        hidden, residual, None, None, positions, meta.slot_mapping, meta.seq_lens, blocks
                    )
                context.mc2_mask = mask
                hidden = layer.mlp(hidden)
                # Only native rebatch changes the residual and KV row order.
                # Later MoEs route their own activations with the last live-row mask.
                if use_native:
                    if layer_idx not in self.layers:
                        raise RuntimeError("model graph MoE bypassed the MC2 token-cut hook")
                    rows = self.layers[layer_idx].outputs
                    residual = rows.residual[: self.capacity]
                    positions = rows.positions[: self.capacity]
                    slots, lengths, blocks = (
                        rows.slots[: self.capacity],
                        rows.seq_lens[: self.capacity],
                        rows.block_tables[: self.capacity],
                    )
            hidden, _ = model.norm(hidden, residual)
            if self.capturing:
                print(
                    "[PD_TOKEN_CUT_WORK_GRAPH_FUSION] "
                    f"identity_only={self.identity_only} "
                    f"fuse_norm_quant={fuse_norm_quant} norm_quant_fused_layers={norm_quant_fused_layers} "
                    f"fuse_qknorm_rope={fuse_qknorm_rope} qknorm_rope_fused_layers={qknorm_rope_fused_layers}",
                    flush=True,
                )
            return torch.where(self.current_mask[:, None], hidden, 0)
        finally:
            context.attn_metadata = original_metadata

    def attention_workspace(self, arguments, max_seq_len):
        """Reuse scratch for identical FIA signatures on this graph's stream.

        Each layer still owns its Attention inputs/outputs and update handle.
        Only workspace is shared: FIA executions are ordered on the same
        stream, and the next replay waits for the preceding replay to finish.
        Different layouts retain separate allocations; capture never resizes.
        """
        signature = []
        for name, value in sorted(arguments.items()):
            if isinstance(value, torch.Tensor):
                value = (tuple(value.shape), tuple(value.stride()), value.dtype, value.device)
            elif isinstance(value, list):
                value = tuple(value)
            signature.append((name, value))
        key = (max_seq_len, tuple(signature))
        if key not in self.attention_workspaces:
            if self.capturing:
                raise RuntimeError("model graph FIA workspace signature was not warmed up")
            try:
                workspace = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                    **arguments, actual_seq_lengths_kv=[max_seq_len] * self.capacity
                )
            except torch.OutOfMemoryError as exc:
                raise torch.OutOfMemoryError(
                    f"token-cut FIA workspace allocation failed at layer={self.current_layer}, "
                    f"capacity={self.capacity}, max_seq_len={max_seq_len}, "
                    f"cached_workspace_signatures={len(self.attention_workspaces)}. "
                    "Leave more memory for graph buffers by lowering gpu_memory_utilization "
                    "(or an explicit kv_cache_memory_bytes budget). "
                    f"Original error: {exc}"
                ) from exc
            self.attention_workspaces[key] = workspace
        return self.attention_workspaces[key]

    def attention(self, impl, query, metadata, output):
        """Capture FIA with a host-refreshed length task, as in v0.13.

        FIA takes host KV lengths. A work graph signals when a new length
        buffer is available. Every FIA waits for its own parameter-update gate.
        """
        layer = self.current_layer
        blocks, block_size, _, _ = impl.key_cache.shape
        arguments = dict(
            query=query,
            key=impl.key_cache.view(blocks, block_size, -1),
            value=impl.value_cache.view(blocks, block_size, -1),
            block_table=metadata.block_tables,
            block_size=block_size,
            input_layout="TND",
            actual_seq_lengths=list(range(1, self.capacity + 1)),
            num_heads=impl.num_heads,
            num_key_value_heads=impl.num_kv_heads,
            scale=impl.scale,
            sparse_mode=0,
        )
        arguments["workspace"] = self.attention_workspace(arguments, impl.vllm_config.model_config.max_model_len)
        arguments["out"] = [output, torch.empty(1, dtype=query.dtype, device=query.device)]
        if not self.capturing:
            lengths = metadata.seq_lens.to(device="cpu").tolist()
            arguments["actual_seq_lengths_kv"] = [max(length, 1) for length in lengths]
            self.attention_tasks[layer] = dict(arguments=arguments, device_lengths=metadata.seq_lens)
            torch_npu.npu_fused_infer_attention_score.out(**arguments)
            return output
        # Dummy capture uses warmup lengths. Real replay updates after ready.
        warm_task = self.attention_tasks[layer]
        arguments["actual_seq_lengths_kv"] = warm_task["arguments"]["actual_seq_lengths_kv"]
        stream = torch.npu.current_stream()
        ready = warm_task.get("ready")
        source = self._last_length_source
        # Each rebatch writes a distinct layer-owned length buffer. Consecutive
        # FIAs using the exact same view can share its first consumer's lengths.
        if not self.identity_only and (
            ready is not None
            or source is None
            or self.attention_tasks[source]["device_lengths"] is not metadata.seq_lens
        ):
            self._last_length_source = layer
            source = None
            if ready is None:
                ready = torch.npu.ExternalEvent()
                ready.record(stream)
        gate = torch.npu.ExternalEvent()
        gate.wait(stream)
        gate.reset(stream)
        torch.npu.graph_task_group_begin(stream)
        torch_npu.npu_fused_infer_attention_score.out(**arguments)
        handle = torch.npu.graph_task_group_end(stream)
        self.attention_tasks[layer] = dict(
            arguments=arguments,
            ready=ready,
            length_source=source,
            gate=gate,
            handle=handle,
            device_lengths=metadata.seq_lens,
            host_lengths=torch.empty(self.capacity, dtype=torch.int32, device="cpu", pin_memory=True),
        )
        return output

    def read_cache_counts(self):
        """One blocking D2H copy after graph completion, no device-side pack.

        Copy the padded table intact; select scalar columns only on CPU.
        This avoids a noncontiguous device gather/contiguous allocation.
        """
        self.cache_counts_cpu.copy_(self.cache_counts, non_blocking=False)
        return self.cache_counts_cpu[:, 0].tolist()

    def copy_readbacks(self, pairs):
        """Submit pinned D2H copies together, then wait once before CPU use.

        Copies follow replay on the owning stream; their completion also
        proves that replay has completed. No separate pre-copy stream wait,
        device-side stack or gather is needed.
        """
        asynchronous = torch.device(self.device).type == "npu"
        submitted = False
        for host, device in pairs:
            host.copy_(device, non_blocking=asynchronous)
            submitted = True
        if asynchronous and submitted:
            torch.npu.current_stream().synchronize()

    def restore_output_order(self, output, output_rows, completed):
        """Borrow the graph output when no scatter or zero-padding is needed.

        As with ACLGraphWrapper outputs, this view lives until the next replay.
        Synchronous sampling consumes it before that replay can overwrite it.
        """
        if completed == self.state._request_ids and len(completed) == output_rows:
            return output[:output_rows]
        result = output.new_zeros((output_rows, output.shape[1]))
        if not completed:
            return result
        indices = torch.tensor(
            [self.state._request_ids.index(rid) for rid in completed], dtype=torch.long, device=self.device
        )
        result.index_copy_(0, indices, output[: len(completed)])
        return result

    def _restore_only_completed_numbers(self, count, numbers, labels):
        if self.communicate or self.allow_cut:
            return None
        restored = [self.request_numbers[rid] for layer in sorted(self.selected) for rid in self.selected[layer]]
        fresh = [self.request_numbers[rid] for rid in self.fresh_request_ids]
        if not restored or count != len(fresh) + len(restored):
            return None
        # Restore appends after original_bs=max(fresh, 1), in model layer order.
        # Rebatch's metadata scan stops at the last non-padding ID. A set
        # label beyond that span cannot own an output row or shift metadata.
        expected_numbers = (fresh or [-1]) + restored
        end = len(expected_numbers)
        if (
            numbers[:end] != expected_numbers
            or labels[:end] != ([1] * len(fresh) or [0]) + [1] * len(restored)
            or any(number != -1 for number in numbers[end:])
        ):
            return None
        return fresh + restored

    def finish(self, output, output_rows, *, verify=True):
        """Complete replay and read ownership before handing off to Scheduler."""
        if not verify and self.uniform_attention_lengths is not None:
            # prepare_caches established: no local cuts and no staged restore
            # on this rank. Native identity preserves the prepared
            # fresh rows; durable parked requests were not touched. Diagnostics
            # deliberately take the full readback/validation path below.
            # There is no D2H in this fast path to acknowledge completion.
            # Keep an explicit wait before retiring/reusing request state.
            if torch.device(self.device).type == "npu":
                torch.npu.current_stream().synchronize()
            return self.commit_completion(output, output_rows, self.fresh_request_ids, (), ())
        # Nonempty status copies are ordered after replay on the main stream.
        # copy_readbacks waits once for BOTH model execution and these copies.
        # A communicating local-cut round may populate any layer. Copy its
        # small metadata tables in the same snapshot as counts/ownership,
        # avoiding a second Host wait to discover then read pending layers.
        snapshot_caches = self.communicate and self.allow_cut and bool(self.layers)
        layer_slice = self._active_layer_slice()
        reads = [
            *((host, self.shared_controls[name]) for name, host in self.summary_cpu.items()),
            (self.cache_counts_cpu[layer_slice], self.cache_counts[layer_slice]),
        ]
        if snapshot_caches:
            reads.extend(
                (self.cache_readback_banks[name][layer_slice], value[layer_slice])
                for name, value in (
                    ("moe_ids", self.layer_control_banks["moe_ids"]),
                    ("attn_ids", self.layer_control_banks["attn_ids"]),
                    ("seq_lens", self.layer_metadata_banks["seq_lens"]),
                )
            )
        self.copy_readbacks(reads)
        count = int(self.summary_cpu["running_bs"])
        if not 0 <= count <= self.capacity:
            raise RuntimeError("model graph returned invalid live count")
        reverse = {number: rid for rid, number in self.request_numbers.items()}
        labels = self.summary_cpu["discard_label"].tolist()
        numbers = self.summary_cpu["req_id_list"].tolist()
        if any(label not in (0, 1) for label in labels):
            raise RuntimeError("model graph returned invalid request labels")
        completed_numbers = [number for number, label in zip(numbers, labels) if label == 1]
        if len(completed_numbers) > count:
            confirmed = self._restore_only_completed_numbers(count, numbers, labels)
            if confirmed is not None:
                completed_numbers = confirmed
        if len(completed_numbers) != count:
            active_slots = [(i, number) for i, (number, label) in enumerate(zip(numbers, labels)) if label == 1]
            selected_by_layer = {layer: len(rids) for layer, rids in sorted(self.selected.items())}
            raise RuntimeError(
                f"model graph request labels disagree with live count: "
                f"running_bs={count}, active_labels={len(completed_numbers)}, "
                f"scheduled={len(self.state._request_ids)}, fresh={len(self.fresh_request_ids)}, "
                f"restore_selected={sum(map(len, self.selected.values()))}, "
                f"selected_by_layer={selected_by_layer}, "
                f"allow_cut={self.allow_cut}, communicate={self.communicate}, generation={self.generation}, "
                f"active_slots={active_slots}"
            )
        completed = tuple(reverse[number] for number in completed_numbers)
        scheduled = set(self.state._request_ids)
        if len(set(completed)) != count or not set(completed) <= scheduled:
            raise RuntimeError("model graph returned duplicate or unscheduled rows")
        new_caches = {}
        cache_counts = self.cache_counts_cpu[:, 0].tolist()
        pending_layers = []
        for layer in self.layers:
            if not 0 <= cache_counts[layer] <= self.capacity:
                raise RuntimeError("model graph returned invalid parked count")
            if cache_counts[layer]:
                pending_layers.append(layer)
        if pending_layers and not snapshot_caches:
            # One contiguous span per field instead of three D2H operations
            # per pending layer (num_layers * 96 small metadata entries/field).
            begin, end = min(pending_layers), max(pending_layers) + 1
            self.copy_readbacks(
                (self.cache_readback_banks[name][begin:end], value[begin:end])
                for name, value in (
                    ("moe_ids", self.layer_control_banks["moe_ids"]),
                    ("attn_ids", self.layer_control_banks["attn_ids"]),
                    ("seq_lens", self.layer_metadata_banks["seq_lens"]),
                )
            )
        saved_lengths = {}
        metadata_gathers = {}
        for layer, b in self.layers.items():
            pending = cache_counts[layer]
            if pending == 0:
                # Restored rows still need retiring below, but there is no
                # new payload or metadata to read, gather, or allocate here.
                new_caches[layer] = (), None
                continue
            host = self.cache_metadata_cpu[layer]
            numbers = host["moe_ids"][:pending].tolist()
            attn_ids = host["attn_ids"][0].tolist()
            requests = tuple(reverse[number] for number in numbers)
            if len(set(requests)) != pending or not set(requests) <= scheduled:
                raise RuntimeError("model graph parked duplicate or unscheduled requests")
            metadata_positions = {number: index for index, number in enumerate(attn_ids) if number >= 0}
            metadata_indices = [metadata_positions[number] for number in numbers]
            saved_lengths[layer] = [int(host["seq_lens"][index]) for index in metadata_indices]
            # Dense metadata prefixes need no index allocation or four
            # gathers before copying into the durable cache.
            if metadata_indices != list(range(pending)):
                self.metadata_indices_array[layer, :pending] = metadata_indices
                metadata_gathers[layer] = self.metadata_indices[layer, :pending]
            saved = NativeRebatchRows(
                **{
                    # Native payloads stay in the graph bucket. Previously
                    # borrowed rows are either fully consumed or materialized
                    # before replay; metadata remains independently owned.
                    # Sparse metadata is gathered directly into owned storage
                    # after every ownership/capacity check has passed.
                    name: value[:pending]
                    for name, value in vars(b.cache.rows).items()
                }
            )
            new_caches[layer] = requests, saved
        parked = [rid for requests, _ in new_caches.values() for rid in requests]
        if len(set(parked)) != len(parked) or set(parked).intersection(completed):
            raise RuntimeError("model graph ownership is not unique across layers")
        selected = {rid for ids in self.selected.values() for rid in ids}
        expected = scheduled - (set(self.state._resume_checkpoints) - selected)
        if set(parked) | set(completed) != expected:
            raise RuntimeError("model graph lost a scheduled request")
        # Validate every layer before committing host ownership.
        for layer, (requests, _) in new_caches.items():
            store = self.state._native_rebatch_stores.get(layer)
            retained = len(store.pending) - len(self.selected.get(layer, ())) if store else 0
            if retained + len(requests) > REBATCH_CAPACITY:
                raise RuntimeError("model graph durable cache overflow")
        for rid in selected:
            self.state._resume_checkpoints.pop(rid)
        if metadata_gathers:
            begin, end = min(metadata_gathers), max(metadata_gathers) + 1
            self.metadata_indices[begin:end].copy_(
                self.metadata_indices_cpu[begin:end], non_blocking=torch.device(self.device).type == "npu"
            )
        dirty_stores = []
        for layer, (requests, rows) in new_caches.items():
            b = self.layers[layer]
            store = self.state._native_rebatch_stores.get(layer)
            selected_ids = set(self.selected.get(layer, ()))
            if not requests and not selected_ids:
                # Preserve unselected durable rows without rewriting their
                # IDs/counts. Empty prewarmed stores require no commit either.
                continue
            if store is None:
                raise RuntimeError("model graph durable cache was not warmed up")
            store.remove(selected_ids, update_controls=False)
            dirty_stores.append(layer)
            if not requests:
                # Selected rows are retired on Host; the common control-bank
                # commit below will publish retained IDs/counts on Device.
                store.restore_calls += bool(selected_ids)
                store.token_restore_calls += bool(selected_ids)
                continue
            offset = len(store.pending)
            if offset == 0:
                # Only Host ownership and compact metadata need committing.
                # The four large native payload fields already live at their
                # next restore addresses; do not copy them out and back.
                store.borrow_payload(b.cache.rows)
            else:
                store.materialize_payload()
            for name, value in vars(rows).items():
                if offset == 0 and name in store._owned_payload:
                    continue
                target = getattr(store.rows, name)[offset : offset + len(requests)]
                if layer in metadata_gathers and name not in store._owned_payload:
                    torch.index_select(getattr(b.cache.rows, name), 0, metadata_gathers[layer], out=target)
                else:
                    target.copy_(value)
            store.pending += requests
            store._native_ids = {rid: self.request_numbers[rid] for rid in store.pending}
            for rid, length in zip(requests, saved_lengths[layer]):
                self.state._resume_checkpoints[rid] = NativeResumeCheckpoint(layer, rid, store, length)
            store.save_calls += bool(requests)
            store.restore_calls += bool(self.selected.get(layer))
            store.token_restore_calls += bool(self.selected.get(layer))
        self.commit_store_controls(dirty_stores)
        return self.commit_completion(output, output_rows, completed, parked, selected)

    def commit_completion(self, output, output_rows, completed, parked, selected):
        """Common Scheduler handoff for verified or proven-identity rows."""
        result = self.restore_output_order(output, output_rows, completed)
        completed_set = set(completed)
        self.state._global_deferred_request_ids = tuple(
            rid for rid in self.state._request_ids if rid not in completed_set
        )
        self.state._global_deferred_mask = None
        self.state._current_request_ids = completed
        self.last_cuts = tuple(parked)
        self.last_restored = tuple(sorted(selected))
        self.state.native_combined_calls += len(self.layers)
        self.state.stats.moe_layers += len(self.layers)
        # Keep IDs for live caches only. IDs remain monotonic, never recycled.
        self.request_numbers = {
            rid: number for rid, number in self.request_numbers.items() if rid in self.state._resume_checkpoints
        }
        return result


class _PDReplayTiming:
    """Host elapsed times for completed replays. Emit only at Worker shutdown."""

    def __init__(self, trace_dir=None, *, window_limit=0):
        if window_limit < 0:
            raise ValueError("PD_TOKEN_CUT_TIMING_WINDOW_LIMIT must be nonnegative")
        self.groups = {}
        self.trace_dir = trace_dir
        self.window_limit = window_limit
        self.sample_limit = window_limit or 64
        self.communication_replays = 0
        self.samples = []
        self.local_windows = []

    def sampling_communication(self):
        return bool(self.trace_dir) and len(self.samples) < self.sample_limit

    def record(self, sample, frame, *, boundaries=None, anchors=()):
        if not frame.state._request_ids:
            group = "empty_rank"
        elif frame.last_cuts and frame.last_restored:
            group = "cut_and_restore"
        elif frame.last_cuts:
            group = "cut"
        elif frame.last_restored:
            group = "restore"
        elif frame.allow_cut and frame.communicate:
            group = "allow_cut_zero_rows"
        elif frame.communicate:
            group = "peer_communication"
        else:
            group = "identity"
        if boundaries is not None:
            start, prepared, before, launched, attention, finished = boundaries
            if self.trace_dir and len(self.local_windows) < self.window_limit:
                # Identity and restore-only replays retain the previous generation on the frame.
                generation = frame.generation if frame.communicate else None
                self.local_windows.append((start, finished, generation))
            sample.update({
                "prepare_ns": prepared - start,
                "before_replay_ns": before - prepared,
                "graph_submit_ns": launched - before,
                "attention_update_ns": attention - launched,
                "finish_ns": finished - attention,
                "replay_window_ns": finished - start,
            })
        if frame.communicate:
            self.communication_replays += 1
            if boundaries is not None and self.sampling_communication():
                self.samples.append({
                    "generation": frame.generation, "group": group,
                    "cut_rows": len(frame.last_cuts), "restored_rows": len(frame.last_restored),
                    "window_start_ns": start, "prepare_end_ns": prepared, "before_end_ns": before,
                    "launch_end_ns": launched, "attention_end_ns": attention, "finish_end_ns": finished,
                    "fia_updates": sample["fia_updates"], "fia_reuses": sample["fia_reuses"],
                    "length_sync_ns": sample["length_sync_ns"], "length_syncs": sample["length_syncs"],
                    "anchors": list(anchors),
                })
        total = self.groups.setdefault(group, Counter())
        total.update(sample)
        total["replays"] += 1

    def write_trace(self, dp_rank, dp_size):
        if not self.trace_dir:
            return
        directory = Path(self.trace_dir)
        directory.mkdir(parents=True, exist_ok=True)
        trace = {"dp_rank": dp_rank, "dp_size": dp_size, "communication_replays": self.communication_replays,
                 "samples": self.samples}
        if self.window_limit:
            trace.update(sample_limit=self.sample_limit, local_windows=self.local_windows,
                         total_replays=sum(group["replays"] for group in self.groups.values()))
        with (directory / f"dp-rank-{dp_rank}.json").open("x", encoding="utf-8") as out:
            json.dump(trace, out)

    def summary(self):
        result = {}
        for group, totals in self.groups.items():
            replays = totals["replays"]
            # cut_op_call is nested in cut_invoke. Subtract only disjoint
            # phases from the parent, before rounding any group means.
            other_ns = totals["before_replay_ns"] - (
                totals["cut_update_begin_ns"] + totals["cut_invoke_ns"]
                + totals["cut_update_end_ns"] + totals["cut_gate_record_ns"]
            )
            result[group] = {
                "replays": replays,
                "before_replay_other_ms": round(other_ns / replays / 1_000_000, 3),
                **{
                    key: round(totals[field] / replays / scale, 3)
                    for key, field, scale in (
                        ("cut_task_updates", "cut_task_updates", 1), ("length_syncs", "length_syncs", 1),
                        ("before_replay_ms", "before_replay_ns", 1_000_000),
                        ("prepare_ms", "prepare_ns", 1_000_000),
                        ("graph_submit_ms", "graph_submit_ns", 1_000_000),
                        ("attention_update_ms", "attention_update_ns", 1_000_000),
                        ("finish_ms", "finish_ns", 1_000_000),
                        ("fia_updates", "fia_updates", 1), ("fia_reuses", "fia_reuses", 1),
                        ("cut_update_begin_ms", "cut_update_begin_ns", 1_000_000),
                        ("cut_invoke_ms", "cut_invoke_ns", 1_000_000),
                        ("cut_op_call_ms", "cut_op_call_ns", 1_000_000),
                        ("cut_update_end_ms", "cut_update_end_ns", 1_000_000),
                        ("cut_gate_records", "cut_gate_records", 1),
                        ("cut_gate_record_ms", "cut_gate_record_ns", 1_000_000),
                        ("length_sync_ms", "length_sync_ns", 1_000_000),
                        ("replay_window_ms", "replay_window_ns", 1_000_000),
                    )
                },
            }
        return result


class MoETokenCutModelGraph:
    """Runner-owned graph lifecycle, with one EP agreement per model forward."""

    def __init__(self, state, capacity, *, pd_consumer=False):
        self.state, self.capacity = state, capacity
        self.pd_consumer = pd_consumer
        self.replay_timing = None
        if pd_consumer and os.getenv("PD_TOKEN_CUT_TIMING") == "1":
            trace_dir = os.getenv("PD_TOKEN_CUT_TIMING_DIR")
            window_limit = int(os.getenv("PD_TOKEN_CUT_TIMING_WINDOW_LIMIT", "0")) if trace_dir else 0
            self.replay_timing = _PDReplayTiming(trace_dir, window_limit=window_limit)
        self._timing_sample = None
        self._attention_anchors = None
        self.frame = None
        self._frames = {}
        self._identity_only = False
        # FIA scratch is initialized during warmup outside the graph pools.
        # The preceding replay completes before either frame can use it again.
        self._attention_workspaces = {}
        self.identity_replays = 0
        self.startup_capture = False
        self.update_stream = None
        self.failed = False
        self.captures = 0
        self.replays = 0
        self.observe_step = None
        self._updated_cut_tasks = {}
        self._replay_inflight = False
        self._need_update_stream_sync = False
        self._logged_native_identity = False
        self._logged_skip_agreement = False
        self._agreement_step = 0
        self._global_pending_cycle = False
        self._check_interval = max(1, int(os.getenv("PD_TOKEN_CUT_CHECK_INTERVAL", "8")))
        self.skipped_agreement_replays = 0
        self.pd_prompt_tail_enabled = pd_consumer and os.getenv("ASCEND_PD_REPLAY_PROMPT_TAIL") == "1"
        self._pd_trace_enabled = pd_consumer and os.getenv("ASCEND_PD_TRACE_DECODE_34") == "1"
        self._pd_trace_decode_inputs = None
        self._pd_trace_agreement = None
        self._agreement_flags = None
        self._agreement_cpu = None
        self.cut_rows = 0
        self.restored_rows = 0

    def graph_entry_key(self, batch_descriptor):
        # The two D graphs have identical public batch shapes, but different
        # tasks, input storage and graph-owned outputs.
        return (batch_descriptor, self._identity_only) if self.pd_consumer else batch_descriptor

    @property
    def replay_inflight(self):
        """The manager owns the active replay's input ordering and completion."""
        return self._replay_inflight and self.state.model_graph_frame is self.frame

    @staticmethod
    def validate_runtime():
        required = (
            "NPUGraph",
            "graph",
            "ExternalEvent",
            "graph_task_group_begin",
            "graph_task_group_end",
            "graph_task_update_begin",
            "graph_task_update_end",
        )
        missing = [name for name in required if not hasattr(torch.npu, name)]
        if not hasattr(torch_npu, "_npu_fused_infer_attention_score_get_max_workspace"):
            missing.append("_npu_fused_infer_attention_score_get_max_workspace")
        if not hasattr(getattr(torch_npu, "npu_fused_infer_attention_score", None), "out"):
            missing.append("npu_fused_infer_attention_score.out")
        if missing:
            raise RuntimeError("token-cut model graph runtime lacks: " + ", ".join(missing))

    @contextmanager
    def activate(self, context):
        previous = {
            name: getattr(context, name, None)
            for name in (
                "num_tokens",
                "padded_num_tokens",
                "mc2_mask",
                "capturing",
                "cudagraph_runtime_mode",
                "batch_descriptor",
                "moe_token_cut_graph_manager",
                "moe_layer_index",
                "skip_compiled",
            )
        }
        self.state.model_graph_frame = self.frame
        context.num_tokens = context.padded_num_tokens = self.capacity
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import BatchDescriptor

        context.capturing = False
        context.cudagraph_runtime_mode = CUDAGraphMode.FULL
        context.batch_descriptor = BatchDescriptor(self.capacity, num_reqs=self.capacity, uniform=True)
        context.moe_token_cut_graph_manager = self
        context.skip_compiled = True
        try:
            yield
        finally:
            self.state.model_graph_frame = None
            for name, value in previous.items():
                setattr(context, name, value)

    def update_graph_params(self, phase):
        """Called through the runner's update_full_graph_params entry."""
        if phase == "before_replay":
            self.update_tasks()
        elif phase == "capture":
            self.update_tasks()
            self.update_attention(capture=True)
        elif phase == "after_launch":
            self.update_attention()
        else:
            raise ValueError(f"unknown token-cut graph update phase: {phase}")

    def update_tasks(self):
        frame = self.frame
        if not frame.handles:
            return
        sample = getattr(self, "_timing_sample", None)
        generation, threshold = frame.generation, frame.cut_threshold
        if generation + len(frame.layers) >= INT32_MAX:
            raise RuntimeError("model graph communication generation exhausted")
        with torch.npu.stream(self.update_stream):
            for layer, handle in frame.handles.items():
                # Addresses and topology are fixed after capture; generation
                # and threshold are the only scalar arguments that can change.
                previous = self._updated_cut_tasks.get(layer)
                # enable_cut=0 (including refill) returns from the native
                # identity branch before either scalar is consumed. Keep the
                # actual installed attributes until a communicating replay.
                same_handle = previous is not None and previous[0] is handle
                if not same_handle or (
                    (frame.communicate or not self.pd_consumer)
                    and previous[1:] != (generation, threshold)
                ):
                    if sample is not None:
                        begin_start = perf_counter_ns()
                    torch.npu.graph_task_update_begin(self.update_stream, handle)
                    try:
                        if sample is None:
                            invoke_native_op(MOE_TOKEN_CUT_SCHEMA, frame.cut_arguments(layer))
                        else:
                            invoke_start = perf_counter_ns()
                            invoke_native_op(MOE_TOKEN_CUT_SCHEMA, frame.cut_arguments(layer), timing_sample=sample)
                    finally:
                        if sample is not None:
                            end_start = perf_counter_ns()
                        torch.npu.graph_task_update_end(self.update_stream)
                    if sample is not None:
                        end_done = perf_counter_ns()
                        sample["cut_update_begin_ns"] += invoke_start - begin_start
                        sample["cut_invoke_ns"] += end_start - invoke_start
                        sample["cut_update_end_ns"] += end_done - end_start
                        sample["cut_task_updates"] += 1
                    self._updated_cut_tasks[layer] = (handle, generation, threshold)
                # The graph consumes a gate on EVERY replay, even when native
                # task attributes are reused. Do not skip this signal.
                if sample is not None:
                    gate_start = perf_counter_ns()
                frame.events[layer].record(self.update_stream)
                if sample is not None:
                    sample["cut_gate_record_ns"] += perf_counter_ns() - gate_start
                    sample["cut_gate_records"] += 1

    def update_attention(self, *, capture=False):
        """Service graph gates in layer order; never synchronize the blocked main stream."""
        sample = getattr(self, "_timing_sample", None)
        uniform = getattr(self.frame, "uniform_attention_lengths", None)
        identity_only = getattr(self.frame, "identity_only", False)
        if identity_only and not capture and uniform is None:
            raise RuntimeError("identity graph requires prepared host KV lengths")
        planned_by_layer = getattr(self.frame, "known_attention_lengths", {})
        anchors = getattr(self, "_attention_anchors", None)
        deferred_ready_waits = []
        with torch.npu.stream(self.update_stream):
            for layer, task in self.frame.attention_tasks.items():
                trace_layer = anchors is not None and layer in anchors and not capture
                if trace_layer:
                    enter_ns = perf_counter_ns()
                if capture:
                    lengths = task["arguments"]["actual_seq_lengths_kv"]
                else:
                    planned = planned_by_layer.get(layer, uniform)
                    source = task.get("length_source")
                    if source is not None:
                        if planned is None:
                            # The source task was serviced earlier on this update
                            # stream in this replay, including on parameter reuse.
                            source_args = self.frame.attention_tasks[source]["last_update_arguments"]
                            planned = source_args["actual_seq_lengths_kv"]
                    elif not identity_only:
                        if planned is None:
                            task["ready_wait"].wait()
                        else:
                            # Lengths are already known on Host (restore,
                            # peer_communication, or pre-cut layers). Post all
                            # FIA updates/gates immediately and drain ready
                            # events afterward so main_stream never stalls.
                            deferred_ready_waits.append(task["ready_wait"])
                    if planned is None:
                        task["host_lengths"].copy_(task["device_lengths"], non_blocking=True)
                        if sample is not None:
                            wait_start = perf_counter_ns()
                        self.update_stream.synchronize()
                        if sample is not None:
                            sample["length_sync_ns"] += perf_counter_ns() - wait_start
                            sample["length_syncs"] += 1
                        lengths = [max(length, 1) for length in task["host_lengths"].tolist()]
                    else:
                        # Keep ready/gate ordering on the update stream, but
                        # no Host wait is needed to read per-layer lengths.
                        # prepare_caches creates padded lists with lengths >=1
                        # and replaces them, never mutating submitted storage.
                        lengths = planned
                if trace_layer:
                    lengths_host_ns = perf_counter_ns()
                previous = task.get("last_update_arguments")
                reuse = (
                    not capture
                    and task.get("runtime_update_count", 0) > 0
                    and task.get("updated_handle") is task["handle"]
                    and previous is not None
                    and previous["actual_seq_lengths_kv"] == lengths
                )
                if not reuse:
                    arguments = dict(task["arguments"], actual_seq_lengths_kv=lengths)
                    torch.npu.graph_task_update_begin(self.update_stream, task["handle"])
                    try:
                        torch_npu.npu_fused_infer_attention_score.out(**arguments)
                    finally:
                        torch.npu.graph_task_update_end(self.update_stream)
                    # Retain the EXACT submitted host arrays, including when
                    # later replays reuse the task. Other arguments are fixed
                    # graph buffers; only the host KV lengths vary per step.
                    task["last_update_arguments"] = arguments
                    task["updated_handle"] = task["handle"]
                    task["runtime_update_count"] = task.get("runtime_update_count", 0) + int(not capture)
                else:
                    task["runtime_reuse_count"] = task.get("runtime_reuse_count", 0) + 1
                task["last_update_was_capture"] = capture
                task["gate"].record(self.update_stream)
                if trace_layer:
                    anchors[layer] = {
                        "layer": layer, "enter_ns": enter_ns, "lengths_host_ns": lengths_host_ns,
                        "gate_submit_end_ns": perf_counter_ns(), "dynamic_lengths": planned is None,
                    }
                if sample is not None:
                    sample["fia_reuses" if reuse else "fia_updates"] += 1
            for ready_wait in deferred_ready_waits:
                ready_wait.wait()
        self._need_update_stream_sync = bool(deferred_ready_waits)

    def run(self, runner, context, model_inputs, output_rows):
        if self.failed:
            raise RuntimeError("model graph failed previously; worker restart required")
        try:
            return self._run(runner, context, model_inputs, output_rows)
        except Exception:
            self.failed = True
            raise

    def _run(self, runner, context, model_inputs, output_rows):
        from vllm_ascend.distributed.parallel_state import get_mc2_group

        # Profile/dummy warmup must not enter runtime collectives or allocate
        # graphs before KV cache initialization. Real idle DP runs do enter.
        if self._pd_trace_enabled:
            self._pd_trace_agreement = None
        if context.in_profile_run:
            return None
        state = self.state
        if self.startup_capture:
            # All ranks enter through capture_model after KV-cache creation.
            # No scheduler requests, runtime agreement or cache commit here.
            if state._request_ids or state._resume_checkpoints:
                raise RuntimeError("token-cut startup capture requires an empty request state")
            communicate = local_allow_cut = tail = False
            identity_only = False
        else:
            if self._replay_inflight:
                raise RuntimeError("cannot enter graph agreement before the previous replay completed")
            from vllm.config import CompilationMode

            use_native_compiled = (
                self.pd_consumer
                and runner.compilation_config.mode == CompilationMode.VLLM_COMPILE
            )
            step_id = self._agreement_step
            self._agreement_step += 1
            if (
                use_native_compiled
                and self._check_interval > 1
                and not self._global_pending_cycle
                and self.observe_step is None
                and (step_id % self._check_interval) != 0
            ):
                # All ranks share the exact same lockstep step_id and
                # _global_pending_cycle (updated only from all_reduce results).
                # When no rank holds parked checkpoints, skip EP all_reduce +
                # blocking D2H on non-check steps and run stock's mode=3 graph.
                state.active = False
                state.allow_cut_this_forward = False
                state.allow_restore_this_forward = False
                state.apply_compaction_this_forward = False
                if self.frame is not None:
                    self.frame.last_cuts = ()
                    self.frame.last_restored = ()
                if not self._logged_skip_agreement:
                    self._logged_skip_agreement = True
                    print(
                        f"[PD_TOKEN_CUT_SKIP_AGREEMENT] check_interval={self._check_interval} "
                        f"mode={context.cudagraph_runtime_mode} batch_descriptor={context.batch_descriptor}",
                        flush=True,
                    )
                self.replays += 1
                self.identity_replays += 1
                self.skipped_agreement_replays += 1
                return None
            group = get_mc2_group()
            comm_name = getattr(context.moe_comm_type, "name", None)
            # A verified tail supplies real rows to the decode graph. Its local
            # rows must stay intact even if another rank invokes the cut protocol.
            tail = (
                self.pd_prompt_tail_enabled and getattr(context, "pd_prompt_tail_eligible", False)
                and not state.active and not state._resume_checkpoints
            )
            local_eligible = (state.active or tail or not state._request_ids) and comm_name == "MC2"
            min_cut_ranks = getattr(state.config, "min_cut_ranks", 1)
            use_cut_votes = self.pd_consumer and min_cut_ranks > 1
            if self._agreement_flags is None:
                flags_count = 5 if self.pd_consumer else 3
                if self._pd_trace_enabled:
                    flags_count += group.world_size
                if use_cut_votes:
                    flags_count += group.world_size
                self._agreement_flags = torch.empty(flags_count, dtype=torch.int32, device=runner.device)
                self._agreement_cpu = torch.empty(
                    flags_count, dtype=torch.int32, device="cpu", pin_memory=torch.device(runner.device).type == "npu"
                )
            controls = self._agreement_cpu.numpy()
            local_allow_cut = state.allow_cut_this_forward
            if self.pd_consumer:
                local_allow_cut, controls[3] = pd_graph_cut_controls(state)
                controls[4] = int(bool(state._resume_checkpoints))
            local_allow_cut = local_allow_cut and not tail
            # Graph eligibility and the group's need for communication are
            # separate votes. A tail can join without voting for a local cut.
            controls[:3] = (not local_eligible, local_allow_cut, state.active or tail)
            rank = group.rank_in_group
            trace_base = 5
            vote_base = trace_base + (group.world_size if self._pd_trace_enabled else 0)
            if self._pd_trace_enabled:
                # All members (including idle ones) contribute one private lane
                # to the existing MAX reduction. Clear the previous all-rank result.
                from vllm_ascend.pd_decode_trace import encode_rank_vote

                controls[trace_base : trace_base + group.world_size] = 0
                controls[trace_base + rank] = encode_rank_vote(
                    state, local_eligible, comm_name, self._pd_trace_decode_inputs, MAX_MOE_TOKEN_CUT_BATCH_SIZE,
                    identity_tail=tail,
                )
            if use_cut_votes:
                # Piggyback per-rank cut votes onto the same MAX reduction so
                # a single overloaded rank does not drag idle peers into Work Graph.
                controls[vote_base : vote_base + group.world_size] = 0
                controls[vote_base + rank] = int(local_allow_cut)
            flags = self._agreement_flags
            flags.copy_(self._agreement_cpu, non_blocking=torch.device(runner.device).type == "npu")
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=group.device_group)
            self._agreement_cpu.copy_(flags, non_blocking=False)
            agreed = self._agreement_cpu.tolist()
            incompatible, communicate, any_active = agreed[:3]
            if use_cut_votes and communicate:
                cut_vote_count = sum(agreed[vote_base : vote_base + group.world_size])
                if cut_vote_count < min_cut_ranks:
                    communicate = 0
                    local_allow_cut = False
            any_pending = agreed[4] if self.pd_consumer else 0
            self._global_pending_cycle = bool(
                communicate or (agreed[3] if self.pd_consumer else 0) or any_pending
            )
            # Cut on any rank needs group participation. Restore on any rank
            # needs that rank's saved native slots, even with no cut vote.
            identity_only = self.pd_consumer and not (communicate or agreed[3])
            if self._pd_trace_enabled:
                self._pd_trace_agreement = (
                    incompatible, any_active, rank, tuple(agreed[trace_base : trace_base + group.world_size])
                )
            # Every rank enters this collective only after its preceding model
            # graph completed (the completion wait inside finish). Reading its result
            # therefore also acknowledges completion across the whole group.
            # This agreement replaces the later redundant mailbox barrier.
            if incompatible or not any_active:
                if self.pd_consumer:
                    if agreed[3]:
                        raise RuntimeError("D-side token-cut restore round did not select the MC2 decode graph")
                    state.active = False
                # Retain eager handling of pending rows, but create no new cuts in
                # this globally non-decode round. Never mix eager and graph stores.
                state.allow_cut_this_forward = False
                state.allow_restore_this_forward = False
                state.apply_compaction_this_forward = False
                return None
            if identity_only and use_native_compiled and self.observe_step is None:
                # Under mode=3 (VLLM_COMPILE), stock's compiled+fused FULL_DECODE_ONLY
                # ACLGraph serves non-cut steps with full 94-layer operator fusion.
                state.active = False
                state.allow_cut_this_forward = False
                state.allow_restore_this_forward = False
                state.apply_compaction_this_forward = False
                if self.frame is not None:
                    self.frame.last_cuts = ()
                    self.frame.last_restored = ()
                if not self._logged_native_identity:
                    self._logged_native_identity = True
                    print(
                        f"[PD_TOKEN_CUT_NATIVE_IDENTITY] mode={context.cudagraph_runtime_mode} "
                        f"batch_descriptor={context.batch_descriptor}",
                        flush=True,
                    )
                self.replays += 1
                self.identity_replays += 1
                return None
        if any(model_inputs.get(name) is not None for name in ("inputs_embeds", "intermediate_tensors")):
            raise RuntimeError("model graph requires token IDs with TP=PP=1")
        metadata = context.attn_metadata
        source = next(iter(metadata.values())) if metadata else None
        if source is not None:
            for candidate in metadata.values():
                if candidate.block_tables.data_ptr() != source.block_tables.data_ptr():
                    raise RuntimeError("model graph currently requires one shared KV block-table layout")
        if self.pd_consumer and self.startup_capture:
            from vllm.config import CompilationMode

            if runner.compilation_config.mode == CompilationMode.VLLM_COMPILE:
                # Stock mode=3 native FULL decode graph handles non-cut steps;
                # only capture the fixed-capacity Work Graph here.
                return self._run_variant(
                    runner, context, model_inputs, output_rows, source,
                    identity_only=False, communicate=False, allow_cut=False, allow_restore=False,
                )
            # Capture both bodies in the same order on every rank after KV
            # cache initialization. Runtime requests only select cached entries.
            self._run_variant(
                runner, context, model_inputs, output_rows, source,
                identity_only=False, communicate=False, allow_cut=False, allow_restore=False,
            )
            identity_only = True
        return self._run_variant(
            runner, context, model_inputs, output_rows, source,
            identity_only=identity_only, communicate=bool(communicate), allow_cut=local_allow_cut,
            allow_restore=not self.startup_capture and state.allow_restore_this_forward and not tail,
        )

    def _run_variant(
        self, runner, context, model_inputs, output_rows, source, *, identity_only, communicate, allow_cut, allow_restore
    ):
        from vllm_ascend.attention.attention_v1 import AscendAttentionState, AscendMetadata

        state = self.state
        self._identity_only = identity_only
        if self.pd_consumer:
            self.frame = self._frames.get(identity_only)
        if self.frame is None:
            if self.pd_consumer and not self.startup_capture:
                raise RuntimeError("token-cut model graph missing; capture_model must run before inference")
            block_columns = (
                runner.max_model_len + runner.cache_config.block_size - 1
            ) // runner.cache_config.block_size
            if source is not None:
                block_columns = source.block_tables.shape[1]
            self.frame = ModelGraphFrame(state, self.capacity, runner.device, block_columns, identity_only=identity_only)
            if self.pd_consumer:
                self.frame.attention_workspaces = self._attention_workspaces
                self._frames[identity_only] = self.frame
            self.update_stream = runner.update_stream
            model = runner.model.model
            for layer in islice(model.layers, model.start_layer, model.end_layer):
                impl = layer.self_attn.attn.impl
                if (
                    type(impl).__name__ != "AscendAttentionBackendImpl"
                    or impl.sliding_window is not None
                    or impl.sinks is not None
                    or impl.kv_sharing_target_layer_name is not None
                ):
                    raise RuntimeError("model graph requires standard BF16 Attention without sliding window/C8")
                self.frame.metadata_templates[layer.self_attn.attn.layer_name] = AscendMetadata(
                    attn_state=AscendAttentionState.DecodeOnly,
                    num_actual_tokens=self.capacity,
                    num_decode_tokens=self.capacity,
                    num_decodes=self.capacity,
                    max_query_len=1,
                    query_start_loc=torch.arange(self.capacity + 1, dtype=torch.int32, device=runner.device),
                    actual_seq_lengths_q=list(range(1, self.capacity + 1)),
                )
        frame = self.frame
        frame.prepare_inputs(
            model_inputs["input_ids"],
            model_inputs["positions"],
            source,
            bounded_slots=self.observe_step is None and bounded_runner_slots(runner, source, len(state._request_ids)),
            reuse_padding=self.pd_consumer and not self.startup_capture and self.observe_step is None,
        )
        from vllm.config import CUDAGraphMode

        from vllm_ascend.compilation.acl_graph import ACLGraphWrapper

        if type(runner.model) is not ACLGraphWrapper:
            raise RuntimeError("token-cut full_decode requires the standard ACLGraphWrapper")

        def run_model():
            # v0.27 resolves "from_forward_context" MoE ops with a per-forward
            # cursor. Two warmups and capture share this context, but each is
            # a complete model invocation and must start at the first MoE.
            # Reset once per invocation, never between individual MoE layers.
            context.moe_layer_index = 0
            # Positional inputs enable the wrapper's Tensor address checks.
            return runner.model(frame.input_ids, frame.positions)

        with self.activate(context):
            entry = runner.model.concrete_aclgraph_entries.get(self.graph_entry_key(context.batch_descriptor))
            captured = entry is not None and entry.aclgraph is not None
            if self.startup_capture:
                if captured:
                    raise RuntimeError("token-cut model graph was already captured")
                # Warm the actual fixed-capacity body through the wrapper's
                # NONE bypass, then let the wrapper capture its FULL entry.
                context.cudagraph_runtime_mode = CUDAGraphMode.NONE
                for _ in range(2):
                    frame.prepare_caches(communicate=False, allow_cut=False, allow_restore=False)
                    run_model()
                    torch.npu.current_stream().synchronize()
                context.cudagraph_runtime_mode = CUDAGraphMode.FULL
                frame.prepare_caches(communicate=False, allow_cut=False, allow_restore=False)
                frame.capturing = True
                try:
                    output = run_model()
                finally:
                    frame.capturing = False
                    # The standard wrapper leaves this flag set to suppress
                    # ordinary post-capture updates. This adapter must release
                    # its captured event gates before synchronizing instead.
                    context.capturing = False
                runner._update_full_graph_params_if_needed(context, self.capacity, token_cut_phase="capture")
                torch.npu.current_stream().synchronize()
                self.update_stream.synchronize()
                for task in frame.attention_tasks.values():
                    if task["ready"] is not None:
                        task["ready_wait"] = CapturedReadyWait(task["ready"], self.update_stream)
                # Both native and FIA gates received startup records. A bare
                # reset cannot drain value-events and lets the first replay
                # execute a stale task before its runtime update arrives.
                drain_startup_gates(
                    [*frame.events.values(), *(task["gate"] for task in frame.attention_tasks.values())],
                    self.update_stream,
                )
                frame.prepare_caches(communicate=False, allow_cut=False, allow_restore=False)
                self.captures += 1
                return output[:output_rows]
            if not captured:
                raise RuntimeError("token-cut model graph missing; capture_model must run before inference")
            timing = getattr(self, "replay_timing", None)
            if timing is not None:
                if communicate and timing.sampling_communication() and frame.attention_tasks:
                    layers = tuple(frame.attention_tasks)
                    self._attention_anchors = dict.fromkeys((layers[0], layers[len(layers) // 2], layers[-1]))
                window_start = perf_counter_ns()
                self._timing_sample = Counter()
            # Identity/refill-only kernels do not exchange window messages.
            # Advance generation BEFORE prepare_caches so reset_layer_controls
            # writes the new communication generation into device control Tensors.
            if communicate:
                if frame.generation + len(frame.layers) >= INT32_MAX:
                    raise RuntimeError("model graph communication generation exhausted")
                frame.generation += len(frame.layers)
            frame.prepare_caches(
                communicate=communicate, allow_cut=allow_cut, allow_restore=allow_restore,
            )
            if timing is not None:
                update_start = perf_counter_ns()
            runner._update_full_graph_params_if_needed(context, self.capacity, token_cut_phase="before_replay")
            if timing is not None:
                before_end = perf_counter_ns()
            self._replay_inflight = True
            output = run_model()  # ACLGraphWrapper selects and replays the cached entry.
            if timing is not None:
                launch_end = perf_counter_ns()
            runner._update_full_graph_params_if_needed(context, self.capacity)
            if timing is not None:
                attention_end = perf_counter_ns()
            result = frame.finish(output, output_rows, verify=self.observe_step is not None)
            if self._need_update_stream_sync:
                self._need_update_stream_sync = False
                if self.update_stream is not None and torch.device(runner.device).type == "npu":
                    self.update_stream.synchronize()
            if timing is not None:
                finish_end = perf_counter_ns()
                timing.record(
                    self._timing_sample, frame,
                    boundaries=(window_start, update_start, before_end, launch_end, attention_end, finish_end),
                    anchors=(row for row in (self._attention_anchors or {}).values() if row is not None),
                )
                self._attention_anchors = None
                self._timing_sample = None
            # finish's first readback (or identity wait) proves completion.
            # Leave inflight set on any failure: never admit another agreement
            # or reuse graph buffers after an incomplete/failed completion.
            self._replay_inflight = False
            self.replays += 1
            if self.pd_consumer:
                self.identity_replays += int(identity_only)
                self.cut_rows += len(frame.last_cuts)
                self.restored_rows += len(frame.last_restored)
            if self.observe_step is not None:
                self.observe_step(frame)
            return result