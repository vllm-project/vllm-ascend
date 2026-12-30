# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Operator-owned runtime state and coordinator for Fused Mode B GDN ReplaySSM.

Integrates ``FusedCurrentGatedDeltaRuleReplayssm`` (1 checkpoint state slot +
2-bank small delta window + fused QK L2Norm / softplus gating / beta sigmoid /
strided QKV + fused Prev-Commit & Cur-Verify) into vLLM-Ascend:
- Forward verify runs in a single Ascend C kernel launch per layer (1R + 1W),
  consuming strided Q/K/V and raw ``a, b, A_log, dt_bias`` directly.
- Post-sample commit updates only shared ``(prev_accepted, prev_bank)`` device
  metadata in O(1) across all layers.
- Compact active-slot mapping bounds 2-bank window memory to O(max_num_seqs).
"""

from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any
from weakref import finalize

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.models.qwen_gdn_recoverssm import get_gdn_fused_replayssm_options

_META_BLOCK_SIZE = 256


def _get_fused_replayssm_op():
    try:
        import vllm_ascend._C_ascend  # noqa: F401
    except Exception:
        pass
    for ns_name in ("_C_ascend", "custom"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is not None:
            op = getattr(ns, "npu_fused_current_gated_delta_rule_replayssm", None)
            if op is not None:
                return op
    try:
        import replayssm_ops  # noqa: F401
    except ImportError:
        pass
    for ns_name in ("_C_ascend", "custom"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is not None:
            op = getattr(ns, "npu_fused_current_gated_delta_rule_replayssm", None)
            if op is not None:
                return op
    raise RuntimeError(
        "Fused Mode B ReplaySSM requires torch.ops._C_ascend.npu_fused_current_gated_delta_rule_replayssm"
    )


def _as_contig_i32(t: torch.Tensor) -> torch.Tensor:
    return t if (t.dtype == torch.int32 and t.is_contiguous()) else t.to(torch.int32).contiguous()


@triton.jit
def _fused_step_meta_kernel(
    state_indices_ptr,
    query_start_loc_ptr,
    active_mask_ptr,
    slot_to_buf_ptr,
    slot_prev_acc_ptr,
    slot_prev_bank_ptr,
    ssm_idx_out_ptr,
    buf_idx_out_ptr,
    seq_len_out_ptr,
    prev_acc_out_ptr,
    prev_bank_out_ptr,
    n_seqs,
    NUM_KV_BLOCKS: tl.constexpr,
    NUM_BUF_SLOTS: tl.constexpr,
    USE_COMPACT_MAP: tl.constexpr,
    IS_FLUSH: tl.constexpr,
    HAS_ACTIVE_MASK: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Build verify-step or flush-only metadata on device (ACLGraph-safe, zero D2H)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_seqs
    s_idx = tl.load(state_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID).to(tl.int64)
    valid_state = mask & (s_idx > NULL_BLOCK_ID) & (s_idx < NUM_KV_BLOCKS)
    buf_idx = (
        tl.load(slot_to_buf_ptr + s_idx, mask=valid_state, other=NULL_BLOCK_ID).to(tl.int64)
        if USE_COMPACT_MAP
        else tl.where(valid_state, s_idx, NULL_BLOCK_ID)
    )
    valid_buf = valid_state & (buf_idx > NULL_BLOCK_ID) & (buf_idx < NUM_BUF_SLOTS)

    prev_acc = tl.load(slot_prev_acc_ptr + buf_idx, mask=valid_buf, other=0).to(tl.int32)
    prev_bank = tl.load(slot_prev_bank_ptr + buf_idx, mask=valid_buf, other=0).to(tl.int32)

    if IS_FLUSH:
        if HAS_ACTIVE_MASK:
            req_active = tl.load(active_mask_ptr + offs, mask=mask, other=0).to(tl.int32) != 0
            active = valid_buf & req_active & (prev_acc > 0)
        else:
            active = valid_buf & (prev_acc > 0)
        seq_len = tl.zeros((BLOCK,), dtype=tl.int32)
        tl.store(slot_prev_acc_ptr + buf_idx, 0, mask=active)
    else:
        active = valid_buf
        bos = tl.load(query_start_loc_ptr + offs, mask=mask, other=0).to(tl.int32)
        eos = tl.load(query_start_loc_ptr + offs + 1, mask=mask, other=0).to(tl.int32)
        seq_len = tl.maximum(eos - bos, 0)

    # Ascend C kernel uses < 0 (-1) as the invalid/padding sentinel, while vLLM uses 0.
    tl.store(ssm_idx_out_ptr + offs, tl.where(active, s_idx.to(tl.int32), -1), mask=mask)
    tl.store(buf_idx_out_ptr + offs, tl.where(active, buf_idx.to(tl.int32), -1), mask=mask)
    tl.store(seq_len_out_ptr + offs, seq_len, mask=mask)
    tl.store(prev_acc_out_ptr + offs, tl.where(active, prev_acc, 0), mask=mask)
    tl.store(prev_bank_out_ptr + offs, tl.where(active, prev_bank, 0), mask=mask)


@triton.jit
def _fused_record_commit_kernel(
    state_indices_ptr,
    commit_lens_ptr,
    slot_to_buf_ptr,
    slot_prev_acc_ptr,
    slot_prev_bank_ptr,
    n_seqs,
    NUM_KV_BLOCKS: tl.constexpr,
    NUM_BUF_SLOTS: tl.constexpr,
    MAX_WINDOW: tl.constexpr,
    USE_COMPACT_MAP: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """O(1) post-sample commit: store accepted count and flip bank for next step's fused Prev-Commit."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_seqs
    s_idx = tl.load(state_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID).to(tl.int64)
    valid_state = mask & (s_idx > NULL_BLOCK_ID) & (s_idx < NUM_KV_BLOCKS)
    buf_idx = (
        tl.load(slot_to_buf_ptr + s_idx, mask=valid_state, other=NULL_BLOCK_ID).to(tl.int64)
        if USE_COMPACT_MAP
        else tl.where(valid_state, s_idx, NULL_BLOCK_ID)
    )
    valid_buf = valid_state & (buf_idx > NULL_BLOCK_ID) & (buf_idx < NUM_BUF_SLOTS)

    acc = tl.minimum(tl.maximum(tl.load(commit_lens_ptr + offs, mask=valid_buf, other=0).to(tl.int32), 0), MAX_WINDOW)
    old_bank = tl.load(slot_prev_bank_ptr + buf_idx, mask=valid_buf, other=0).to(tl.int32)
    new_bank = tl.where(acc > 0, 1 - (old_bank & 1), old_bank & 1)
    tl.store(slot_prev_acc_ptr + buf_idx, acc, mask=valid_buf)
    tl.store(slot_prev_bank_ptr + buf_idx, new_bank, mask=valid_buf)


@triton.jit
def _fused_reset_prefill_kernel(
    buf_indices_ptr,
    slot_prev_acc_ptr,
    slot_prev_bank_ptr,
    n_seqs,
    NUM_BUF_SLOTS: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Device-only reset of pending cursors for prefilled slots (zero D2H)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_seqs
    buf_idx = tl.load(buf_indices_ptr + offs, mask=mask, other=NULL_BLOCK_ID).to(tl.int64)
    valid = mask & (buf_idx > NULL_BLOCK_ID) & (buf_idx < NUM_BUF_SLOTS)
    tl.store(slot_prev_acc_ptr + buf_idx, 0, mask=valid)
    tl.store(slot_prev_bank_ptr + buf_idx, 0, mask=valid)


@dataclass
class _FusedStepSnapshot:
    ssm_state_indices: torch.Tensor
    buf_state_indices: torch.Tensor
    actual_seq_lengths: torch.Tensor
    prev_accepted: torch.Tensor
    prev_bank: torch.Tensor


class GDNFusedReplaySSMCoordinator:
    """Cross-layer shared metadata & compact 2-bank slot coordinator for Fused Mode B."""

    def __init__(
        self,
        *,
        num_kv_blocks: int,
        window_len: int,
        max_active_slots: int,
        device: torch.device,
        null_block_id: int = 0,
    ) -> None:
        if num_kv_blocks < 1:
            raise ValueError("GDN Fused ReplaySSM requires at least the null page")
        if window_len < 1 or window_len > 32:
            raise ValueError(f"GDN Fused ReplaySSM window_len must be in [1, 32], got {window_len}")

        self.num_kv_blocks = int(num_kv_blocks)
        self.window_len = int(window_len)
        self.device = device
        self.null_block_id = int(null_block_id)

        compact_total = min(self.num_kv_blocks, max(2, int(max_active_slots) + 1))
        self.use_compact_map = compact_total < self.num_kv_blocks
        self.num_buf_slots = compact_total

        # In compact mode, unmapped slots stay at null_block_id (0) so they never
        # silently alias active requests via colliding modulo hashes.
        self.slot_to_buf = torch.zeros((self.num_kv_blocks,), dtype=torch.int32, device=device)
        if not self.use_compact_map:
            self.slot_to_buf.copy_(torch.arange(self.num_kv_blocks, dtype=torch.int32, device=device))

        self.slot_prev_acc = torch.zeros((self.num_buf_slots,), dtype=torch.int32, device=device)
        self.slot_prev_bank = torch.zeros((self.num_buf_slots,), dtype=torch.int32, device=device)

        self._state_to_buf_host: OrderedDict[int, int] = OrderedDict()
        self._free_bufs: list[int] = list(range(self.num_buf_slots - 1, 0, -1))

        # Static per-(tag, batch_size) buffers for ACLGraph pointer stability,
        # driven deterministically by the coordinator's leader layer.
        self._step_bufs: dict[int, _FusedStepSnapshot] = {}
        self._flush_bufs: dict[tuple[str, int], _FusedStepSnapshot] = {}
        self._current_verify: _FusedStepSnapshot | None = None
        self._current_flushes: dict[str, _FusedStepSnapshot] = {}
        self._leader_layer_key: str | None = None
        self._layer_states: dict[str, GDNFusedReplaySSMLayerState] = {}
        self._verify_steps = self._commit_steps = self._flush_steps = 0

    def _get_step_buffers(self, batch_size: int) -> _FusedStepSnapshot:
        snap = self._step_bufs.get(batch_size)
        if snap is None:
            snap = _FusedStepSnapshot(
                ssm_state_indices=torch.empty((batch_size,), dtype=torch.int32, device=self.device),
                buf_state_indices=torch.empty((batch_size,), dtype=torch.int32, device=self.device),
                actual_seq_lengths=torch.zeros((batch_size,), dtype=torch.int32, device=self.device),
                prev_accepted=torch.empty((batch_size,), dtype=torch.int32, device=self.device),
                prev_bank=torch.empty((batch_size,), dtype=torch.int32, device=self.device),
            )
            self._step_bufs[batch_size] = snap
        return snap

    def _get_flush_buffers(self, tag: str, batch_size: int) -> _FusedStepSnapshot:
        key = (tag, batch_size)
        snap = self._flush_bufs.get(key)
        if snap is None:
            snap = _FusedStepSnapshot(
                ssm_state_indices=torch.empty((batch_size,), dtype=torch.int32, device=self.device),
                buf_state_indices=torch.empty((batch_size,), dtype=torch.int32, device=self.device),
                actual_seq_lengths=torch.zeros((batch_size,), dtype=torch.int32, device=self.device),
                prev_accepted=torch.empty((batch_size,), dtype=torch.int32, device=self.device),
                prev_bank=torch.empty((batch_size,), dtype=torch.int32, device=self.device),
            )
            self._flush_bufs[key] = snap
        return snap

    def register_layer(self, layer_key: str, layer_state: GDNFusedReplaySSMLayerState | None = None) -> None:
        if self._leader_layer_key is None:
            self._leader_layer_key = layer_key
        if layer_state is not None:
            self._layer_states[layer_key] = layer_state

    def unregister_layer(self, layer_key: str) -> bool:
        self._layer_states.pop(layer_key, None)
        if self._leader_layer_key == layer_key:
            self._leader_layer_key = next(iter(self._layer_states), None)
        return len(self._layer_states) == 0

    def _flush_evicted_states(self, evicted_states: list[int]) -> None:
        """Materialize pending deltas of evicted compact slots across all layers before reuse."""
        if not evicted_states or not self._layer_states:
            return
        evict_t = torch.tensor(evicted_states, dtype=torch.int32, device=self.device)
        ordered_layers = list(self._layer_states.values())
        if self._leader_layer_key in self._layer_states:
            leader = self._layer_states[self._leader_layer_key]
            ordered_layers = [leader] + [ls for ls in ordered_layers if ls is not leader]
        for ls in ordered_layers:
            if ls._bound_ssm_state is not None:
                ls.flush_slots(ls._bound_ssm_state, evict_t, tag="__evict__")

    def map_and_reset_prefill(self, state_indices: torch.Tensor) -> None:
        """Assign compact slots for prefilled state indices and reset pending cursors."""
        batch_size = int(state_indices.numel())
        if batch_size == 0:
            return
        if not self.use_compact_map:
            buf_i32 = _as_contig_i32(state_indices)
            _fused_reset_prefill_kernel[(triton.cdiv(batch_size, _META_BLOCK_SIZE),)](
                buf_i32,
                self.slot_prev_acc,
                self.slot_prev_bank,
                batch_size,
                NUM_BUF_SLOTS=self.num_buf_slots,
                NULL_BLOCK_ID=self.null_block_id,
                BLOCK=_META_BLOCK_SIZE,
            )
            return

        # Compact mode (eager prefill only): allocate/reuse compact buffer IDs.
        # Flush any evicted slots across all layers BEFORE overwriting slot_to_buf
        # so pending accepted deltas are never dropped, and deduplicate index_copy_ keys.
        req_states = [int(x) for x in state_indices.detach().to("cpu", non_blocking=False).tolist()]
        valid_unique: list[int] = []
        seen_req: set[int] = set()
        for s_int in req_states:
            if self.null_block_id < s_int < self.num_kv_blocks and s_int not in seen_req:
                seen_req.add(s_int)
                valid_unique.append(s_int)
        if not valid_unique:
            return

        # First determine which existing entries must be evicted (excluding slots in this batch).
        need_new = [s for s in valid_unique if s not in self._state_to_buf_host]
        num_evict = max(0, len(need_new) - len(self._free_bufs))
        evicted_pairs: list[tuple[int, int]] = []
        if num_evict > 0:
            for s_cand, b_cand in list(self._state_to_buf_host.items()):
                if s_cand in seen_req:
                    continue
                evicted_pairs.append((s_cand, b_cand))
                if len(evicted_pairs) >= num_evict:
                    break
            if evicted_pairs:
                self._flush_evicted_states([s for s, _ in evicted_pairs])
                for s_ev, b_ev in evicted_pairs:
                    self._state_to_buf_host.pop(s_ev, None)
                    self._free_bufs.append(b_ev)

        updates_map: dict[int, int] = {s_ev: self.null_block_id for s_ev, _ in evicted_pairs}
        assigned_bufs: list[int] = []
        for s_int in valid_unique:
            existing = self._state_to_buf_host.get(s_int)
            if existing is not None:
                self._state_to_buf_host.move_to_end(s_int)
                assigned_bufs.append(existing)
                continue
            if not self._free_bufs:
                raise RuntimeError(
                    f"GDN Fused ReplaySSM compact buffer exhausted: batch requires {len(valid_unique)} "
                    f"unique slots but only {self.num_buf_slots - 1} compact slots are configured. "
                    "Increase additional_config.replayssm_config.max_compact_slots."
                )
            buf_id = self._free_bufs.pop()
            self._state_to_buf_host[s_int] = buf_id
            updates_map[s_int] = buf_id
            assigned_bufs.append(buf_id)

        if updates_map:
            self.slot_to_buf.index_copy_(
                0,
                torch.tensor(list(updates_map.keys()), dtype=torch.int64, device=self.device),
                torch.tensor(list(updates_map.values()), dtype=torch.int32, device=self.device),
            )

        if assigned_bufs:
            buf_i32 = torch.tensor(assigned_bufs, dtype=torch.int32, device=self.device)
            n_buf = len(assigned_bufs)
            _fused_reset_prefill_kernel[(triton.cdiv(n_buf, _META_BLOCK_SIZE),)](
                buf_i32,
                self.slot_prev_acc,
                self.slot_prev_bank,
                n_buf,
                NUM_BUF_SLOTS=self.num_buf_slots,
                NULL_BLOCK_ID=self.null_block_id,
                BLOCK=_META_BLOCK_SIZE,
            )

    def prepare_verify_step(
        self, layer_key: str, state_indices: torch.Tensor, query_start_loc: torch.Tensor
    ) -> _FusedStepSnapshot:
        self.register_layer(layer_key)
        batch_size = int(state_indices.numel())
        is_leader = layer_key == self._leader_layer_key
        if not is_leader and self._current_verify is not None and self._current_verify.ssm_state_indices.shape[0] == batch_size:
            return self._current_verify

        if is_leader:
            self._verify_steps += 1
        snap = self._get_step_buffers(batch_size)
        if batch_size > 0:
            s_i32 = _as_contig_i32(state_indices)
            qsl_i32 = _as_contig_i32(query_start_loc[: batch_size + 1])
            _fused_step_meta_kernel[(triton.cdiv(batch_size, _META_BLOCK_SIZE),)](
                s_i32,
                qsl_i32,
                s_i32,
                self.slot_to_buf,
                self.slot_prev_acc,
                self.slot_prev_bank,
                snap.ssm_state_indices,
                snap.buf_state_indices,
                snap.actual_seq_lengths,
                snap.prev_accepted,
                snap.prev_bank,
                batch_size,
                NUM_KV_BLOCKS=self.num_kv_blocks,
                NUM_BUF_SLOTS=self.num_buf_slots,
                USE_COMPACT_MAP=self.use_compact_map,
                IS_FLUSH=False,
                HAS_ACTIVE_MASK=False,
                NULL_BLOCK_ID=self.null_block_id,
                BLOCK=_META_BLOCK_SIZE,
            )
        self._current_verify = snap
        return snap

    def prepare_flush_step(
        self,
        layer_key: str,
        state_indices: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        tag: str = "default",
    ) -> _FusedStepSnapshot:
        self.register_layer(layer_key)
        batch_size = int(state_indices.numel())
        is_leader = layer_key == self._leader_layer_key
        cached = self._current_flushes.get(tag)
        if not is_leader and cached is not None and cached.ssm_state_indices.shape[0] == batch_size:
            return cached

        if is_leader:
            self._flush_steps += 1
        snap = self._get_flush_buffers(tag, batch_size)
        if batch_size > 0:
            s_i32 = _as_contig_i32(state_indices)
            has_mask = active_mask is not None
            mask_i32 = _as_contig_i32(active_mask[:batch_size]) if has_mask else s_i32
            _fused_step_meta_kernel[(triton.cdiv(batch_size, _META_BLOCK_SIZE),)](
                s_i32,
                s_i32,
                mask_i32,
                self.slot_to_buf,
                self.slot_prev_acc,
                self.slot_prev_bank,
                snap.ssm_state_indices,
                snap.buf_state_indices,
                snap.actual_seq_lengths,
                snap.prev_accepted,
                snap.prev_bank,
                batch_size,
                NUM_KV_BLOCKS=self.num_kv_blocks,
                NUM_BUF_SLOTS=self.num_buf_slots,
                USE_COMPACT_MAP=self.use_compact_map,
                IS_FLUSH=True,
                HAS_ACTIVE_MASK=has_mask,
                NULL_BLOCK_ID=self.null_block_id,
                BLOCK=_META_BLOCK_SIZE,
            )
        self._current_flushes[tag] = snap
        return snap

    def record_commit(self, state_indices: torch.Tensor, commit_lens: torch.Tensor) -> None:
        batch_size = int(state_indices.numel())
        if batch_size == 0:
            return
        self._commit_steps += 1
        _fused_record_commit_kernel[(triton.cdiv(batch_size, _META_BLOCK_SIZE),)](
            _as_contig_i32(state_indices),
            _as_contig_i32(commit_lens[:batch_size]),
            self.slot_to_buf,
            self.slot_prev_acc,
            self.slot_prev_bank,
            batch_size,
            NUM_KV_BLOCKS=self.num_kv_blocks,
            NUM_BUF_SLOTS=self.num_buf_slots,
            MAX_WINDOW=self.window_len,
            USE_COMPACT_MAP=self.use_compact_map,
            NULL_BLOCK_ID=self.null_block_id,
            BLOCK=_META_BLOCK_SIZE,
        )


class GDNFusedReplaySSMLayerState:
    """Per-layer 2-bank small delta window state for Fused Mode B ReplaySSM."""

    def __init__(
        self,
        *,
        layer_key: str,
        coordinator: GDNFusedReplaySSMCoordinator,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        device: torch.device,
        bound_ssm_state: torch.Tensor | None = None,
    ) -> None:
        self.layer_key = layer_key
        self.coordinator = coordinator
        self.num_k_heads, self.num_v_heads = int(num_k_heads), int(num_v_heads)
        self.head_k_dim, self.head_v_dim = int(head_k_dim), int(head_v_dim)
        self.device = device
        self._bound_ssm_state = bound_ssm_state

        slots, w = coordinator.num_buf_slots, coordinator.window_len
        self.d_window = torch.zeros((slots, 2, self.num_v_heads, w, self.head_v_dim), dtype=torch.float16, device=device)
        self.k_window = torch.zeros((slots, 2, self.num_k_heads, w, self.head_k_dim), dtype=torch.float16, device=device)
        self.decay_window = torch.ones((slots, 2, self.num_v_heads, w), dtype=torch.float32, device=device)
        # Reusable 1-token dummy inputs for cur_seq=0 flush-only kernel calls.
        self._flush_q = torch.zeros((1, self.num_k_heads, self.head_k_dim), dtype=torch.bfloat16, device=device)
        self._flush_k = torch.zeros((1, self.num_k_heads, self.head_k_dim), dtype=torch.bfloat16, device=device)
        self._flush_v = torch.zeros((1, self.num_v_heads, self.head_v_dim), dtype=torch.bfloat16, device=device)
        self._flush_beta = torch.zeros((1, self.num_v_heads), dtype=torch.bfloat16, device=device)
        self._flush_g = torch.zeros((1, self.num_v_heads), dtype=torch.float32, device=device)
        coordinator.register_layer(layer_key, self)

    def on_prefill(self, prefill_state_indices: torch.Tensor, ssm_state: torch.Tensor | None = None) -> None:
        if ssm_state is not None:
            self._bound_ssm_state = ssm_state
        if prefill_state_indices.numel() == 0:
            return
        if self.layer_key == self.coordinator._leader_layer_key:
            self.coordinator.map_and_reset_prefill(prefill_state_indices)

    def flush_slots(
        self,
        ssm_state: torch.Tensor,
        state_indices: torch.Tensor,
        *,
        active_mask: torch.Tensor | None = None,
        tag: str = "default",
    ) -> None:
        self._bound_ssm_state = ssm_state
        if state_indices.numel() == 0:
            return
        snap = self.coordinator.prepare_flush_step(
            self.layer_key, state_indices, active_mask=active_mask, tag=tag
        )
        _get_fused_replayssm_op()(
            self._flush_q,
            self._flush_k,
            self._flush_v,
            self._flush_beta,
            ssm_state,
            self.d_window,
            self.k_window,
            self.decay_window,
            snap.actual_seq_lengths,
            snap.ssm_state_indices,
            snap.buf_state_indices,
            snap.prev_accepted,
            snap.prev_bank,
            g=self._flush_g,
            scale_value=float(self.head_k_dim) ** -0.5,
        )

    def run_fused_verify(
        self,
        *,
        A_log: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ssm_state: torch.Tensor,
        query_start_loc: torch.Tensor,
        state_indices: torch.Tensor,
        scale: float | None = None,
        use_qk_l2norm_in_kernel: bool = True,
    ) -> torch.Tensor:
        self._bound_ssm_state = ssm_state
        num_tokens = int(v.shape[1])
        if num_tokens == 0 or state_indices.numel() == 0:
            return torch.empty_like(v)
        snap = self.coordinator.prepare_verify_step(self.layer_key, state_indices, query_start_loc)
        a_log_fp32 = A_log if A_log.dtype == torch.float32 else A_log.float()
        out = _get_fused_replayssm_op()(
            q.squeeze(0),
            k.squeeze(0),
            v.squeeze(0),
            b.reshape(num_tokens, self.num_v_heads),
            ssm_state,
            self.d_window,
            self.k_window,
            self.decay_window,
            snap.actual_seq_lengths,
            snap.ssm_state_indices,
            snap.buf_state_indices,
            snap.prev_accepted,
            snap.prev_bank,
            a=a.reshape(num_tokens, self.num_v_heads),
            A_log=a_log_fp32,
            dt_bias=dt_bias,
            scale_value=float(self.head_k_dim**-0.5 if scale is None else scale),
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
        return out.unsqueeze(0)


_FUSED_COORDINATORS: dict[tuple[int, str, int, int], GDNFusedReplaySSMCoordinator] = {}
_FUSED_LAYER_STATES: dict[int, GDNFusedReplaySSMLayerState] = {}


def _resolve_fused_max_active_slots(vllm_config: Any, num_kv_blocks: int) -> int:
    override = get_gdn_fused_replayssm_options(vllm_config).get("max_compact_slots")
    if override is not None:
        return int(override)
    env_override = os.environ.get("VLLM_ASCEND_GDN_FUSED_MAX_COMPACT_SLOTS")
    if env_override:
        return int(env_override)
    max_num_seqs = int(getattr(getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 256) or 256)
    return min(num_kv_blocks - 1, max(max_num_seqs * 4 + 32, 256))


def _cleanup_layer_state(
    layer_id: int,
    layer_key: str,
    coord_key: tuple[int, str, int, int],
    coordinator: GDNFusedReplaySSMCoordinator,
) -> None:
    _FUSED_LAYER_STATES.pop(layer_id, None)
    if coordinator.unregister_layer(layer_key) and _FUSED_COORDINATORS.get(coord_key) is coordinator:
        _FUSED_COORDINATORS.pop(coord_key, None)


def get_or_create_gdn_fused_replayssm_state(
    layer: Any, ssm_state: torch.Tensor, *, spec_query_len: int | None = None
) -> GDNFusedReplaySSMLayerState:
    layer_id = id(layer)
    num_kv_blocks = int(ssm_state.shape[0])
    state = _FUSED_LAYER_STATES.get(layer_id)
    if state is not None and state.device == ssm_state.device and state.coordinator.num_kv_blocks == num_kv_blocks:
        state._bound_ssm_state = ssm_state
        return state

    vllm_config = getattr(layer, "vllm_config", None)
    if spec_query_len is None:
        spec_query_len = max(1, int(getattr(layer, "num_spec", 0) or 0) + 1)
    window_len = max(int(spec_query_len), 4)
    # Key by (vllm_config, device, num_kv_blocks, window_len) — NOT per-layer storage data_ptr() —
    # so all GDN layers sharing the same KV cache geometry share one O(1) coordinator.
    coord_key = (id(vllm_config), str(ssm_state.device), num_kv_blocks, window_len)
    coordinator = _FUSED_COORDINATORS.get(coord_key)
    if coordinator is None:
        coordinator = GDNFusedReplaySSMCoordinator(
            num_kv_blocks=num_kv_blocks,
            window_len=window_len,
            max_active_slots=_resolve_fused_max_active_slots(vllm_config, num_kv_blocks),
            device=ssm_state.device,
        )
        _FUSED_COORDINATORS[coord_key] = coordinator

    tp_size = max(1, int(getattr(layer, "tp_size", 1)))
    layer_key = str(getattr(layer, "prefix", f"layer_{layer_id}"))
    state = GDNFusedReplaySSMLayerState(
        layer_key=layer_key,
        coordinator=coordinator,
        num_k_heads=int(layer.num_k_heads) // tp_size,
        num_v_heads=int(layer.num_v_heads) // tp_size,
        head_k_dim=int(layer.head_k_dim),
        head_v_dim=int(layer.head_v_dim),
        device=ssm_state.device,
        bound_ssm_state=ssm_state,
    )
    _FUSED_LAYER_STATES[layer_id] = state
    try:
        finalize(layer, _cleanup_layer_state, layer_id, layer_key, coord_key, coordinator)
    except TypeError:
        pass
    return state


def clear_gdn_fused_replayssm_registry() -> None:
    _FUSED_COORDINATORS.clear()
    _FUSED_LAYER_STATES.clear()


def gdn_fused_replayssm_on_prefill(layer: Any, ssm_state: torch.Tensor, prefill_state_indices: torch.Tensor) -> None:
    get_or_create_gdn_fused_replayssm_state(layer, ssm_state).on_prefill(prefill_state_indices, ssm_state)


def gdn_fused_replayssm_flush_slots(
    layer: Any,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    tag: str = "default",
) -> None:
    get_or_create_gdn_fused_replayssm_state(layer, ssm_state).flush_slots(
        ssm_state, state_indices, active_mask=active_mask, tag=tag
    )


def gdn_fused_replayssm_run_verify(
    layer: Any,
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    use_qk_l2norm_in_kernel: bool = True,
) -> torch.Tensor:
    return get_or_create_gdn_fused_replayssm_state(
        layer, checkpoint_state, spec_query_len=spec_query_len
    ).run_fused_verify(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        ssm_state=checkpoint_state,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        scale=scale,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def gdn_fused_replayssm_record_commit(
    layers: Any,
    ssm_states: Any,
    state_indices: torch.Tensor,
    commit_lens: torch.Tensor,
    *,
    spec_query_len: int,
) -> None:
    if not isinstance(layers, (list, tuple)):
        layers, ssm_states = (layers,), (ssm_states,)
    seen_coords: set[int] = set()
    for layer, ssm_state in zip(layers, ssm_states):
        coord = get_or_create_gdn_fused_replayssm_state(layer, ssm_state, spec_query_len=spec_query_len).coordinator
        if id(coord) not in seen_coords:
            seen_coords.add(id(coord))
            coord.record_commit(state_indices, commit_lens)


__all__ = [
    "GDNFusedReplaySSMCoordinator",
    "GDNFusedReplaySSMLayerState",
    "get_or_create_gdn_fused_replayssm_state",
    "clear_gdn_fused_replayssm_registry",
    "gdn_fused_replayssm_on_prefill",
    "gdn_fused_replayssm_flush_slots",
    "gdn_fused_replayssm_run_verify",
    "gdn_fused_replayssm_record_commit",
]
