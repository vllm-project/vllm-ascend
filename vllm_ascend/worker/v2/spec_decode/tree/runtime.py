# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
"""Runtime coordinator for draft-tree verification on Ascend NPUs.

Holds static ACL-graph-safe device buffers and per-layer cache address tables:
  - GDN layers: compact batch-indexed replay buffers
    (``[max_reqs + 1, HV, T_MAX, V + K + 1]`` FP32) plus per-KV-group conv/SSM
    address tables and mixed-step ``conv_compacted`` state tracking.
  - Full-Attention layers: per-layer K/V scratch buffers
    (``[max_tokens, HKV, D]``), paged KV cache address tables, and static
    Split-KV graph capture scratch buffers.
  - MTP Draft Attention layer: lightweight ``DraftSplitKVState`` scratch
    supporting zero-rewind multi-pass Comb-Tree drafting (PR 5/5).

Instances are owned by ``NPUModelRunner`` and registered via
``set_active_tree_runtime`` so multi-engine test runs never leak stale state.
When ``TreeSpecDecodeConfig.mode == "off"`` (the default), no runtime is
created and ``get_active_tree_runtime()`` returns ``None`` in O(1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.logger import logger

from vllm_ascend.worker.v2.spec_decode.tree.accept import greedy_accept_tree_device
from vllm_ascend.worker.v2.spec_decode.tree.planner import BatchTreePlan
from vllm_ascend.worker.v2.spec_decode.tree.shapes import (
    D_MAX,
    T_MAX,
    ancestor_table,
    chain,
    validate_tree,
)

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import TreeSpecDecodeConfig


@dataclass
class ReqTreePlan:
    """Single-request DFS tree plan handed off from propose() to the next verify step."""

    draft_token_ids: list[int]  # length = q_len - 1 (excludes root)
    parent: list[int]  # length = q_len (parent[0] = -1, 0 <= parent[i] < i)
    is_branched: bool  # False iff plain chain


@dataclass
class DraftSplitKVState:
    """Scratch state for MTP's attention layer during multi-pass Comb-Tree drafting."""

    active: bool = False
    pass_idx: int = 0
    prefix_lens_list: list[int] | None = None
    actual_seq_q: list[int] | None = None
    block_table: torch.Tensor | None = None
    anc_node_ids: torch.Tensor | None = None
    cur_node_ids: torch.Tensor | None = None
    k_hist: torch.Tensor | None = None  # [max_nodes, HKV, D]
    v_hist: torch.Tensor | None = None  # [max_nodes, HKV, D]


def draft_split_kv_local_merge(
    q: torch.Tensor,
    k_anc: torch.Tensor,
    v_anc: torch.Tensor,
    out_pref: torch.Tensor,
    lse_pref: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Exact online-softmax merge of prefix FIA output with local ancestor K/V vectors."""
    n_cur, num_heads, head_dim = q.shape
    _, _, num_kv_heads, _ = k_anc.shape
    gqa_group = num_heads // num_kv_heads
    qf = q.reshape(n_cur, num_kv_heads, gqa_group, head_dim).float()
    kf = k_anc.float()
    vf = v_anc.float()

    scores = torch.einsum("nhgd,nkhd->nhgk", qf, kf) * scale
    row_max = scores.max(dim=-1, keepdim=True).values
    exp_s = torch.exp(scores - row_max)
    sum_exp = exp_s.sum(dim=-1, keepdim=True)
    lse_loc = (row_max + torch.log(sum_exp)).squeeze(-1).reshape(n_cur, num_heads)
    probs = exp_s / sum_exp
    out_loc = torch.einsum("nhgk,nkhd->nhgd", probs, vf).reshape(n_cur, num_heads, head_dim)

    lse_p = lse_pref.reshape(n_cur, num_heads).float()
    m = torch.maximum(lse_p, lse_loc)
    w_p = torch.exp(lse_p - m)
    w_l = torch.exp(lse_loc - m)
    inv_denom = 1.0 / (w_p + w_l)
    merged = out_pref.float() * (w_p * inv_denom).unsqueeze(-1) + out_loc * (w_l * inv_denom).unsqueeze(-1)
    return merged.to(q.dtype)


class TreeVerifyRuntime:
    """Per-runner state holding static tree buffers and multi-layer commit tables."""

    def __init__(
        self,
        device: torch.device,
        config: TreeSpecDecodeConfig | None = None,
        *,
        max_reqs: int = 64,
        max_tokens: int = 1024,
    ):
        self.mode: str = config.mode if config is not None else "off"
        self.hybrid_attn: bool = config.effective_hybrid_attn if config is not None else False
        self.graph_capture_enabled: bool = config.graph_capture if config is not None else True
        self.use_gdn: bool = config.use_gdn if config is not None else True
        self.use_attn: bool = config.use_attn if config is not None else True
        self.tile_budget_override: int | None = config.tile_budget_override if config is not None else None
        self.static_comb_c1: bool = config.static_comb_c1 if config is not None else True
        self.device = device
        self.max_reqs = max_reqs
        self.max_tokens = max_tokens

        # Active step metadata
        self.active = False
        self.num_spec_reqs = 0
        self.num_spec_tokens = 0
        self.spec_query_len = T_MAX
        self.any_branched = False
        self.is_branched_cpu: list[bool] = []
        self.req_ids_step: list[str] = []

        # Static graph-safe device buffers
        self.parent = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.anc = torch.full((max_tokens, D_MAX), -1, dtype=torch.int32, device=device)
        self.depth = torch.zeros(max_tokens, dtype=torch.int32, device=device)
        self.tree_mask_i8 = torch.zeros((max_tokens, T_MAX), dtype=torch.int8, device=device)
        self.qsl = torch.zeros(max_reqs + 1, dtype=torch.int32, device=device)
        self.qsl_cpu = torch.zeros(max_reqs + 1, dtype=torch.int32)
        self.token_req_idx = torch.zeros(max_tokens, dtype=torch.long, device=device)
        self.token_bos_idx = torch.zeros(max_tokens, dtype=torch.long, device=device)
        self.replay_indices = torch.arange(1, max_reqs + 1, dtype=torch.int32, device=device)

        # Commit metadata
        self.prefix_lens = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self.prefix_lens_list: list[int] = []
        self.attn_block_table: torch.Tensor | None = None
        self.attn_actual_seq_q: list[int] = []
        self._attn_committed_by_stock_fia: bool = False
        self._hybrid_commit_mask: torch.Tensor | None = None

        # Snapshot of last tree verify step for post-accept commit and draft compaction
        self.last_step_was_tree = False
        self.last_accepted_pos: torch.Tensor | None = None
        self.last_num_accepted: torch.Tensor | None = None
        self.last_sampled_tokens: torch.Tensor | None = None
        self.last_qsl: torch.Tensor | None = None
        self.last_prefix_lens: torch.Tensor | None = None
        self.last_prefix_lens_list: list[int] = []

        # Per-req_id pending Comb-Tree plans from previous propose() step
        self._pending_req_plans: dict[str, ReqTreePlan] = {}

        # Registered GDN layers (grouped by KV-cache group)
        self._gdn_layers: dict[str, int] = {}
        self._gdn_conv_caches: list[torch.Tensor] = []
        self._gdn_ssm_caches: list[torch.Tensor] = []
        self._gdn_replay_caches: list[torch.Tensor] = []
        self._gdn_layer_conv_idx: list[torch.Tensor | None] = []
        self._gdn_layer_src_idx: list[torch.Tensor | None] = []
        self._gdn_layer_spec_2d: list[torch.Tensor | None] = []
        self._gdn_layer_prev_nacc: list[torch.Tensor | None] = []
        self._gdn_group_tables_cache: dict[
            tuple[int, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._step_hist_off_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        self._step_src_idx_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        self._zeros_buf = torch.zeros(max_reqs, dtype=torch.int32, device=device)
        self._conv_compacted: torch.Tensor | None = None
        self._stock_conv_slots_this_step: torch.Tensor | None = None

        # Registered Full-Attention layers
        self._attn_layers: dict[str, int] = {}
        self._attn_k_caches: list[torch.Tensor] = []
        self._attn_v_caches: list[torch.Tensor] = []
        self._attn_k_bufs: list[torch.Tensor] = []
        self._attn_v_bufs: list[torch.Tensor] = []
        self._attn_graph_op_bufs: dict[tuple[int, int], torch.Tensor] = {}
        self._attn_graph_lse_bufs: dict[tuple[int, int], torch.Tensor] = {}
        self._attn_tables_dirty = True
        self._k_src_addrs: torch.Tensor | None = None
        self._v_src_addrs: torch.Tensor | None = None
        self._k_cache_addrs: torch.Tensor | None = None
        self._v_cache_addrs: torch.Tensor | None = None

        # MTP Draft Split-KV state
        self.draft_split_kv = DraftSplitKVState()

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    def register_gdn_layer(self, layer_name: str, conv_cache: torch.Tensor, ssm_cache: torch.Tensor) -> int:
        idx = self._gdn_layers.get(layer_name)
        if idx is not None:
            return idx
        idx = len(self._gdn_layers)
        self._gdn_layers[layer_name] = idx
        self._gdn_conv_caches.append(conv_cache)
        self._gdn_ssm_caches.append(ssm_cache)
        self._gdn_layer_conv_idx.append(None)
        self._gdn_layer_src_idx.append(None)
        self._gdn_layer_spec_2d.append(None)
        self._gdn_layer_prev_nacc.append(None)
        self._gdn_group_tables_cache.clear()
        if self._conv_compacted is None:
            self._conv_compacted = torch.zeros(conv_cache.shape[0], dtype=torch.bool, device=self.device)
        _, hv, dv, dk = ssm_cache.shape
        replay = torch.zeros((self.max_reqs + 1, hv, T_MAX, dv + dk + 1), dtype=torch.float32, device=self.device)
        self._gdn_replay_caches.append(replay)
        return idx

    def register_attn_layer(self, layer_name: str, k_cache: torch.Tensor, v_cache: torch.Tensor) -> int:
        idx = self._attn_layers.get(layer_name)
        if idx is not None:
            return idx
        idx = len(self._attn_layers)
        self._attn_layers[layer_name] = idx
        self._attn_k_caches.append(k_cache)
        self._attn_v_caches.append(v_cache)
        _, _, hkv, hd = k_cache.shape
        self._attn_k_bufs.append(torch.empty((self.max_tokens, hkv, hd), dtype=k_cache.dtype, device=self.device))
        self._attn_v_bufs.append(torch.empty((self.max_tokens, hkv, hd), dtype=v_cache.dtype, device=self.device))
        self._attn_tables_dirty = True
        return idx

    def _get_gdn_group_tables(
        self, layer_indices: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._gdn_group_tables_cache.get(layer_indices)
        if cached is not None:
            return cached
        conv_c = [self._gdn_conv_caches[i] for i in layer_indices]
        ssm_c = [self._gdn_ssm_caches[i] for i in layer_indices]
        rep_c = [self._gdn_replay_caches[i] for i in layer_indices]
        conv_base = torch.tensor([t.data_ptr() for t in conv_c], dtype=torch.int64, device=self.device).contiguous()
        conv_blk = torch.tensor([t.stride(0) for t in conv_c], dtype=torch.int64, device=self.device).contiguous()
        conv_dim = torch.tensor([t.stride(2) for t in conv_c], dtype=torch.int64, device=self.device).contiguous()
        conv_tok = torch.tensor([t.stride(1) for t in conv_c], dtype=torch.int64, device=self.device).contiguous()
        ssm_tbl = torch.tensor(
            [
                [[t.data_ptr() for t in ssm_c], [t.stride(0) for t in ssm_c]],
                [[t.data_ptr() for t in rep_c], [t.stride(0) for t in rep_c]],
            ],
            dtype=torch.int64,
            device=self.device,
        ).contiguous()
        res = (conv_base, conv_blk, conv_dim, conv_tok, ssm_tbl)
        self._gdn_group_tables_cache[layer_indices] = res
        return res

    def _rebuild_attn_tables(self) -> None:
        if not self._attn_tables_dirty or not self._attn_k_caches:
            return
        self._k_src_addrs = torch.tensor(
            [t.data_ptr() for t in self._attn_k_bufs], dtype=torch.int64, device=self.device
        ).contiguous()
        self._v_src_addrs = torch.tensor(
            [t.data_ptr() for t in self._attn_v_bufs], dtype=torch.int64, device=self.device
        ).contiguous()
        self._k_cache_addrs = torch.tensor(
            [t.data_ptr() for t in self._attn_k_caches], dtype=torch.int64, device=self.device
        ).contiguous()
        self._v_cache_addrs = torch.tensor(
            [t.data_ptr() for t in self._attn_v_caches], dtype=torch.int64, device=self.device
        ).contiguous()
        self._attn_tables_dirty = False

    # ------------------------------------------------------------------
    # Pending per-request Comb-Tree plan handoff (propose -> next verify)
    # ------------------------------------------------------------------

    def set_pending_plans(self, req_ids: list[str], plan: BatchTreePlan) -> None:
        """Store per-request plans produced by the drafter for the next verify step."""
        qsl = plan.query_start_loc.tolist()
        drafts = plan.draft_tokens.tolist()
        parents = plan.parent.tolist()
        branched = plan.is_branched.tolist()
        for r, rid in enumerate(req_ids):
            bos, eos = qsl[r], qsl[r + 1]
            self._pending_req_plans[rid] = ReqTreePlan(
                draft_token_ids=drafts[bos + 1 : eos],
                parent=parents[bos:eos],
                is_branched=bool(branched[r]),
            )

    def clear_pending_plans(self, req_ids: list[str] | None = None) -> None:
        if req_ids is None:
            self._pending_req_plans.clear()
        else:
            for rid in req_ids:
                self._pending_req_plans.pop(rid, None)

    def apply_pending_plans(
        self,
        req_ids: list[str],
        num_draft_tokens_per_req: np.ndarray,
        num_scheduled_tokens_np: np.ndarray,
        req_states_draft_tokens: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_bonus_tokens: int = 1,
        fallback_chain_k: int = 5,
    ) -> tuple[np.ndarray, np.ndarray, int, list[list[int]], list[bool]]:
        """Reconcile pending per-request tree plans with the scheduler's active batch."""
        max_cols = int(req_states_draft_tokens.shape[1])
        new_drafts = num_draft_tokens_per_req.copy()
        new_sched = num_scheduled_tokens_np.copy()
        parents_per_req: list[list[int]] = []
        is_branched: list[bool] = []

        write_rows: list[int] = []
        write_vals: list[list[int]] = []

        for r, rid in enumerate(req_ids):
            sched_k = int(num_draft_tokens_per_req[r])
            plan = self._pending_req_plans.pop(rid, None)
            if plan is not None and sched_k > 0 and len(plan.draft_token_ids) <= min(sched_k, max_cols, T_MAX - 1):
                k = len(plan.draft_token_ids)
                new_drafts[r] = k
                new_sched[r] = num_bonus_tokens + k
                parents_per_req.append(plan.parent)
                is_branched.append(plan.is_branched)
                padded = plan.draft_token_ids + [-1] * (max_cols - k)
                write_rows.append(r)
                write_vals.append(padded)
            else:
                k = min(sched_k, fallback_chain_k, T_MAX - 1)
                new_drafts[r] = k
                new_sched[r] = num_bonus_tokens + k
                parents_per_req.append(chain(num_bonus_tokens + k))
                is_branched.append(False)

        if write_rows:
            row_idx = idx_mapping[torch.tensor(write_rows, dtype=torch.long, device=idx_mapping.device)]
            vals_t = torch.tensor(
                write_vals, dtype=req_states_draft_tokens.dtype, device=req_states_draft_tokens.device
            )
            req_states_draft_tokens[row_idx] = vals_t

        return new_drafts, new_sched, int(new_drafts.sum()), parents_per_req, is_branched

    def _load_tree_buffers(
        self,
        parents_flat: list[int],
        qsl_cpu: torch.Tensor,
        prefix_lens_list: list[int],
        is_branched: list[bool],
        req_ids: list[str] | None = None,
    ) -> bool:
        batch = qsl_cpu.numel() - 1
        total = int(qsl_cpu[-1])
        if batch == 0 or total == 0 or batch > self.max_reqs or total > self.max_tokens:
            self.active = False
            self.last_step_was_tree = False
            return False
        lens = (qsl_cpu[1:] - qsl_cpu[:-1]).tolist()
        if any(n <= 0 or n > T_MAX for n in lens) or any(pl <= 0 for pl in prefix_lens_list[:batch]):
            self.active = False
            self.last_step_was_tree = False
            return False

        p_cpu = torch.tensor(parents_flat, dtype=torch.int32)
        validate_tree(p_cpu, qsl_cpu, t_max=T_MAX, max_depth=D_MAX)
        anc_cpu, depth_cpu = ancestor_table(p_cpu, qsl_cpu, max_depth=D_MAX)

        mask_cpu = torch.zeros((total, T_MAX), dtype=torch.int8)
        for t in range(total):
            d = int(depth_cpu[t])
            mask_cpu[t, anc_cpu[t, : d + 1]] = 1

        tok_req: list[int] = []
        tok_bos: list[int] = []
        qsl_list = qsl_cpu.tolist()
        for r in range(batch):
            bos, eos = qsl_list[r], qsl_list[r + 1]
            tok_req.extend([r] * (eos - bos))
            tok_bos.extend([bos] * (eos - bos))

        self.parent[:total].copy_(p_cpu, non_blocking=True)
        self.anc[:total].copy_(anc_cpu, non_blocking=True)
        self.depth[:total].copy_(depth_cpu, non_blocking=True)
        self.tree_mask_i8[:total].copy_(mask_cpu, non_blocking=True)
        self.qsl[: batch + 1].copy_(qsl_cpu, non_blocking=True)
        self.qsl[batch + 1 :].fill_(total)
        self.qsl_cpu[: batch + 1].copy_(qsl_cpu)
        self.qsl_cpu[batch + 1 :].fill_(total)
        self.token_req_idx[:total].copy_(torch.tensor(tok_req, dtype=torch.long), non_blocking=True)
        self.token_bos_idx[:total].copy_(torch.tensor(tok_bos, dtype=torch.long), non_blocking=True)

        self.prefix_lens_list = [int(x) for x in prefix_lens_list[:batch]]
        self.prefix_lens[:batch].copy_(torch.tensor(self.prefix_lens_list, dtype=torch.int32), non_blocking=True)
        self.attn_actual_seq_q = qsl_list[1:]
        self.attn_block_table = None
        self.num_spec_reqs = batch
        self.num_spec_tokens = total
        self.is_branched_cpu = list(is_branched[:batch])
        self.any_branched = any(self.is_branched_cpu)
        self.req_ids_step = list(req_ids[:batch]) if req_ids is not None else []
        self._attn_committed_by_stock_fia = False
        self._hybrid_commit_mask = None
        self.active = True
        return True

    def prepare_chain_step(self, qsl_cpu: torch.Tensor, prefix_lens_list: list[int]) -> bool:
        """Populate tree buffers for a standard speculative chain batch."""
        batch = qsl_cpu.numel() - 1
        lens = (qsl_cpu[1:] - qsl_cpu[:-1]).tolist()
        parents = sum((chain(n) for n in lens), [])
        return self._load_tree_buffers(parents, qsl_cpu, prefix_lens_list, [False] * batch)

    def prepare_comb_step(
        self,
        parents_per_req: list[list[int]],
        qsl_cpu: torch.Tensor,
        prefix_lens_list: list[int],
        is_branched: list[bool],
        req_ids: list[str] | None = None,
    ) -> bool:
        """Load a ragged Comb-Tree batch into static device buffers."""
        parents = sum(parents_per_req, [])
        return self._load_tree_buffers(parents, qsl_cpu, prefix_lens_list, is_branched, req_ids=req_ids)

    # ------------------------------------------------------------------
    # Tree RoPE / M-RoPE position adjustment (zero host syncs)
    # ------------------------------------------------------------------

    def apply_tree_positions_1d(self, positions: torch.Tensor) -> None:
        """Rewrite 1D decode positions: ``positions[bos + i] = positions[bos] + depth[bos + i]``."""
        if not self.active or not self.any_branched or self.num_spec_tokens == 0:
            return
        total = self.num_spec_tokens
        root_pos = positions[self.token_bos_idx[:total]]
        positions[:total].copy_(root_pos + self.depth[:total].to(positions.dtype))

    def apply_tree_positions_mrope(self, mrope_positions: torch.Tensor) -> None:
        """Rewrite 3D M-RoPE decode positions ``[3, T]`` along tree depths."""
        if not self.active or not self.any_branched or self.num_spec_tokens == 0:
            return
        total = self.num_spec_tokens
        if mrope_positions.ndim == 2:
            root_pos = mrope_positions[:, self.token_bos_idx[:total]]
            mrope_positions[:, :total].copy_(root_pos + self.depth[:total].to(mrope_positions.dtype).unsqueeze(0))
        else:
            self.apply_tree_positions_1d(mrope_positions)

    # ------------------------------------------------------------------
    # Target GDN & Attention verify hooks
    # ------------------------------------------------------------------

    def get_stock_conv_num_accepted(
        self, conv_state_indices: torch.Tensor, num_accepted_tokens: torch.Tensor
    ) -> torch.Tensor:
        """Adjust ``num_accepted_tokens`` for stock ``causal_conv1d_update`` after a compacted tree step."""
        if self._conv_compacted is None:
            return num_accepted_tokens
        slots = conv_state_indices.clamp(min=0, max=self._conv_compacted.shape[0] - 1).to(torch.long)
        self._stock_conv_slots_this_step = slots
        is_comp = self._conv_compacted[slots]
        return torch.where(is_comp, torch.ones_like(num_accepted_tokens), num_accepted_tokens)

    def finish_non_tree_step(self) -> None:
        """Mark any conv slots touched by stock ``causal_conv1d_update`` as uncompacted."""
        if self._conv_compacted is not None and self._stock_conv_slots_this_step is not None:
            self._conv_compacted[self._stock_conv_slots_this_step] = False
        self._stock_conv_slots_this_step = None

    def run_gdn_conv(
        self,
        layer_name: str,
        x: torch.Tensor,
        conv_cache: torch.Tensor,
        ssm_cache: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        conv_state_indices: torch.Tensor,
        activation: str | None,
        out: torch.Tensor,
        prev_num_accepted: torch.Tensor | None = None,
        capturing: bool = False,
    ) -> torch.Tensor:
        from vllm_ascend.ops.triton.mamba.gdn_tree_conv1d import gdn_tree_conv1d

        idx = self.register_gdn_layer(layer_name, conv_cache, ssm_cache)
        if idx == 0:
            self._step_hist_off_cache.clear()
        batch = conv_state_indices.shape[0] if capturing else self.num_spec_reqs
        total = x.shape[0] if capturing else self.num_spec_tokens
        c_idx = conv_state_indices[:batch]
        prev_c = self._gdn_layer_conv_idx[idx]
        if (
            prev_c is None
            or conv_state_indices.shape[0] >= prev_c.shape[0]
            or conv_state_indices.untyped_storage().data_ptr() != prev_c.untyped_storage().data_ptr()
        ):
            self._gdn_layer_conv_idx[idx] = conv_state_indices

        # Hoist per-KV-group hist_offset computation across GDN layers (48x -> ~3x).
        hist_offset = None
        if prev_num_accepted is not None and self._conv_compacted is not None:
            h_key = (c_idx.data_ptr(), prev_num_accepted.data_ptr(), batch)
            hist_offset = self._step_hist_off_cache.get(h_key)
            if hist_offset is None:
                slots = c_idx.clamp(min=0, max=self._conv_compacted.shape[0] - 1).to(torch.long)
                is_comp = self._conv_compacted[slots]
                raw_off = (prev_num_accepted[:batch].to(torch.int32) - 1).clamp(min=0)
                hist_offset = torch.where(is_comp, torch.zeros_like(raw_off), raw_off)
                self._step_hist_off_cache[h_key] = hist_offset

        max_q = min(T_MAX, int(conv_cache.shape[1]) - int(weight.shape[0]) + 2)
        return gdn_tree_conv1d(
            x[:total],
            conv_cache,
            weight,
            conv_state_indices=c_idx,
            query_start_loc=self.qsl[: batch + 1],
            max_query_len=max_q,
            bias=bias,
            activation=activation,
            anc=self.anc[:total],
            depth=self.depth[:total],
            hist_offset=hist_offset,
            validate=False,
            out=out[:total],
        )

    def run_gdn_verify(
        self,
        layer_name: str,
        A_log: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        ssm_cache: torch.Tensor,
        spec_state_indices_tensor: torch.Tensor,
        prev_num_accepted: torch.Tensor | None = None,
        capturing: bool = False,
    ) -> torch.Tensor:
        from vllm_ascend.ops.triton.gdn.gdn_tree_verify import gdn_tree_verify

        idx = self._gdn_layers[layer_name]
        if idx == 0:
            self._step_src_idx_cache.clear()
        replay_cache = self._gdn_replay_caches[idx]
        batch = spec_state_indices_tensor.shape[0] if capturing else self.num_spec_reqs
        total = q.shape[1] if capturing else self.num_spec_tokens
        s_key = (
            spec_state_indices_tensor.data_ptr(),
            prev_num_accepted.data_ptr() if prev_num_accepted is not None else 0,
            batch,
        )
        src_idx = self._step_src_idx_cache.get(s_key)
        if src_idx is None:
            if spec_state_indices_tensor.ndim == 2:
                if prev_num_accepted is not None and spec_state_indices_tensor.shape[1] > 1:
                    in_col = (
                        (prev_num_accepted[:batch] - 1)
                        .clamp(min=0, max=spec_state_indices_tensor.shape[1] - 1)
                        .to(torch.long)
                    )
                    src_idx = (
                        spec_state_indices_tensor[:batch]
                        .gather(1, in_col[:, None])
                        .squeeze(1)
                        .to(torch.int32)
                        .contiguous()
                    )
                else:
                    src_idx = spec_state_indices_tensor[:batch, 0].to(torch.int32).contiguous()
            else:
                src_idx = spec_state_indices_tensor[:batch].to(torch.int32).contiguous()
            self._step_src_idx_cache[s_key] = src_idx

        self._gdn_layer_src_idx[idx] = src_idx
        prev_s2d = self._gdn_layer_spec_2d[idx]
        if (
            prev_s2d is None
            or spec_state_indices_tensor.shape[0] >= prev_s2d.shape[0]
            or spec_state_indices_tensor.untyped_storage().data_ptr() != prev_s2d.untyped_storage().data_ptr()
        ):
            self._gdn_layer_spec_2d[idx] = spec_state_indices_tensor
        prev_na = self._gdn_layer_prev_nacc[idx]
        if prev_num_accepted is not None and (
            prev_na is None
            or prev_num_accepted.shape[0] >= prev_na.shape[0]
            or prev_num_accepted.untyped_storage().data_ptr() != prev_na.untyped_storage().data_ptr()
        ):
            self._gdn_layer_prev_nacc[idx] = prev_num_accepted

        return gdn_tree_verify(
            A_log,
            a[:total],
            b[:total],
            dt_bias,
            q[:, :total],
            k[:, :total],
            v[:, :total],
            checkpoint_state=ssm_cache,
            replay_cache=replay_cache,
            query_start_loc=self.qsl[: batch + 1],
            state_indices=src_idx,
            replay_indices=self.replay_indices[:batch],
            parent=self.parent[:total],
            spec_query_len=T_MAX,
            anc=self.anc[:total],
            depth=self.depth[:total],
            validate=False,
        )

    def should_use_stock_fia_for_step(self) -> bool:
        """True when hybrid_attn is enabled and zero requests in the batch are branched."""
        return self.hybrid_attn and not self.any_branched

    def run_attn_verify(
        self,
        layer_name: str,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        scale: float,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Split-KV target attention over prefix paged KV + fused local tree merge."""
        from vllm_ascend.ops.triton.spec_decode.tree_attn_merge import split_kv_tree_attn_fused

        idx = self.register_attn_layer(layer_name, k_cache, v_cache)
        batch = self.num_spec_reqs
        total = self.num_spec_tokens
        self.attn_block_table = block_table[:batch]
        self._attn_k_bufs[idx][:total].copy_(k_new[:total])
        self._attn_v_bufs[idx][:total].copy_(v_new[:total])
        k_c3d = k_cache.view(k_cache.shape[0], k_cache.shape[1], -1)
        v_c3d = v_cache.view(v_cache.shape[0], v_cache.shape[1], -1)
        self._attn_committed_by_stock_fia = False
        self._hybrid_commit_mask = None
        return split_kv_tree_attn_fused(
            q[:total],
            k_new[:total],
            v_new[:total],
            k_c3d,
            v_c3d,
            self.attn_block_table,
            self.attn_actual_seq_q,
            self.prefix_lens_list,
            self.qsl[: batch + 1],
            self.tree_mask_i8[:total],
            block_size,
            scale,
            out=out[:total],
        )

    def run_attn_verify_hybrid(
        self,
        layer_name: str,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_size: int,
        scale: float,
        attn_mask: torch.Tensor | None,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Hybrid Chain/Tree Attention: branched reqs use Split-KV, plain chains use stock FIA(sm=3)."""
        import torch_npu

        from vllm_ascend.ops.triton.spec_decode.tree_attn_merge import split_kv_tree_attn_fused

        batch = self.num_spec_reqs
        total = self.num_spec_tokens
        if not self.hybrid_attn or all(self.is_branched_cpu[:batch]):
            return self.run_attn_verify(
                layer_name, q, k_new, v_new, k_cache, v_cache, block_table, block_size, scale, out
            )

        idx = self.register_attn_layer(layer_name, k_cache, v_cache)
        self.attn_block_table = block_table[:batch]
        self._attn_k_bufs[idx][:total].copy_(k_new[:total])
        self._attn_v_bufs[idx][:total].copy_(v_new[:total])

        qsl_list = self.qsl_cpu[: batch + 1].tolist()
        tree_reqs = [r for r in range(batch) if self.is_branched_cpu[r]]
        chain_reqs = [r for r in range(batch) if not self.is_branched_cpu[r]]
        k_c3d = k_cache.view(k_cache.shape[0], k_cache.shape[1], -1)
        v_c3d = v_cache.view(v_cache.shape[0], v_cache.shape[1], -1)
        num_heads, head_dim = q.shape[1], q.shape[2]
        num_kv_heads = k_new.shape[1]

        if chain_reqs:
            c_tok_idx: list[int] = []
            c_seq_q: list[int] = []
            c_seq_kv: list[int] = []
            acc_q = 0
            for r in chain_reqs:
                bos, eos = qsl_list[r], qsl_list[r + 1]
                qlen = eos - bos
                c_tok_idx.extend(range(bos, eos))
                acc_q += qlen
                c_seq_q.append(acc_q)
                c_seq_kv.append(self.prefix_lens_list[r] + qlen)
            c_tok_t = torch.tensor(c_tok_idx, dtype=torch.long, device=self.device)
            c_req_t = torch.tensor(chain_reqs, dtype=torch.long, device=self.device)
            c_slots = slot_mapping[c_tok_t].to(torch.long)
            blk_ids = c_slots // block_size
            blk_offs = c_slots % block_size
            k_cache[blk_ids, blk_offs] = k_new[c_tok_t]
            v_cache[blk_ids, blk_offs] = v_new[c_tok_t]
            c_out, _ = torch_npu.npu_fused_infer_attention_score(
                query=q[c_tok_t],
                key=k_c3d,
                value=v_c3d,
                atten_mask=attn_mask,
                block_table=block_table[c_req_t],
                input_layout="TND",
                block_size=block_size,
                actual_seq_lengths=c_seq_q,
                actual_seq_lengths_kv=c_seq_kv,
                num_key_value_heads=num_kv_heads,
                num_heads=num_heads,
                scale=scale,
                sparse_mode=3,
            )
            out[c_tok_t] = c_out.reshape(-1, num_heads, head_dim)

        if tree_reqs:
            t_tok_idx: list[int] = []
            t_qsl = [0]
            t_seq_kv: list[int] = []
            for r in tree_reqs:
                bos, eos = qsl_list[r], qsl_list[r + 1]
                t_tok_idx.extend(range(bos, eos))
                t_qsl.append(len(t_tok_idx))
                t_seq_kv.append(self.prefix_lens_list[r])
            t_tok_t = torch.tensor(t_tok_idx, dtype=torch.long, device=self.device)
            t_req_t = torch.tensor(tree_reqs, dtype=torch.long, device=self.device)
            t_qsl_t = torch.tensor(t_qsl, dtype=torch.int32, device=self.device)
            t_out = split_kv_tree_attn_fused(
                q[t_tok_t],
                k_new[t_tok_t],
                v_new[t_tok_t],
                k_c3d,
                v_c3d,
                block_table[t_req_t],
                t_qsl[1:],
                t_seq_kv,
                t_qsl_t,
                self.tree_mask_i8[t_tok_t],
                block_size,
                scale,
            )
            out[t_tok_t] = t_out

        self._attn_committed_by_stock_fia = False
        self._hybrid_commit_mask = torch.tensor(self.is_branched_cpu[:batch], dtype=torch.bool, device=self.device)
        return out

    # ------------------------------------------------------------------
    # ACL-Graph Capturable Split-KV Attention Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def compute_graph_prefix_lens(actual_seq_lengths_q: list[int], seq_lens_list: list[int]) -> list[int]:
        """Compute per-request prefix KV lengths from FIA metadata (handles graph-padded trailing 0s)."""
        pref: list[int] = []
        prev_q = 0
        for q_end, seq_len in zip(actual_seq_lengths_q, seq_lens_list):
            q_len = q_end - prev_q
            prev_q = q_end
            if seq_len <= 0 or q_len <= 0:
                pref.append(0)
            else:
                pref.append(max(1, seq_len - q_len))
        return pref

    def get_graph_scratch(
        self,
        layer_idx: int,
        num_tokens: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (layer_idx, num_tokens)
        if key not in self._attn_graph_op_bufs:
            self._attn_graph_op_bufs[key] = torch.empty(
                (num_tokens, num_heads, head_dim), dtype=dtype, device=self.device
            )
            self._attn_graph_lse_bufs[key] = torch.empty(
                (num_tokens, num_heads, 1), dtype=torch.float32, device=self.device
            )
        return self._attn_graph_op_bufs[key], self._attn_graph_lse_bufs[key]

    # ------------------------------------------------------------------
    # MTP Draft Split-KV Attention Hook (Passes 1..4)
    # ------------------------------------------------------------------

    def run_draft_split_kv_attn(
        self,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_size: int,
        scale: float,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Split-KV attention for MTP's draft attention layer during multi-pass tree drafting."""
        import torch_npu

        st = self.draft_split_kv
        n_cur, num_heads, head_dim = q.shape
        num_kv_heads = k_new.shape[1]
        assert st.cur_node_ids is not None and st.anc_node_ids is not None
        assert st.prefix_lens_list is not None and st.actual_seq_q is not None and st.block_table is not None

        if st.k_hist is None or st.k_hist.shape[1] != num_kv_heads or st.k_hist.shape[2] != head_dim:
            st.k_hist = torch.empty((self.max_tokens * 2, num_kv_heads, head_dim), dtype=k_new.dtype, device=q.device)
            st.v_hist = torch.empty((self.max_tokens * 2, num_kv_heads, head_dim), dtype=v_new.dtype, device=q.device)

        st.k_hist[st.cur_node_ids] = k_new[:n_cur]
        st.v_hist[st.cur_node_ids] = v_new[:n_cur]

        k_c3d = k_cache.view(k_cache.shape[0], k_cache.shape[1], -1)
        v_c3d = v_cache.view(v_cache.shape[0], v_cache.shape[1], -1)
        out_p, lse_p = torch_npu.npu_fused_infer_attention_score(
            query=q[:n_cur],
            key=k_c3d,
            value=v_c3d,
            atten_mask=None,
            block_table=st.block_table,
            input_layout="TND",
            block_size=block_size,
            actual_seq_lengths=st.actual_seq_q,
            actual_seq_lengths_kv=st.prefix_lens_list,
            num_key_value_heads=num_kv_heads,
            num_heads=num_heads,
            scale=scale,
            sparse_mode=0,
            softmax_lse_flag=True,
        )
        k_anc = st.k_hist[st.anc_node_ids]
        v_anc = st.v_hist[st.anc_node_ids]
        merged = draft_split_kv_local_merge(
            q[:n_cur], k_anc, v_anc, out_p.reshape(n_cur, num_heads, head_dim), lse_p, scale
        )
        out[:n_cur].copy_(merged)
        return out

    # ------------------------------------------------------------------
    # Device-Side Greedy Tree Accept + SamplerOutput Packing (Zero Sync)
    # ------------------------------------------------------------------

    def accept_tree_logits(
        self,
        input_ids: torch.Tensor,
        logits: torch.Tensor,
        max_sampled_cols: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Greedy tree accept on device -> ``(sampled_token_ids, num_sampled, num_rejected)``."""
        batch = self.num_spec_reqs
        total = self.num_spec_tokens
        dev = logits.device
        target_argmax = logits[:total].argmax(dim=-1)
        accepted_pos, num_accepted, bonus = greedy_accept_tree_device(
            input_ids[:total].to(target_argmax.dtype),
            self.parent[:total],
            target_argmax,
            self.qsl[: batch + 1],
            anc=self.anc[:total],
            depth=self.depth[:total],
            t_max=T_MAX,
        )

        l_max = min(D_MAX, max_sampled_cols)
        sampled = torch.full((batch, max_sampled_cols), -1, dtype=torch.int32, device=dev)
        bos = self.qsl[:batch].to(torch.long)
        cols = torch.arange(l_max, device=dev, dtype=torch.int32)

        shift_pos = torch.zeros((batch, l_max), dtype=torch.long, device=dev)
        if l_max > 1:
            shift_pos[:, : l_max - 1] = accepted_pos[:, 1:l_max].clamp(min=0).to(torch.long)
        gather_idx = (bos[:, None] + shift_pos).clamp(max=max(total - 1, 0))
        draft_emitted = input_ids[gather_idx].to(torch.int32)

        is_accepted_draft = cols[None, :] < (num_accepted[:, None] - 1)
        is_bonus = cols[None, :] == (num_accepted[:, None] - 1)
        row_tokens = torch.where(
            is_accepted_draft,
            draft_emitted,
            torch.where(is_bonus, bonus[:, None].to(torch.int32), torch.full_like(draft_emitted, -1)),
        )
        sampled[:, :l_max] = row_tokens

        q_lens = (self.qsl[1 : batch + 1] - self.qsl[:batch]).to(torch.int32)
        num_sampled = num_accepted.to(torch.int32)
        num_rejected = (q_lens - num_sampled).clamp(min=0)

        self.last_step_was_tree = True
        self.last_accepted_pos = accepted_pos
        self.last_num_accepted = num_sampled
        self.last_sampled_tokens = sampled
        self.last_qsl = self.qsl[: batch + 1].clone()
        self.last_prefix_lens = self.prefix_lens[:batch].clone()
        self.last_prefix_lens_list = list(self.prefix_lens_list)
        return sampled, num_sampled, num_rejected

    # ------------------------------------------------------------------
    # Post-Accept Multi-Layer Commit (GDN Conv + GDN SSM + Attn KV)
    # ------------------------------------------------------------------

    def commit_all(self, accepted_pos: torch.Tensor, num_accepted: torch.Tensor) -> None:
        """Commit GDN conv states, GDN SSM states, and Full-Attention KV caches."""
        if not self.active or self.num_spec_reqs == 0:
            return
        from vllm_ascend.ops.triton.gdn.gdn_tree_commit import gdn_tree_commit
        from vllm_ascend.ops.triton.mamba.gdn_tree_conv1d import tree_compact_conv_state
        from vllm_ascend.ops.triton.spec_decode.tree_kv_commit import tree_commit_kv_cache

        batch = self.num_spec_reqs
        acc = accepted_pos[:batch].to(device=self.device, dtype=torch.int32)
        n_acc = num_accepted[:batch].to(device=self.device, dtype=torch.int32)
        zeros = self._zeros_buf[:batch]

        if self._gdn_conv_caches:
            conv_hist_len = 3
            groups: dict[int, list[int]] = {}
            for lidx in range(len(self._gdn_conv_caches)):
                c_t = self._gdn_layer_conv_idx[lidx]
                s2d_t = self._gdn_layer_spec_2d[lidx]
                if c_t is None or self._gdn_layer_src_idx[lidx] is None:
                    continue
                key = s2d_t.data_ptr() if s2d_t is not None else c_t.data_ptr()
                groups.setdefault(key, []).append(lidx)

            for g_layers in groups.values():
                l0 = g_layers[0]
                conv_base, conv_blk, conv_dim, conv_tok, ssm_tbl = self._get_gdn_group_tables(tuple(g_layers))
                c_idx_full = self._gdn_layer_conv_idx[l0]
                spec_2d_full = self._gdn_layer_spec_2d[l0]
                prev_nacc_full = self._gdn_layer_prev_nacc[l0]
                assert c_idx_full is not None and spec_2d_full is not None

                c_idx = c_idx_full[:batch].contiguous()
                spec_2d = spec_2d_full[:batch]
                if spec_2d.ndim == 2 and spec_2d.shape[1] > 1 and prev_nacc_full is not None:
                    in_col = (
                        (prev_nacc_full[:batch].to(torch.int32) - 1)
                        .clamp(min=0, max=spec_2d.shape[1] - 1)
                        .to(torch.long)
                    )
                    src_idx = spec_2d.gather(1, in_col[:, None]).squeeze(1).to(torch.int32)
                elif spec_2d.ndim == 2:
                    src_idx = spec_2d[:, 0].to(torch.int32)
                else:
                    src_idx = spec_2d.to(torch.int32)

                tree_compact_conv_state(
                    self._gdn_conv_caches[l0],
                    conv_base,
                    conv_blk,
                    conv_dim,
                    conv_tok,
                    c_idx,
                    acc,
                    n_acc,
                    c_idx,
                    zeros,
                    zeros,
                    conv_history_len=conv_hist_len,
                    align_mode=False,
                )
                if self._conv_compacted is not None:
                    c_slots = c_idx.clamp(min=0, max=self._conv_compacted.shape[0] - 1).to(torch.long)
                    self._conv_compacted[c_slots] = True

                if spec_2d.ndim == 2 and spec_2d.shape[1] > 1:
                    col = (n_acc - 1).clamp(min=0, max=spec_2d.shape[1] - 1).to(torch.long)
                    final_idx = spec_2d.gather(1, col[:, None]).squeeze(1).to(torch.int32)
                else:
                    final_idx = src_idx
                gdn_tree_commit(
                    self._gdn_ssm_caches[l0],
                    self._gdn_replay_caches[l0],
                    ssm_tbl,
                    src_idx,
                    acc,
                    n_acc,
                    final_idx,
                    zeros,
                    zeros,
                    spec_query_len=T_MAX,
                    align_mode=False,
                    replay_indices=self.replay_indices[:batch],
                )
            logger.debug("Tree commit completed across %d GDN KV groups (batch=%d).", len(groups), batch)

        if self._attn_k_caches and self.attn_block_table is not None and not self._attn_committed_by_stock_fia:
            self._rebuild_attn_tables()
            assert (
                self._k_src_addrs is not None
                and self._v_src_addrs is not None
                and self._k_cache_addrs is not None
                and self._v_cache_addrs is not None
            )
            kv_n_acc = n_acc
            if self._hybrid_commit_mask is not None:
                kv_n_acc = torch.where(self._hybrid_commit_mask[:batch], n_acc, zeros)
            tree_commit_kv_cache(
                self._attn_k_bufs[0],
                self._attn_k_caches[0],
                self._k_src_addrs,
                self._v_src_addrs,
                self._k_cache_addrs,
                self._v_cache_addrs,
                self.qsl[: batch + 1],
                acc,
                kv_n_acc,
                self.prefix_lens[:batch],
                self.attn_block_table,
            )
        self.active = False


_ACTIVE_TREE_RUNTIME: TreeVerifyRuntime | None = None


def get_active_tree_runtime() -> TreeVerifyRuntime | None:
    """Return the active runner's ``TreeVerifyRuntime``, or ``None`` when tree spec-decode is disabled."""
    return _ACTIVE_TREE_RUNTIME


def set_active_tree_runtime(runtime: TreeVerifyRuntime | None) -> None:
    """Bind or clear the active runner's ``TreeVerifyRuntime``."""
    global _ACTIVE_TREE_RUNTIME
    _ACTIVE_TREE_RUNTIME = runtime


def reset_active_tree_runtime() -> None:
    """Clear the active ``TreeVerifyRuntime`` (used on runner shutdown and between tests)."""
    set_active_tree_runtime(None)
