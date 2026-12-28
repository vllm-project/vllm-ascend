# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""BS1 Resident Verify model adapter.

Extracts post-load weights, attention KV handles, and Engram rows from vLLM
modules and delegates all C-ABI descriptor assembly and native kernel execution
to ``dsv41_kernels.resident.ResidentRuntime``.

Memory footprint: allocates NZ-packed attention/shared-expert weight copies,
two private UbMem communication windows, and 1,024-page device-resident KV /
indexer staging planes per rank (sized for 128K single-request decode).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch_npu

from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector

from . import ops
from .attention import decode_metadata, wait_metadata
from .shape import (
    ENGRAM_HEAD_DIM,
    ENGRAM_LAYERS,
    ENGRAM_LOCAL_HASH_COLS,
    ENGRAM_SHARD,
    ENGRAM_WIDTH,
    HC_MULT,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    MX_GROUP_SIZE,
    TARGET_ROWS,
    TP_SIZE,
    DeferredTail,
)

_ACL_FORMAT_ND = 2
_ACL_FORMAT_FRACTAL_NZ = 29
_SHARED_LIVE_WIDTH = INTERMEDIATE // TP_SIZE
_SHARED_WIDE_WIDTH = 320
_SHARED_NARROW_WIDTH = 256
_SHARED_WIDE_RANKS = 4
_COMPRESSOR_SPLIT_LAYER = 20
_NUM_LONG_KV_LAYERS = 4


def _unpack_mx_fp8(layer: Any, *, transposed: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Recover logical FP8 weight rows and scales from a post-load MX projection."""
    weight = layer.weight.detach()
    if torch_npu.get_npu_format(weight) != _ACL_FORMAT_ND:
        weight = torch_npu.npu_format_cast(weight.view(torch.uint8), _ACL_FORMAT_ND)
    weight = weight.view(torch.uint8).squeeze(0)
    scale = layer.weight_scale.detach().squeeze(0)
    if transposed:
        weight = weight.T
        scale = scale.transpose(0, 1)
    return weight.contiguous(), scale.reshape(weight.size(0), -1).contiguous()


def _repartition_shared_experts(shared: Any, group: Any, rank: int) -> list[torch.Tensor]:
    """Repartition 288 live channels per worker into four 320 and four 256 shards."""
    start = (
        min(rank, _SHARED_WIDE_RANKS) * _SHARED_WIDE_WIDTH + max(0, rank - _SHARED_WIDE_RANKS) * _SHARED_NARROW_WIDTH
    )
    stop = start + (_SHARED_WIDE_WIDTH if rank < _SHARED_WIDE_RANKS else _SHARED_NARROW_WIDTH)

    def gather(x: torch.Tensor) -> torch.Tensor:
        out = x.new_empty((TP_SIZE * x.size(0), *x.shape[1:]))
        torch.distributed.all_gather_into_tensor(out, x.contiguous(), group=group)
        return out

    up = []
    for tensor in _unpack_mx_fp8(shared.gate_up_proj):
        rows = gather(tensor.view(2, _SHARED_WIDE_WIDTH, -1)[:, :_SHARED_LIVE_WIDTH].transpose(0, 1))[start:stop]
        up.append(rows.view(-1, 64, 2, tensor.size(1)).transpose(1, 2).flatten(0, 2))
    down = [
        gather(tensor.T[: _SHARED_LIVE_WIDTH // unit])[start // unit : stop // unit].T
        for tensor, unit in zip(_unpack_mx_fp8(shared.down_proj), (1, MX_GROUP_SIZE), strict=True)
    ]
    return [*ops.resident.nz(up[0], up[1], 128), *ops.resident.nz(down[0], down[1], 160)]


def _pack_indexer_weights(layer_idx: int, attn: Any, qkv: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """Pack indexer QKV/query/weight projections into the per-layer kernel ABI dict."""
    idx = attn.indexer
    qkv_w, qkv_s = ops.pack_qkv_32aic_5chunk(*qkv)
    # Resident indexer consumes the same packed query projection for both main Q_b and indexer Q.
    qb_w, qb_s = ops.pack_qb_32aic_1d_nz(*_unpack_mx_fp8(idx.wq_b, transposed=False))
    iw_nz = torch_npu.npu_format_cast(idx.weights_proj.weight, _ACL_FORMAT_FRACTAL_NZ)
    if layer_idx > _COMPRESSOR_SPLIT_LAYER:
        # Query-only rerank layers (L24/28/32/36) use the mode-3 ABI key names.
        return {
            "w_qkv_nz": qkv_w,
            "ws_qkv_32": qkv_s,
            "q_gamma": attn.q_norm.weight,
            "kv_gamma": attn.kv_norm.weight,
            "w_qb_nz": qb_w,
            "ws_qb": qb_s,
            "iq_nz": qb_w,
            "iq_sf": qb_s,
            "iw_nz": iw_nz,
        }
    comp = attn.compressor
    comp_w = torch_npu.npu_format_cast(comp.wkv.weight.detach(), _ACL_FORMAT_ND).bfloat16()
    if layer_idx < _COMPRESSOR_SPLIT_LAYER:
        gate_w = torch_npu.npu_format_cast(comp.wgate.weight.detach(), _ACL_FORMAT_ND).bfloat16()
        comp_w = torch.cat([gate_w, comp_w])
    return {
        "wa": qkv_w,
        "was": qkv_s,
        "qg": attn.q_norm.weight,
        "kg": attn.kv_norm.weight,
        "wb": qb_w,
        "wbs": qb_s,
        "iqw": qb_w,
        "iqws": qb_s,
        "iww": iw_nz,
        "w": torch_npu.npu_format_cast(idx.wk.weight.detach(), _ACL_FORMAT_ND),
        "gamma": idx.k_norm.weight,
        "cw": comp_w,
        "cg": comp.norm.weight,
    }


def _extract_model_weights(
    model: Any, group: Any, rank: int, tail: Sequence[torch.Tensor]
) -> tuple[list[list[Any]], dict[int, dict[str, torch.Tensor]], list[list[torch.Tensor]]]:
    """Collect packed weight descriptors after quantization has finalized all parameters."""
    abi = ops.resident
    index_layers = abi.INDEX_LAYERS
    weights, indexers, engrams = [], {}, []
    for layer_idx, layer in enumerate(model.layers):
        attn, moe = layer.self_attn, layer.mlp
        routed = moe.experts.routed_experts
        if not routed.resident_verify or not routed.tp8_packed_inplace:
            raise RuntimeError("Incomplete Verify placement")
        qkv = [torch.cat(parts) for parts in zip(_unpack_mx_fp8(attn.wq_a), _unpack_mx_fp8(attn.wkv), strict=True)]
        if layer_idx in index_layers:
            indexers[layer_idx] = _pack_indexer_weights(layer_idx, attn, qkv)
        if layer_idx in ENGRAM_LAYERS:
            engram = layer.engram
            engrams.append(
                [*abi.nz(*_unpack_mx_fp8(engram.wkv), 128), engram.q_weight.float() * engram.k_weight.float()]
            )
        if layer_idx < LAYERS - 1:
            next_layer = model.layers[layer_idx + 1]
            next_mix = abi.pack_hc(next_layer.hc_attn_fn, next_layer.hc_attn_scale, next_layer.hc_attn_base)
            next_norm = next_layer.input_layernorm.weight
        else:
            next_mix = abi.pack_hc(*tail)
            next_norm = model.norm.weight
        weights.append(
            [
                # Attention QKV/Q_b/sink + slot 7 placeholder (filled with per-layer SWA buffer by ResidentRuntime)
                *abi.nz(qkv[0], qkv[1], 64),
                attn.q_norm.weight,
                attn.kv_norm.weight,
                *abi.nz(*_unpack_mx_fp8(attn.wq_b), 128),
                attn.attn_sink,
                None,
                # Attention output projections & FFN hyper-connection / norm
                *abi.nz(*_unpack_mx_fp8(attn.wo_a), 64),
                *abi.nz(*_unpack_mx_fp8(attn.wo_b), 256),
                *abi.pack_hc(layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base),
                layer.post_attention_layernorm.weight,
                # Router gate, unused 8-float ABI scratch slot, bias, routed & shared experts
                abi.nz_bf(moe.gate.weight, 32),
                torch.zeros(TP_SIZE, device=moe.gate.weight.device, dtype=torch.float32),
                moe.gate.e_score_correction_bias,
                routed.w13_weight,
                routed.w13_weight_scale,
                routed.w2_weight,
                routed.w2_weight_scale,
                *_repartition_shared_experts(moe.shared_experts, group, rank),
                # Next-layer (or tail) hyper-connection & norm
                *next_mix,
                next_norm,
            ]
        )
    return weights, indexers, engrams


class ResidentVerify:
    """Thin vLLM model/metadata adapter over ``dsv41_kernels.resident.ResidentRuntime``."""

    def __init__(
        self,
        model: Any,
        ctx: Any,
        group: Any,
        cpu_group: Any,
        tail: Sequence[torch.Tensor],
        num_tokens: int = 6,
    ) -> None:
        if num_tokens not in TARGET_ROWS:
            raise ValueError(f"Unsupported Resident Verify num_tokens={num_tokens}; expected {TARGET_ROWS}")
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Register the Verify windows before graph capture")
        # Release empty checkpoint staging segments before long-lived NZ allocations.
        torch.npu.empty_cache()
        self.num_tokens = num_tokens
        self.rank = ctx.rank
        self.device = model.norm.weight.device
        self.ctx = ctx

        modes = {bool(layer.mlp.experts.routed_experts.resident_w4a8) for layer in model.layers}
        if len(modes) != 1:
            raise ValueError("Resident Verify requires consistent resident_w4a8 across all layers")
        self.w4a8 = modes.pop()

        # Extract and validate all weights before registering private UbMem windows
        # so an incomplete placement raises cleanly without leaking IPC windows.
        layer_weights, indexer_weights, engram_weights = _extract_model_weights(model, group, self.rank, tail)
        comm_buf = ctx.register_window(group, cpu_group)
        comm_window = ctx.register_window(group, cpu_group)
        self._long_layers = frozenset(ops.resident.INDEX_LAYERS[:_NUM_LONG_KV_LAYERS])
        self._runtime = ops.resident.ResidentRuntime(
            num_tokens=num_tokens,
            w4a8=self.w4a8,
            rank=self.rank,
            device=self.device,
            comm_buf=comm_buf,
            comm_window=comm_window,
            layer_weights=layer_weights,
            indexer_weights=indexer_weights,
            engram_weights=engram_weights,
        )
        self._zero_output = torch.zeros((num_tokens, HIDDEN), dtype=torch.bfloat16, device=self.device)
        self._zero_post = torch.zeros((num_tokens, HC_MULT), dtype=torch.float32, device=self.device)
        self._unit_mix = torch.eye(HC_MULT, dtype=torch.float32, device=self.device).repeat(num_tokens, 1, 1)

    def prepare(self, request: Any, restart: bool) -> None:
        self._runtime.prepare(request, restart)

    def expand_lookups(self, lookups: dict[int, torch.Tensor] | None) -> dict[int, torch.Tensor] | None:
        rows = self.num_tokens
        first_layer, second_layer = ENGRAM_LAYERS
        if lookups is None or first_layer not in lookups or lookups[first_layer].shape != (rows, ENGRAM_SHARD):
            return lookups
        local = torch.cat((lookups[first_layer], lookups[second_layer])).view(
            2 * rows, ENGRAM_LOCAL_HASH_COLS, ENGRAM_HEAD_DIM
        )
        full = self.ctx.all_gather_dim(local, dim=1).view(2 * rows, ENGRAM_WIDTH)
        return {first_layer: full[:rows], second_layer: full[rows:]}

    def _collect_runtime_bindings(self, model: Any):
        rows = self.num_tokens
        rope_0 = rope_2 = None
        swa_bindings = []
        long_bindings = {}
        c2_states = {}
        for layer_idx, layer in enumerate(model.layers):
            attn = layer.self_attn
            wait_for_kv_layer_from_connector(attn.v41_layer_name)
            decoded = decode_metadata(layer)
            if decoded is None:
                raise RuntimeError("Missing resident attention metadata")
            ctx, meta = decoded
            if layer_idx == 0:
                rope_0 = meta.rope(attn.rotary_emb.layername, rows)
            elif layer_idx == 2:
                rope_2 = meta.rope(attn.rotary_emb.layername, rows)
            swa_cache = attn.dsa_attn.swa_cache_layer.kv_cache
            swa_bindings.append((swa_cache, meta.swa.block_table, meta.swa.flat_slot_mapping))
            if layer_idx in self._long_layers:
                long_cache = ctx.no_compile_layers[attn.v41_impl.long_kv_source_prefix].kv_cache
                k_cache, k_scale = attn.indexer.k_cache.kv_cache
                index_cache = meta.indexer.cache
                long_bindings[layer_idx] = (
                    long_cache,
                    meta.attention.block_table,
                    meta.compressor.cache.flat_slot_mapping,
                    k_cache,
                    k_scale,
                    index_cache.block_table,
                    index_cache.flat_slot_mapping,
                )
                if layer_idx < _COMPRESSOR_SPLIT_LAYER:
                    comp_state = meta.compressor.state
                    if comp_state.c2_metadata_group_id is not None:
                        wait_metadata("COMPRESSOR", comp_state.c2_metadata_group_id)
                    c2_states[layer_idx] = (
                        comp_state.c2_ring_metadata,
                        attn.compressor.state_cache.kv_cache,
                        comp_state.c2_source_cos,
                        comp_state.c2_source_sin,
                    )
        if rope_0 is None or rope_2 is None:
            raise RuntimeError("Missing RoPE bindings for resident layers 0 and 2")
        return rope_0, rope_2, swa_bindings, long_bindings, c2_states

    def run(
        self,
        model: Any,
        initial: Any,
        positions: torch.Tensor,
        lookups: dict[int, torch.Tensor],
        decoder: Any,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        (initial_res, _, _), (initial_y, mixes), (initial_fp8, initial_sf) = initial
        rope_0, rope_2, swa_bindings, long_bindings, c2_states = self._collect_runtime_bindings(model)
        first_layer, second_layer = ENGRAM_LAYERS
        res, final_mix, aux = self._runtime.step(
            torch.npu.current_stream().npu_stream,
            positions=positions,
            initial_res=initial_res,
            initial_y=initial_y,
            initial_fp8=initial_fp8,
            initial_sf=initial_sf,
            mix_pre=mixes.pre,
            mix_post=mixes.post,
            mix_comb=mixes.comb,
            engram_lookups=(lookups[first_layer], lookups[second_layer]),
            rope_cos_0=rope_0[0],
            rope_sin_0=rope_0[1],
            rope_cos_2=rope_2[0],
            rope_sin_2=rope_2[1],
            swa_bindings=swa_bindings,
            long_bindings=long_bindings,
            c2_states=c2_states,
        )
        if decoder.defer_tail:
            # Verify already applied the final residual update. Use identity
            # mixing so the sharded BF16 head only collapses and normalizes it.
            # Return a placeholder buffer whose identity pins this capture record.
            decoder.pending_tail = DeferredTail(
                self._zero_output,
                res,
                self._zero_post,
                self._unit_mix,
                final_mix.contiguous(),
            )
            return torch.empty_like(self._zero_output), aux
        final = model.layers[LAYERS - 1].hc_collapse(res, final_mix)
        return model.norm(final), aux
