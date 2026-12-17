#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""Two-GMM split of the MoE MLP stage along the static/rotating expert boundary.

Why split HERE (post-dispatch, MLP entry) and not at the routing level:

Every dispatch implementation (MC2 ``npu_moe_distribute_dispatch``, AllToAll
``repeat_interleave`` reordering, AllGather ``npu_moe_init_routing``) delivers
tokens sorted by LOCAL expert id in ascending order, with ``group_list``
counting tokens per local expert. Local experts [0, S) are static and [S, E)
rotating, so the sorted rows split exactly once at

    n_s = sum(group_list[:S])          (count mode)
    n_s = group_list[S-1]              (cumsum mode)

- static segment: rows [0, n_s), group_list[:S], the layer's shrunk weights
- rotating segment: rows [n_s, T), rebased group_list, the slot views

Padding rows after the valid total land in the rotating segment and are
ignored exactly as the single-call kernel ignored them. Outputs concatenate
back into the original row layout, so dispatch/combine, EP ownership,
topk-weighted reduction (all applied by the combine stage from dispatch
metadata) stay untouched - no partial sums, no renormalize bookkeeping.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import torch

from vllm_ascend.quantization.quant_type import QuantType


def _with_slot_layer(inputs, ctx):
    """Quant hooks read the layer directly. Supply the same slot while preserving the EP map."""
    from .expert_offload_utils import ExpertWeightView
    from .weight_layout import _ROLE_SPECS

    if inputs.layer is None:
        return inputs
    tensors = {}
    for role, views in ctx.manager.slot_views.items():
        spec = _ROLE_SPECS[inputs.quant.quant_type, role]
        attr = next(key for key in spec.attrs if getattr(inputs.layer, key, None) is not None)
        tensors[attr] = views[ctx.slot_idx]
    view = ExpertWeightView(inputs.layer, tensors, preserve_expert_map=True)
    return replace(inputs, layer=view)


def _rows(tensor, start, end):
    if tensor is None:
        return None
    rows = tensor[start:end]
    # contiguous() can keep a nonzero offset, which some grouped operators ignore.
    if rows.storage_offset():
        return rows.clone(memory_format=torch.contiguous_format)
    return rows.contiguous()


def _merged_slice(mlp_compute_input, ctx, weights):
    """Prepare a merged input that requires an explicit row boundary."""
    gl = mlp_compute_input.group_list
    glt = mlp_compute_input.group_list_type
    x = mlp_compute_input.hidden_states
    total_rows = x.shape[0]
    off = getattr(ctx, "row_offset", 0) or 0
    own = getattr(ctx, "own_rows", None)

    if glt == 1:  # per-expert counts (local)
        n_total = int(gl.sum().item())
        full_gl = gl
    elif glt == 0:  # prefix sums; positions are GLOBAL when off > 0
        g_e = int(gl[-1].item())
        n_total = g_e - off
        full_gl = gl - off
        if own is not None and n_total > own:
            raise RuntimeError(f"[expert_rotation] own block mismatch: gl_end-off={n_total} own={own}")
    else:
        raise NotImplementedError(f"expert rotation does not support group_list_type={glt}")

    if n_total < 0 or n_total > total_rows:
        raise RuntimeError(f"[expert_rotation] invalid merged boundary n_total={n_total} (rows={total_rows})")

    def _slice(rows_lo: int, rows_hi: int, group_list: torch.Tensor, weights):
        return replace(
            mlp_compute_input,
            hidden_states=_rows(x, rows_lo, rows_hi),
            group_list=group_list.contiguous(),
            dynamic_scale=_rows(mlp_compute_input.dynamic_scale, rows_lo, rows_hi),
            topk_scales=_rows(mlp_compute_input.topk_scales, rows_lo, rows_hi),
            weights=weights,
            lora_context=None,
            expanded_row_idx=None,
            topk_ids=None,
        )

    return _slice(off, off + n_total, full_gl, weights), n_total


def _merged_gmm_apply(mlp_compute_input, ctx, apply_mlp: Callable):
    """Run the MLP stage as ONE GMM per weight matrix over all routed rows.

    Both the static D2D prefix and the rotating H2D suffix must be ready
    before the first read. The caller supplies the original EP dispatch order.
    """
    x = mlp_compute_input.hidden_states
    total_rows = x.shape[0]
    off = getattr(ctx, "row_offset", 0) or 0
    count_layout = (
        mlp_compute_input.group_list_type == 1
        and off == 0
        and getattr(ctx, "own_rows", None) is None
        and mlp_compute_input.lora_context is None
    )
    quant_type = mlp_compute_input.quant.quant_type
    use_dispatch_layout = count_layout and quant_type == QuantType.W4A8
    if count_layout and quant_type in (QuantType.W4A8MXFP, QuantType.W4A4MXFP):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX
        from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAll2AllV

        dispatcher = getattr(_EXTRA_CTX.moe_comm_method, "token_dispatcher", None)
        # AllToAllV allocates exactly sum(output_splits) routed rows. Keep
        # these rows and the device-side counts when exchanging the weights.
        use_dispatch_layout = type(dispatcher) is TokenDispatcherWithAll2AllV
    ctx.manager.wait_slot_ready(ctx)
    combined_weights = ctx.manager.build_rot_weights(mlp_compute_input.weights, ctx.slot_idx)
    if use_dispatch_layout:
        # The resident GMM consumes the full dispatch buffer and device-side counts.
        compute_input = replace(mlp_compute_input, weights=combined_weights)
    else:
        compute_input, n_total = _merged_slice(mlp_compute_input, ctx, combined_weights)
    out, evt = apply_mlp(_with_slot_layer(compute_input, ctx))
    ctx.manager.mark_slot_consumed(ctx)

    if use_dispatch_layout or (off == 0 and out.shape[0] == total_rows):
        return out, evt
    # global-layout mode: reassemble into a full-size buffer at the own offsets
    # FP4 dispatch can pack two activations per byte. Only the row count comes from dispatch.
    out_full = out.new_zeros((total_rows, *out.shape[1:]))
    out_full[off : off + n_total] = out
    return out_full, evt


def rotation_split_apply(mlp_compute_input, ctx, apply_mlp: Callable):
    """Run the MLP stage as static + rotating GMM calls.

    ``apply_mlp`` is ``MoECommMethod._apply_mlp`` (returns ``(output, event)``).
    ``ctx`` is the :class:`RotationCtx` stashed on ``_EXTRA_CTX``.
    """
    if ctx.manager.merged_gmm:
        return _merged_gmm_apply(mlp_compute_input, ctx, apply_mlp)
    S = ctx.num_static
    gl = mlp_compute_input.group_list
    glt = mlp_compute_input.group_list_type
    x = mlp_compute_input.hidden_states
    total_rows = x.shape[0]

    # MC2 global_bs mode: rows are sorted by GLOBAL expert id and this rank's
    # local block lives at row_offset; group_list positions are global. The
    # uniform (non-global) mode is row_offset=0.
    off = getattr(ctx, "row_offset", 0) or 0
    own = getattr(ctx, "own_rows", None)

    if glt == 1:  # per-expert counts (local)
        n_s = int(gl[:S].sum().item()) if S > 0 else 0
        n_rot = int(gl[S:].sum().item())
        static_gl = gl[:S]
        rot_gl = gl[S:]
    elif glt == 0:  # prefix sums; positions are GLOBAL when off > 0
        g_s = int(gl[S - 1].item()) if S > 0 else off
        g_e = int(gl[-1].item())
        n_s = g_s - off
        n_rot = g_e - g_s
        static_gl = gl[:S] - off
        rot_gl = gl[S:] - g_s
        if own is not None and (g_e - off) > own:
            raise RuntimeError(f"[expert_rotation] own block mismatch: gl_end-off={g_e - off} own={own}")
    else:
        raise NotImplementedError(f"expert rotation does not support group_list_type={glt}")

    if n_s < 0 or n_s > total_rows:
        raise RuntimeError(
            f"[expert_rotation] invalid split boundary n_s={n_s} (rows={total_rows}, S={S}); "
            "dispatch ordering assumption violated."
        )

    def _mlp_slice(rows_lo: int, rows_hi: int, group_list: torch.Tensor, weights=None):
        # Slices MUST be materialized contiguous: aclnn grouped-matmul variants
        # on this CANN build mishandle inputs whose storage_offset != 0 (they
        # read from the base pointer), which silently computes wrong rows. The
        # NZ-weight dim0 views are rejected outright (error 561103); fp8 x /
        # e8m0 scale offset views fail silently instead - same root cause.
        return replace(
            mlp_compute_input,
            hidden_states=_rows(x, rows_lo, rows_hi),
            group_list=group_list.contiguous(),
            dynamic_scale=_rows(mlp_compute_input.dynamic_scale, rows_lo, rows_hi),
            topk_scales=_rows(mlp_compute_input.topk_scales, rows_lo, rows_hi),
            weights=weights if weights is not None else mlp_compute_input.weights,
            # LoRA routing metadata does not survive the split; LoRA is rejected
            # at config time, drop the fields defensively.
            lora_context=None,
            expanded_row_idx=None,
            topk_ids=None,
        )

    out_s = None
    evt = None

    if n_s > 0:
        out_s, evt = apply_mlp(_mlp_slice(off, off + n_s, static_gl))
        if out_s.shape[0] != n_s:
            raise RuntimeError(f"[expert_rotation] static GMM returned {out_s.shape[0]} rows, expected {n_s}")

    out_r = None

    if n_rot > 0:
        ctx.manager.wait_slot_ready(ctx)
        rot_weights = ctx.manager.build_rot_weights(mlp_compute_input.weights, ctx.slot_idx)
        rotating = _mlp_slice(off + n_s, off + n_s + n_rot, rot_gl, weights=rot_weights)
        out_r, _ = apply_mlp(_with_slot_layer(rotating, ctx))
        if out_r.shape[0] != n_rot:
            raise RuntimeError(f"[expert_rotation] rotating GMM returned {out_r.shape[0]} rows, expected {n_rot}")

    ctx.manager.mark_slot_consumed(ctx)

    if off == 0 and out_s is not None and out_r is not None and out_s.shape[0] + out_r.shape[0] == total_rows:
        return torch.cat([out_s, out_r], dim=0), evt
    if off == 0 and out_s is not None and out_r is None and out_s.shape[0] == total_rows:
        return out_s, evt
    # global-layout mode: reassemble into a full-size buffer at the own offsets
    ref_t = out_s if out_s is not None else out_r
    if ref_t is not None:
        out = ref_t.new_zeros((total_rows, *ref_t.shape[1:]))
    elif mlp_compute_input.quant.quant_type == QuantType.W4A4MXFP:
        # The non-MegaMoE GLM simulation has transposed W2 [E, K/2, N].
        width = mlp_compute_input.weights.w2.shape[-1]
        out = torch.zeros((total_rows, width), dtype=torch.bfloat16, device=x.device)
    else:
        out = torch.zeros_like(x, dtype=torch.bfloat16)
    if out_s is not None:
        out[off : off + n_s] = out_s
    if out_r is not None:
        out[off + n_s : off + n_s + n_rot] = out_r
    return out, evt
