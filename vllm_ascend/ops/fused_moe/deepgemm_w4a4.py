# SPDX-License-Identifier: Apache-2.0
"""Experimental MXFP MoE: CANN communication + DeepGEMM grouped GEMMs.

Not the upstream fused A8W4 MegaMoE. Dispatch/GMM1 uses MXFP4.
CANN MegaMoE's W4A4 path uses MXFP8 after SwiGLU for GMM2 (see
arch35_92/common/mega_moe_types.h::QuantConfig::ActivationQuantOutType).
"""

import deep_gemm
import torch
import torch_npu

ALIGNMENT = 256
DISPATCH_CHUNK_TOKENS = 256


def as_scale(scale):
    return scale.contiguous().view(torch.uint8).reshape(scale.shape[0], -1).view(torch.int16)


def expert_mlp(x, scale, counts, w1, s1, w2, s2, gmm1_bf16=True):
    """Pack dispatch rows on-device; no CPU count extraction in the hot path."""
    groups = counts.numel()
    counts = counts.to(torch.int32)
    ends = counts.cumsum(0).to(torch.int32)
    aligned = ((counts + ALIGNMENT - 1) // ALIGNMENT) * ALIGNMENT
    padded_starts = aligned.cumsum(0).to(torch.int32) - aligned
    padded_ends = padded_starts + counts
    row = torch.arange(x.shape[0], dtype=torch.int32, device=x.device)
    group = torch.searchsorted(ends, row, right=True).clamp_max(groups - 1).long()
    destination = (row + (padded_starts - (ends - counts))[group]).long()
    capacity = (x.shape[0] + groups * (ALIGNMENT - 1) + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
    xp = torch.empty((capacity, x.shape[1]), device=x.device, dtype=w1.dtype)
    xs = as_scale(scale)
    sp = torch.empty((capacity, xs.shape[1]), device=x.device, dtype=torch.int16)
    xp.view(torch.uint8).index_copy_(0, destination, x.view(torch.uint8))
    sp.index_copy_(0, destination, xs)
    y = torch.empty((capacity, w1.shape[1]), device=x.device, dtype=torch.bfloat16 if gmm1_bf16 else torch.float32)
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
        (xp, sp),
        (w1, s1),
        y,
        padded_ends,
        recipe=(1, 1, 32),
        use_psum_layout=True,
        expected_m_for_psum_layout=max(1, x.shape[0] // groups),
    )
    intermediate = w1.shape[1] // 2
    # Preserve CANN MegaMoE's internal A4W4 -> SwiGLU -> A8W4 stages.
    activated = (torch.nn.functional.silu(y[:, :intermediate].float()) * y[:, intermediate:].float()).bfloat16()
    q, sf = torch_npu.npu_dynamic_mx_quant(activated, dst_type=torch.float8_e4m3fn, round_mode="rint")
    out = torch.empty((capacity, w2.shape[1]), device=x.device, dtype=torch.bfloat16)
    deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
        (q, as_scale(sf)),
        (w2, s2),
        out,
        padded_ends,
        recipe=(1, 1, 32),
        use_psum_layout=True,
        expected_m_for_psum_layout=max(1, x.shape[0] // groups),
    )
    return out.index_select(0, destination)


def shared_mlp(x, w1, s1, w2, s2):
    q, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, round_mode="rint")
    y = torch.empty((x.shape[0], w1.shape[0]), device=x.device, dtype=torch.bfloat16)
    deep_gemm.fp8_fp4_gemm_nt((q, as_scale(s)), (w1, as_scale(s1)), y, recipe=(1, 1, 32))
    i = y.shape[1] // 2
    act = (torch.nn.functional.silu(y[:, :i].float()) * y[:, i:].float()).bfloat16()
    q, s = torch_npu.npu_dynamic_mx_quant(act, dst_type=torch.float8_e4m3fn, round_mode="rint")
    out = torch.empty_like(x)
    deep_gemm.fp8_fp4_gemm_nt((q, as_scale(s)), (w2, as_scale(s2)), out, recipe=(1, 1, 32))
    return out


def prepare_weights(layer):
    """Keep original ND storage; avoid allocating unused CANN NZ duplicates."""
    if hasattr(layer, "deepgemm_w4a4_w13_weight"):
        raise ValueError("deepgemm_w4a4 does not support runtime weight reload; restart the service")
    pairs = []
    for prefix in ("w13", "w2"):
        weight = getattr(layer, prefix + "_weight").data
        scale = getattr(layer, prefix + "_weight_scale").data
        if weight.dtype not in (torch.uint8, torch.int8) or weight.ndim != 3:
            raise ValueError("deepgemm_w4a4 requires three-dimensional packed MXFP4 routed weights")
        if weight.shape[-1] * 2 % 64 or scale.numel() != weight.numel() // 16:
            raise ValueError("deepgemm_w4a4 requires paired MX scales and a reduction dimension divisible by 64")
        pairs.append((prefix, weight, scale))
    for prefix, weight, scale in pairs:
        stored = weight.view(torch.int8)
        setattr(layer, "deepgemm_w4a4_" + prefix + "_weight", stored)
        setattr(
            layer,
            "deepgemm_w4a4_" + prefix + "_scale",
            scale.contiguous().view(torch.uint8).reshape(*weight.shape[:2], -1).view(torch.int16),
        )
        setattr(layer, "cann_mega_moe_" + prefix + "_weight_list", list(weight.unbind()))
        setattr(
            layer, "cann_mega_moe_" + prefix + "_weight_scale_list", list(scale.view(torch.float8_e8m0fnu).unbind())
        )


def run_megamoe(dispatcher, inp, weights):
    """Replace a MegaMoE call, including dispatch, experts, combine and shared."""
    layer = inp.layer
    if inp.hidden_states.shape[0] == 0:
        raise ValueError("DeepGEMM W4A4 staged MegaMoE requires nonempty, uniform PCP inputs")
    if getattr(inp, "dynamic_eplb", False):
        raise ValueError("DeepGEMM W4A4 staged MegaMoE does not support dynamic EPLB")
    activation = getattr(inp.activation, "value", inp.activation)
    if activation != "silu" or inp.routing.apply_router_weight_on_input:
        raise ValueError("DeepGEMM W4A4 staged MegaMoE currently requires standard SwiGLU and output router weighting")
    if inp.hidden_states.dtype != torch.bfloat16:
        raise ValueError("DeepGEMM W4A4 staged MegaMoE requires BF16 input")
    if not hasattr(layer, "deepgemm_w4a4_w13_weight"):
        raise ValueError("deepgemm_w4a4 requires prepared W4A4 MXFP4 routed weights")
    if inp.hidden_states.shape[0] > dispatcher.max_num_tokens_per_rank:
        raise ValueError("deepgemm_w4a4 input exceeds the configured per-rank token capacity")
    if getattr(inp.routing, "global_redundant_expert_num", 0):
        raise ValueError("deepgemm_w4a4 does not support redundant experts")
    shared = getattr(weights, "shared_w1", None) is not None
    if shared:
        for name in ("shared_w1", "shared_w2"):
            values = getattr(weights, name)
            if not isinstance(values, list) or len(values) != 1:
                raise ValueError("deepgemm_w4a4 requires one merged MXFP8 shared-expert tensor")
            if values[0].dtype != torch.float8_e4m3fn or values[0].ndim != 2:
                raise ValueError("deepgemm_w4a4 requires two-dimensional MXFP8 shared-expert weights")
    deep_gemm.set_mk_alignment_for_contiguous_layout(ALIGNMENT)
    w1, s1 = layer.deepgemm_w4a4_w13_weight, layer.deepgemm_w4a4_w13_scale
    w2, s2 = layer.deepgemm_w4a4_w2_weight, layer.deepgemm_w4a4_w2_scale
    quant_dtype = torch_npu.float4_e2m1fn_x2
    ids = inp.topk_ids.to(torch.int32)
    probs = inp.topk_weights.to(torch.float32)
    if shared:
        probs = probs * getattr(layer, "ascend_megamoe_fold_scale", 1.0)
    outputs = []
    token_counts = None
    # Use the validated 256-token window with HCCL_BUFFSIZE=1200. The API
    # allows 512; requalify that window on idle hardware before increasing it.
    # PCP ranks have equal token counts, including padding.
    for start in range(0, inp.hidden_states.shape[0], DISPATCH_CHUNK_TOKENS):
        x = inp.hidden_states[start : start + DISPATCH_CHUNK_TOKENS]
        cid = ids[start : start + DISPATCH_CHUNK_TOKENS]
        cprob = probs[start : start + DISPATCH_CHUNK_TOKENS]
        expanded, scale, assist, counts, ep_counts, _, expanded_scales = torch_npu.npu_moe_distribute_dispatch_v2(
            x=x,
            expert_ids=cid,
            expert_shard_type=0,
            shared_expert_rank_num=0,
            moe_expert_num=w1.shape[0] * dispatcher.ep_world_size,
            global_bs=0,
            expert_token_nums_type=1,
            scales=None,
            quant_mode=4,
            group_ep=dispatcher.moe_all_to_all_group_name,
            ep_world_size=dispatcher.ep_world_size,
            ep_rank_id=dispatcher.ep_rank_id,
            comm_alg="",
            tp_world_size=1,
            tp_rank_id=0,
            y_dtype=quant_dtype,
            expert_scales=cprob,
        )[:7]
        out = expert_mlp(expanded, scale, counts, w1, s1, w2, s2)
        output = torch_npu.npu_moe_distribute_combine_v2(
            expand_x=out,
            expert_ids=cid,
            expert_scales=cprob,
            expert_shard_type=0,
            shared_expert_rank_num=0,
            moe_expert_num=w1.shape[0] * dispatcher.ep_world_size,
            global_bs=0,
            ep_send_counts=ep_counts,
            group_ep=dispatcher.moe_all_to_all_group_name,
            ep_world_size=dispatcher.ep_world_size,
            ep_rank_id=dispatcher.ep_rank_id,
            expand_scales=expanded_scales,
            comm_quant_mode=0,
            comm_alg="",
            assist_info_for_combine=assist,
        )
        outputs.append(output)
        token_counts = counts if token_counts is None else token_counts + counts
    output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
    if shared:
        output = output + shared_mlp(
            inp.hidden_states,
            weights.shared_w1[0],
            weights.shared_w1_scale[0],
            weights.shared_w2[0],
            weights.shared_w2_scale[0],
        )
    return output, token_counts
