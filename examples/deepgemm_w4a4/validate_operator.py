# SPDX-License-Identifier: Apache-2.0
"""EP8 numerical gate: native FP4 candidate vs original CANN MegaMoE."""

import argparse
import json
import os
from types import SimpleNamespace

import deep_gemm
import torch
import torch.distributed as dist
import torch_npu

from vllm_ascend.ops.fused_moe.deepgemm_w4a4 import run_megamoe


def main():
    """Build matched FP4 inputs and compare staged EP execution with CANN."""
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--profile-shape", action="store_true")
    p.add_argument("--shared", action="store_true")
    p.set_defaults(w8a8=False)
    args = p.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    world = dist.get_world_size()
    group = dist.new_group(backend="hccl")
    mega_group = dist.new_group(backend="hccl")
    name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    mega_group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    torch.manual_seed(921 + rank)
    torch.npu.manual_seed(921 + rank)
    deep_gemm.set_mk_alignment_for_contiguous_layout(256)
    h, i, e, k = (6144, 2048, 256, 8) if args.profile_shape else (1024, 1024, 16, 2)
    g = e // world
    t = args.tokens

    def quant(x):
        dtype = torch.float8_e4m3fn if args.w8a8 else torch_npu.float4_e2m1fn_x2
        w, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=dtype, round_mode="round")
        return (w if args.w8a8 else w.view(torch.int8)), s.view(torch.uint8).reshape(
            *x.shape[:-1], x.shape[-1] // 32
        ).view(torch.int16)

    w1, s1 = quant(torch.randn(g, 2 * i, h, device="npu", dtype=torch.bfloat16) * 0.02)
    w2, s2 = quant(torch.randn(g, h, i, device="npu", dtype=torch.bfloat16) * 0.02)
    x = torch.randn(t, h, device="npu", dtype=torch.bfloat16)
    scores, ids = torch.randn(t, e, device="npu").topk(k, dim=-1)
    ids = ids.int()
    probs = scores.softmax(dim=-1).float() * 2.5
    shared_kwargs = {}
    if args.shared:
        sw1, ss1 = torch_npu.npu_dynamic_mx_quant(
            torch.randn(2 * i, h, device="npu", dtype=torch.bfloat16) * 0.02, dst_type=torch.float8_e4m3fn
        )
        sw2, ss2 = torch_npu.npu_dynamic_mx_quant(
            torch.randn(h, i, device="npu", dtype=torch.bfloat16) * 0.02, dst_type=torch.float8_e4m3fn
        )
        shared_kwargs = dict(
            shared_l1_weights=[sw1],
            shared_l2_weights=[sw2],
            shared_l1_weights_sf=[ss1.view(torch.float8_e8m0fnu)],
            shared_l2_weights_sf=[ss2.view(torch.float8_e8m0fnu)],
            shared_expert_quant_out_dtype=24,
            shared_weight1_type=24,
            shared_weight2_type=24,
        )

    from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

    if args.w8a8:
        cw1 = list(w1.unbind())
        cw2 = list(w2.unbind())
    else:
        cw1 = [torch_npu.npu_format_cast(v.view(torch.uint8).clone(), 29) for v in w1]
        cw2 = [
            torch_npu.npu_format_cast(
                v.view(torch.uint8).clone(),
                29,
                customize_dtype=torch.float8_e4m3fn,
                input_dtype=torch_npu.float4_e2m1fn_x2,
            )
            for v in w2
        ]
    cs1 = [s.view(torch.uint8).reshape(2 * i, h // 64, 2).view(torch.float8_e8m0fnu) for s in s1]
    cs2 = [s.view(torch.uint8).reshape(h, i // 64, 2).view(torch.float8_e8m0fnu) for s in s2]
    buffer = get_symm_buffer_for_mega_moe(
        mega_group,
        e,
        max(16, t),
        k,
        hidden=h,
        intermediate_hidden=i,
        dispatch_quant_mode=4,
        dispatch_quant_out_dtype=24 if args.w8a8 else 296,
    )
    print(f"RANK {rank} ready", flush=True)
    layer = SimpleNamespace(
        deepgemm_w4a4_w13_weight=w1,
        deepgemm_w4a4_w13_scale=s1,
        deepgemm_w4a4_w2_weight=w2,
        deepgemm_w4a4_w2_scale=s2,
        ascend_megamoe_fold_scale=1.0,
    )
    payload = SimpleNamespace(shared_w1=None)
    if args.shared:
        payload = SimpleNamespace(shared_w1=[sw1], shared_w2=[sw2], shared_w1_scale=[ss1], shared_w2_scale=[ss2])
    inp = SimpleNamespace(
        layer=layer,
        activation="silu",
        routing=SimpleNamespace(apply_router_weight_on_input=False),
        hidden_states=x,
        topk_ids=ids,
        topk_weights=probs,
    )
    dispatcher = SimpleNamespace(
        ep_world_size=world, ep_rank_id=rank, moe_all_to_all_group_name=name, max_num_tokens_per_rank=max(16, t)
    )
    actual, counts = run_megamoe(dispatcher, inp, payload)
    torch.npu.synchronize()
    print(f"RANK {rank} candidate_done", flush=True)
    reference, ref_counts = mega_moe(
        x,
        ids,
        probs,
        cw1,
        cw2,
        buffer,
        l1_weights_sf=cs1,
        l2_weights_sf=cs2,
        weight1_type=24 if args.w8a8 else 296,
        weight2_type=24 if args.w8a8 else 296,
        **shared_kwargs,
    )
    torch.npu.synchronize()
    a, b = actual.float(), reference.float()
    metric = dict(
        rank=rank,
        tokens=t,
        h=h,
        i=i,
        experts=e,
        ep=world,
        checkpoint_quant="w8a8" if args.w8a8 else "w4a4",
        shared=args.shared,
        nrmse=((a - b).square().mean() / b.square().mean().clamp_min(1e-30)).sqrt().item(),
        max_abs=(a - b).abs().max().item(),
        cosine=torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
        finite=bool(torch.isfinite(a).all().item()),
        count_equal=bool((counts.flatten() == ref_counts.flatten()).all().item()),
    )
    reports = [None] * world
    dist.all_gather_object(reports, metric)
    if rank == 0:
        print("EP_RESULT=" + json.dumps(reports), flush=True)
    assert metric["finite"] and metric["nrmse"] < 0.01 and metric["count_equal"], metric
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
