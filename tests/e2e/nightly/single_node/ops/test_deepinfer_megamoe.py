# SPDX-License-Identifier: Apache-2.0
"""Fused W8A8 MegaMoE correctness and paired latency against CANN."""

import argparse
import importlib.util
import json
import os
import statistics
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
import torch_npu
from cann_ops_transformer.ops import get_symm_buffer_for_mega_moe, mega_moe

from vllm_ascend.third_party.deepgemm import load_deepgemm_for_megamoe


def main():
    """Run paired accuracy and latency checks for fused W8A8 MegaMoE vs CANN."""
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--real-shape", action="store_true")
    p.add_argument("--shared", action="store_true")
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--low-latency", choices=["auto", "true", "false"], default="auto")
    p.add_argument("--threshold", type=float, default=0.01)
    p.add_argument("--capacity", type=int, default=0)
    p.add_argument("--pattern", choices=["random", "zero", "hot"], default="random")
    p.add_argument("--empty-rank", type=int, default=-1, help="Keep one EP rank participating with zero local tokens")
    p.add_argument("--cache-only", action="store_true", help="Fail on a missing packaged MegaMoE kernel")
    p.add_argument(
        "--adapter",
        default=str(Path(__file__).resolve().parents[5] / "vllm_ascend/ops/fused_moe/deepinfer_megamoe.py"),
        help="Adapter path for the integration gate",
    )
    a = p.parse_args()
    if a.tokens <= 0:
        p.error("--tokens must be positive; use --empty-rank for a zero-token participant")
    if a.adapter and a.low_latency != "auto":
        p.error('Use --adapter "" to test an explicit kernel low-latency override')
    deep_gemm = load_deepgemm_for_megamoe()
    if a.cache_only:
        deep_gemm._C.set_mega_moe_cache_only(True)
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("hccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if not -1 <= a.empty_rank < world:
        p.error("--empty-rank must be -1 or a valid EP rank")
    local_tokens = 0 if rank == a.empty_rank else a.tokens
    fused_group = dist.new_group(backend="hccl")
    cann_group = dist.new_group(backend="hccl")
    for group in [fused_group, cann_group]:
        group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    torch.manual_seed(2917 + rank)
    torch.npu.manual_seed(2917 + rank)
    h, i, e, k = (6144, 2048, 256, 8) if a.real_shape else (1024, 1024, max(16, world), 2)
    g = e // world

    def quant(x):
        q, sf = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn, round_mode="rint")
        return q, sf.contiguous().view(torch.uint8).reshape(*x.shape[:-1], -1).view(torch.int16)

    def random_weights(shape):
        return quant(torch.randn(shape, device="npu", dtype=torch.bfloat16) * 0.02)

    w1, s1 = random_weights((g, 2 * i, h))
    w2, s2 = random_weights((g, h, i))
    fw1, fw2 = deep_gemm.transform_weights_for_mega_moe((w1, s1), (w2, s2))
    shared_kwargs = {}
    fsw1 = fsw2 = None
    if a.shared:
        sw1, ss1 = random_weights((2 * i, h))
        sw2, ss2 = random_weights((h, i))
        fsw1, fsw2 = deep_gemm.transform_weights_for_mega_moe((sw1, ss1), (sw2, ss2))
        shared_kwargs = dict(
            shared_l1_weights=[sw1],
            shared_l2_weights=[sw2],
            shared_l1_weights_sf=[ss1.view(torch.uint8).reshape(2 * i, h // 64, 2).view(torch.float8_e8m0fnu)],
            shared_l2_weights_sf=[ss2.view(torch.uint8).reshape(h, i // 64, 2).view(torch.float8_e8m0fnu)],
            shared_expert_quant_out_dtype=24,
            shared_weight1_type=24,
            shared_weight2_type=24,
        )
    cann_w1, cann_w2 = list(w1.unbind()), list(w2.unbind())
    cann_s1 = [s.view(torch.uint8).reshape(2 * i, h // 64, 2).view(torch.float8_e8m0fnu) for s in s1]
    cann_s2 = [s.view(torch.uint8).reshape(h, i // 64, 2).view(torch.float8_e8m0fnu) for s in s2]
    capacity = max(16, a.tokens, a.capacity)
    fused_buffer = deep_gemm.SymmBuffer(
        fused_group, e, capacity, k, h, i, num_shared_experts=int(a.shared), mma_type="fp8xfp8"
    )
    cann_buffer = get_symm_buffer_for_mega_moe(
        cann_group, e, capacity, k, hidden=h, intermediate_hidden=i, dispatch_quant_mode=4, dispatch_quant_out_dtype=24
    )
    y = torch.empty((local_tokens, h), device="npu", dtype=torch.bfloat16)
    stats = torch.zeros(g, device="npu", dtype=torch.int32)
    low_latency = {"auto": None, "true": True, "false": False}[a.low_latency]
    adapter: Any = None
    if a.adapter:
        spec = importlib.util.spec_from_file_location("fused_adapter", a.adapter)
        assert spec is not None and spec.loader is not None
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        adapter.get_mc2_group = lambda: SimpleNamespace(device_group=fused_group)
        layer = SimpleNamespace(
            w13_weight=torch.nn.Parameter(w1, requires_grad=False),
            w2_weight=torch.nn.Parameter(w2, requires_grad=False),
            w13_weight_scale=torch.nn.Parameter(s1.view(torch.uint8), requires_grad=False),
            w2_weight_scale=torch.nn.Parameter(s2.view(torch.uint8), requires_grad=False),
        )
        adapter.prepare_weights(layer)
        dispatcher = SimpleNamespace(
            max_num_tokens_per_rank=capacity,
            ep_world_size=world,
            deepinfer_symm_buffer=fused_buffer,
            deepinfer_buffer_shape=(e, capacity, k, h, i, int(a.shared)),
        )
        weights = SimpleNamespace(
            shared_w1=[sw1] if a.shared else None,
            shared_w2=[sw2] if a.shared else None,
            shared_w1_scale=[ss1] if a.shared else None,
            shared_w2_scale=[ss2] if a.shared else None,
        )

    def fused(with_stats=False):
        if a.adapter:
            inp = SimpleNamespace(
                layer=layer,
                hidden_states=x,
                topk_ids=ids,
                topk_weights=probs,
                activation="silu",
                routing=SimpleNamespace(apply_router_weight_on_input=False),
            )
            output, counts = adapter.run_megamoe(dispatcher, inp, weights)
            if with_stats:
                stats.copy_(counts)
            return output
        q, sf = quant(x)
        fused_buffer.x[:local_tokens].copy_(q)
        fused_buffer.x_sf[:local_tokens].copy_(sf)
        fused_buffer.topk_idx[:local_tokens].copy_(ids)
        fused_buffer.topk_weights[:local_tokens].copy_(probs)
        if with_stats:
            stats.zero_()
        deep_gemm.fp8_fp4_mega_moe(
            y,
            fw1,
            fw2,
            fused_buffer,
            shared_l1_weights=fsw1,
            shared_l2_weights=fsw2,
            cumulative_local_expert_recv_stats=stats if with_stats else None,
            cann_compatible=True,
            low_latency=low_latency,
        )
        return y

    def cann():
        # CANN requires a positive local batch. A zero-contribution dummy token
        # lets it remain a reference for DeepGEMM's empty-rank collective path.
        ref_x, ref_ids, ref_probs = x, ids32, probs
        if not local_tokens:
            ref_x = torch.zeros((1, h), device="npu", dtype=torch.bfloat16)
            ref_ids = torch.arange(k, device="npu", dtype=torch.int32).unsqueeze(0)
            ref_probs = torch.zeros((1, k), device="npu", dtype=torch.float32)
        output, counts = mega_moe(
            ref_x,
            ref_ids,
            ref_probs,
            cann_w1,
            cann_w2,
            cann_buffer,
            l1_weights_sf=cann_s1,
            l2_weights_sf=cann_s2,
            weight1_type=24,
            weight2_type=24,
            **shared_kwargs,
        )
        if a.empty_rank >= 0:
            dummy_counts = (torch.arange(rank * g, (rank + 1) * g, device="npu") < k).to(counts.dtype)
            counts = counts - dummy_counts.reshape_as(counts)
        return output[:local_tokens], counts

    print(f"RANK {rank} ready, DeepGEMM={deep_gemm.__file__}", flush=True)
    results = []
    for seed in range(3):
        torch.npu.manual_seed(3181 + rank + seed * 100)
        x = torch.randn((local_tokens, h), device="npu", dtype=torch.bfloat16)
        scores, ids = torch.randn((local_tokens, e), device="npu").topk(k, dim=-1)
        ids32 = ids.to(torch.int32)
        probs = scores.softmax(-1).float() * 2.5
        if a.pattern == "zero":
            x.zero_()
        elif a.pattern == "hot":
            ids = torch.arange(k, device="npu").expand(local_tokens, -1).contiguous()
            ids32 = ids.to(torch.int32)
        actual = fused(with_stats=True).clone()
        torch.npu.synchronize()
        reference, counts = cann()
        torch.npu.synchronize()
        aa, bb = actual.float(), reference.float()
        metric = dict(
            rank=rank,
            seed=seed,
            finite=bool(aa.isfinite().all().item()),
            nrmse=((aa - bb).square().mean() / bb.square().mean().clamp_min(1e-30)).sqrt().item()
            if aa.numel()
            else 0.0,
            max_abs=(aa - bb).abs().max().item() if aa.numel() else 0.0,
            cosine=torch.nn.functional.cosine_similarity(aa.flatten(), bb.flatten(), dim=0).item()
            if aa.numel()
            else 1.0,
            count_equal=bool((stats.flatten() == counts.flatten()).all().item()),
        )
        gathered: list[Any] = [None] * world
        dist.all_gather_object(gathered, metric)
        results.append(gathered)
        if rank == 0:
            print("FUSED_ACCURACY=" + json.dumps(gathered), flush=True)
        assert all(m["finite"] and m["nrmse"] < a.threshold and m["count_equal"] for m in gathered), gathered

    def latency(fn):
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        dist.barrier()
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(a.repeats):
            fn()
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end) / a.repeats
        ts = torch.tensor([elapsed], device="npu", dtype=torch.float32)
        dist.all_reduce(ts, op=dist.ReduceOp.MAX)
        return ts.item()

    timings: dict[str, list[float]] = {"cann": [], "deepinfer_fused": []}
    for iteration in range(3):
        order = [("cann", cann), ("deepinfer_fused", fused)]
        if iteration % 2:
            order.reverse()
        for name, fn in order:
            timings[name].append(latency(fn))
    report = dict(
        shape=dict(
            tokens=a.tokens,
            h=h,
            i=i,
            experts=e,
            topk=k,
            ep=world,
            shared=a.shared,
            capacity=capacity,
            pattern=a.pattern,
            empty_rank=a.empty_rank,
        ),
        adapter=bool(a.adapter),
        cache_only=a.cache_only,
        reference_padded=a.empty_rank >= 0,
        low_latency=a.low_latency,
        timings_ms=timings,
        median_ms={name: statistics.median(values) for name, values in timings.items()},
        accuracy=results,
    )
    report["speedup"] = report["median_ms"]["cann"] / report["median_ms"]["deepinfer_fused"]
    if rank == 0:
        print("FUSED_RESULT=" + json.dumps(report), flush=True)
    dist.barrier()
    fused_buffer.destroy()
    dist.destroy_process_group(cann_group)
    dist.destroy_process_group(fused_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
