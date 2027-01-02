# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional routed-only 28-Cube MegaMoE. Existing TP slicing and shared path stay outside."""

import torch


def bind(layer, config):
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_ep_group

    cfg = get_current_vllm_config()
    transfer = cfg.kv_transfer_config
    if (
        cfg.parallel_config.tensor_parallel_size != 2
        or cfg.parallel_config.data_parallel_size != 4
        or cfg.scheduler_config.max_num_batched_tokens != 300
    ):
        raise ValueError("Expected TP2 DP4 with a 300 token budget")
    if (
        config is None
        or not transfer
        or not transfer.is_kv_consumer
        or transfer.is_kv_producer
        or cfg.parallel_config.enable_eplb
        or cfg.parallel_config.use_ubatching
        or getattr(cfg.parallel_config, "expert_placement_strategy", "linear") != "linear"
        or cfg.lora_config
        or getattr(layer, "apply_router_weight_on_input", False)
        or getattr(config.activation, "value", config.activation) != "silu"
        or config.num_experts != config.num_logical_experts
        or config.ep_size <= 1
        or config.experts_per_token >= 32
        or config.swiglu_limit
    ):
        return None
    group = get_ep_group()
    e, n, k = layer.w13_weight.shape
    h, i = k * 2, n // 2
    if (
        h % 512
        or i % 256
        or i < 512
        or e * group.world_size != config.num_experts
        or layer.w2_weight.shape != (e, h, i // 2)
        or layer.w2_weight_scale.shape != (e, h, i // 32)
        or layer.w13_weight_scale.shape != (e, n, h // 32)
        or any(
            t.element_size() != 1
            for t in (layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale)
        )
    ):
        return None
    if not hasattr(group, "_decode_buffer_pools"):
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        probe = torch.zeros((1, h), dtype=torch.bfloat16, device=layer.w13_weight.device)
        received = probe.new_empty((tp.world_size, h))
        torch.distributed.all_gather_into_tensor(received, probe, group=tp.device_group)
        torch.npu.synchronize()
        print("TP initialized before MegaMoE", group.rank_in_group, flush=True)
    import decode_gemm as dg

    key = (config.num_experts, h, i, config.experts_per_token, cfg.scheduler_config.max_num_batched_tokens)
    pools = getattr(group, "_decode_buffer_pools", None)
    if pools is None:
        counts = [None] * group.world_size
        torch.distributed.all_gather_object(counts, dg._C.get_num_sms(), group=group.cpu_group)
        if any(c != 28 for c in counts):
            raise RuntimeError(f"28-Cube build requires a uniform EP group: {counts}")
        pools = group._decode_buffer_pools = {}

    def raw(w, s):
        return w.data.contiguous().view(torch.int8), s.data.contiguous().view(torch.int16)

    p1, p2 = dg.transform_weights_for_mega_moe(
        raw(layer.w13_weight, layer.w13_weight_scale), raw(layer.w2_weight, layer.w2_weight_scale)
    )
    if key not in pools:
        buf = dg.SymmBuffer(group.device_group, config.num_experts, key[-1], config.experts_per_token, h, i, 0)
        old = dg._C.get_dry_run()
        try:
            dg._C.set_dry_run(True)
            dg.fp8_fp4_mega_moe(
                torch.empty((0, h), dtype=torch.bfloat16, device=p1[0].device), p1, p2, buf, low_latency=True
            )
        finally:
            dg._C.set_dry_run(old)
        torch.npu.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        pools[key] = buf
        print("ROUTED28 ready", key, group.rank_in_group, buf.num_bytes, flush=True)
    layer.w13_weight.data, layer.w13_weight_scale.data = p1
    layer.w2_weight.data, layer.w2_weight_scale.data = p2
    return pools[key]


def run(layer, x, weights, ids):
    import decode_gemm as dg

    from vllm_ascend.ops.fused_moe.moe_comm_method import FusedExpertsResult
    from vllm_ascend.ops.fused_moe.moe_mlp import maybe_record_event

    buf = layer._decode_buffer
    n = x.size(0)
    if n > buf.num_max_tokens_per_rank or x.dtype != torch.bfloat16 or x.ndim != 2 or ids.shape != (n, buf.num_topk):
        raise ValueError(f"unsupported routed28 input {x.shape} {x.dtype} {ids.shape}")
    evt = maybe_record_event()
    if n:
        from decode_mx_buffer import project

        project(x, buf)
        if ids.data_ptr() != buf.topk_idx.data_ptr():
            buf.topk_idx[:n].copy_(ids)
        if layer.ascend_mc2_mask is not None:
            buf.topk_idx[:n].masked_fill_(~layer.ascend_mc2_mask[:n].view(n, 1), -1)
        if weights.data_ptr() != buf.topk_weights.data_ptr():
            buf.topk_weights[:n].copy_(weights)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    dg.fp8_fp4_mega_moe(
        out, (layer.w13_weight, layer.w13_weight_scale), (layer.w2_weight, layer.w2_weight_scale), buf, low_latency=True
    )
    return FusedExpertsResult(routed_out=out, before_dispatch_evt=evt, before_combine_evt=maybe_record_event())
