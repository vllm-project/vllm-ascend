# SPDX-License-Identifier: Apache-2.0
"""A3 TP4/16 regression: the fused o_proj follows an in-place weight update.

Launch with ``timeout --kill-after=30s 600s torchrun --standalone
--nproc_per_node=4 -m pytest --noconftest -q <this file>``; repeat with 16
ranks. The external deadline also bounds SHMEM polling, which HCCL cannot
time out.
"""

import json
import math
import os
from datetime import timedelta
from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
pytestmark = pytest.mark.skipif(WORLD_SIZE not in (4, 16), reason="requires isolated A3 TP4 or TP16")

N, K = 256, 64
DIST_TIMEOUT = timedelta(seconds=300)


@pytest.fixture(scope="module")
def runtime():
    torch_npu = pytest.importorskip("torch_npu")
    if find_spec("tilelang") is None:
        pytest.skip("requires TileLang")
    if int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != WORLD_SIZE:
        pytest.skip("requires all ranks on one A3 host")
    if torch_npu.npu.device_count() < WORLD_SIZE:
        pytest.skip(f"requires {WORLD_SIZE} visible NPU devices")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch_npu.npu.set_device(local_rank)
    shmem = pytest.importorskip("shmem")
    shmem.aclshmem_info_get_version()
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        init_distributed_environment,
        init_model_parallel_group,
    )

    from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc
    from vllm_ascend.distributed.device_communicators.o_proj_shmem import (
        _alloc_symmetric,
        _Bucket,
        _release_shmem,
        init_o_proj_shmem_runtime,
    )

    if device_type_from_runtime_soc(torch_npu.npu.get_soc_version()) != AscendDeviceType.A3:
        pytest.skip("requires Ascend A3 / 910C")

    device = torch.device(f"npu:{local_rank}")
    group = None
    runtime_initialized = False
    ptrs = []
    try:
        init_distributed_environment(
            world_size=WORLD_SIZE,
            rank=rank,
            local_rank=local_rank,
            distributed_init_method="env://",
            backend="hccl",
            timeout=DIST_TIMEOUT,
        )
        group = init_model_parallel_group(
            [list(range(WORLD_SIZE))],
            local_rank=local_rank,
            backend="hccl",
            group_name="o_proj_shmem_weight_refresh",
            use_device_communicator=False,
        )
        init_o_proj_shmem_runtime(device, group, 32)
        runtime_initialized = True
        from vllm_ascend.ops.tilelang.matmul_allreduce_w8a8 import build_fusion

        cube_cores = int(torch.npu.get_device_properties(device).cube_core_num)
        buckets = []
        for tokens in (16, 32):
            plan, kernel = build_fusion(tokens, N, K, WORLD_SIZE, cube_cores)
            inbox = _alloc_symmetric(plan.inbox_shape, torch.bfloat16, 2, device, ptrs)
            flags = _alloc_symmetric(plan.flags_shape, torch.int32, 4, device, ptrs)
            flags.zero_()
            buckets.append(
                _Bucket(
                    plan,
                    kernel,
                    inbox,
                    flags,
                    torch.empty(plan.partials_shape, dtype=torch.int32, device=device),
                    torch.empty(plan.out_shape, dtype=torch.bfloat16, device=device),
                    torch.empty((tokens, K), dtype=torch.int8, device=device),
                )
            )
        torch.npu.synchronize()
        dist.barrier(group=group.cpu_group)
        yield SimpleNamespace(rank=rank, group=group, buckets=buckets, device=device)
    finally:
        try:
            if runtime_initialized:
                _release_shmem(ptrs)
        finally:
            if group is not None:
                group.destroy()
            destroy_distributed_environment()


def _packed_reference(weight):
    """CPU copy of the kernel's zN packing, used to check the packed tensor."""
    weight_nk = weight.t().contiguous()
    return weight_nk.view(N // 256, 256, K // 32, 32).permute(0, 2, 1, 3).contiguous().view(-1)


def _run_fused(runtime, bucket, op, aq):
    bucket.aq.copy_(aq)
    bucket.kernel(
        bucket.aq,
        op.weight,
        op.deq_scale,
        op.quant_bias,
        bucket.out,
        bucket.partials,
        bucket.inbox,
        bucket.flags,
        runtime.rank,
    )
    torch.npu.synchronize()
    outputs = [torch.empty_like(bucket.out) for _ in range(WORLD_SIZE)]
    dist.all_gather(outputs, bucket.out, group=runtime.group.device_group)
    # Isolate this state regression from cross-invocation inbox reuse:
    # no rank can start the next launch before every rank has completed.
    dist.barrier(group=runtime.group.cpu_group)
    return [output.cpu() for output in outputs]


def _run_native(runtime, aq, weight, scale, bias):
    # The native static-W8A8 GEMM the fused path replaces, followed by the
    # regular BF16 TP AllReduce.
    import torch_npu

    local = torch_npu.npu_quant_matmul(
        aq.to(runtime.device),
        weight.to(runtime.device),
        scale.to(runtime.device),
        bias=bias.to(runtime.device),
        output_dtype=torch.bfloat16,
    )
    dist.all_reduce(local, op=dist.ReduceOp.SUM, group=runtime.group.device_group)
    outputs = [torch.empty_like(local) for _ in range(WORLD_SIZE)]
    dist.all_gather(outputs, local, group=runtime.group.device_group)
    torch.npu.synchronize()
    dist.barrier(group=runtime.group.cpu_group)
    return [output.cpu() for output in outputs]


def _bit_stats(outputs, reference):
    total = WORLD_SIZE * outputs[0].numel()
    same = sum(
        (output.view(torch.int16) == expected.view(torch.int16)).sum().item()
        for output, expected in zip(outputs, reference)
    )
    max_abs = max(
        (output.float() - expected.float()).abs().max().item()
        for output, expected in zip(outputs, reference)
    )
    return same / total, max_abs


def _bf16_ulp(values):
    max_ref = values[0].float().abs().max().item()
    return 2.0 ** (math.floor(math.log2(max_ref)) - 7) if max_ref > 0 else 0.0


def _rank_bits_equal(outputs):
    first = outputs[0].view(torch.int16)
    return all(torch.equal(output.view(torch.int16), first) for output in outputs)


@pytest.mark.parametrize("tokens", (16, 32))
@torch.inference_mode()
def test_refreshed_weights_match_native_after_update(runtime, tokens, record_property):
    # aq[:, 0] = 1 with scale 1 makes each rank's local BF16 result exactly
    # weight[0, :], so the update only has to change that row.
    gen = torch.Generator().manual_seed(20261210 + 131 * runtime.rank + tokens)
    aq = torch.zeros((tokens, K), dtype=torch.int8)
    aq[:, 0] = 1
    old_weight = torch.zeros((K, N), dtype=torch.int8)
    old_weight[0] = torch.randint(-128, 128, (N,), generator=gen).to(torch.int8)
    new_weight = torch.zeros((K, N), dtype=torch.int8)
    new_weight[0] = torch.randint(-128, 128, (N,), generator=gen).to(torch.int8)
    scale = torch.ones(N, dtype=torch.float32)
    bias = torch.zeros(N, dtype=torch.int32)

    device = runtime.device
    layer = SimpleNamespace(
        weight=nn.Parameter(old_weight.to(device), requires_grad=False),
        deq_scale=nn.Parameter(scale.to(device), requires_grad=False),
        quant_bias=nn.Parameter(bias.to(device), requires_grad=False),
        aclnn_input_scale=scale.to(device),
        aclnn_input_scale_reciprocal=scale.to(device),
        aclnn_input_offset=bias.to(device, dtype=torch.int8),
        bias=None,
        skip_bias_add=False,
        return_bias=True,
        quant_method=None,
        prefix="layers.0.self_attn.o_proj",
        input_is_parallel=True,
        reduce_results=True,
        input_size_per_partition=K,
    )
    from vllm_ascend.distributed.device_communicators.o_proj_shmem import W8A8OProjShmemContext
    from vllm_ascend.ops.linear_op import W8A8OProjAllReduceOp

    op = W8A8OProjAllReduceOp(
        layer=layer,
        context=None,
        weight=None,
        deq_scale=None,
        quant_bias=bias.to(device),
        input_scale=layer.aclnn_input_scale,
        input_scale_reciprocal=layer.aclnn_input_scale_reciprocal,
        input_offset=layer.aclnn_input_offset,
    )
    context = W8A8OProjShmemContext(runtime.buckets, runtime.rank, [])
    context.bind(layer, op)
    context.refresh_weights()
    assert torch.equal(op.weight.cpu(), _packed_reference(old_weight))

    bucket = next(bucket for bucket in runtime.buckets if bucket.plan.m == tokens)
    fused_old = _run_fused(runtime, bucket, op, aq)
    native_old = _run_native(runtime, aq, old_weight, scale, bias)
    ratio_old, max_abs_old = _bit_stats(fused_old, native_old)
    assert _rank_bits_equal(fused_old)
    assert _rank_bits_equal(native_old)

    with torch.no_grad():
        layer.weight.data.copy_(new_weight.to(device))
    # The kernel reads the prepacked copy captured at bind time: before the
    # refresh it still serves the old weight, which is the bug being fixed.
    stale = _run_fused(runtime, bucket, op, aq)
    native_new = _run_native(runtime, aq, new_weight, scale, bias)
    assert all(
        torch.equal(old.view(torch.int16), new.view(torch.int16)) for old, new in zip(fused_old, stale)
    ), "fused output changed before refresh_weights"
    assert any(
        not torch.equal(old.float(), new.float()) for old, new in zip(stale, native_new)
    ), "updated weight produced the old native result"

    context.refresh_weights()
    assert torch.equal(op.weight.cpu(), _packed_reference(new_weight))
    fused_new = _run_fused(runtime, bucket, op, aq)
    ratio_new, max_abs_new = _bit_stats(fused_new, native_new)
    assert _rank_bits_equal(fused_new)

    ulp_old = _bf16_ulp(native_old)
    ulp_new = _bf16_ulp(native_new)
    summary = {
        "world_size": WORLD_SIZE,
        "tokens": tokens,
        "old_fused_vs_native_bit_ratio": ratio_old,
        "old_fused_vs_native_max_abs": max_abs_old,
        "new_fused_vs_native_bit_ratio": ratio_new,
        "new_fused_vs_native_max_abs": max_abs_new,
        "old_bfloat16_ulp": ulp_old,
        "new_bfloat16_ulp": ulp_new,
    }
    record_property("bf16_weight_refresh", json.dumps(summary, sort_keys=True))
    if runtime.rank == 0:
        print(f"BF16_WEIGHT_REFRESH {json.dumps(summary, sort_keys=True)}", flush=True)

    # The refreshed fused path must serve the new weight, not the old one.
    assert any(
        not torch.equal(old.float(), new.float()) for old, new in zip(fused_old, fused_new)
    ), "refreshed fused output still matches the old weight"
    assert max_abs_old <= ulp_old, (max_abs_old, ulp_old)
    assert max_abs_new <= ulp_new, (max_abs_new, ulp_new)
