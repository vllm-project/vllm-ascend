# SPDX-License-Identifier: Apache-2.0
"""A3 TP4/16 BF16 butterfly state regression; run isolated pytest ranks.

Launch with ``timeout --kill-after=30s 600s torchrun --standalone
--nproc_per_node=4 -m pytest --noconftest -q <this file>``; repeat with 16 ranks.
The external deadline also bounds SHMEM polling, which HCCL cannot time out.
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

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
pytestmark = pytest.mark.skipif(WORLD_SIZE not in (4, 16), reason="requires isolated A3 TP4 or TP16")

N, K = 256, 64
MAX_TOKENS = 32
DIST_TIMEOUT = timedelta(seconds=300)


@pytest.fixture(scope="module")
def context():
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
    # Match the worker's bootstrap ordering: libshmem must precede MemFabric
    # and the TileLang compiler. These imports belong to the isolated worker.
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
            group_name="o_proj_shmem_cancellation",
            use_device_communicator=False,
        )
        init_o_proj_shmem_runtime(device, group, MAX_TOKENS)
        runtime_initialized = True
        from vllm_ascend.ops.tilelang.matmul_allreduce_w8a8 import build_fusion

        cube_cores = int(torch.npu.get_device_properties(device).cube_core_num)
        buckets = {}
        for tokens in (16, 32):
            plan, kernel = build_fusion(tokens, N, K, WORLD_SIZE, cube_cores)
            inbox = _alloc_symmetric(plan.inbox_shape, torch.bfloat16, 2, device, ptrs)
            flags = _alloc_symmetric(plan.flags_shape, torch.int32, 4, device, ptrs)
            flags.zero_()
            buckets[tokens] = _Bucket(
                plan,
                kernel,
                inbox,
                flags,
                torch.empty(plan.partials_shape, dtype=torch.int32, device=device),
                torch.empty(plan.out_shape, dtype=torch.bfloat16, device=device),
                torch.empty((tokens, K), dtype=torch.int8, device=device),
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


@pytest.mark.parametrize("tokens", (16, 32))
@pytest.mark.parametrize("denominator", (256, 512), ids=("tie", "non_tie"))
@torch.inference_mode()
def test_bf16_butterfly_state_is_consistent_on_every_rank(context, tokens, denominator, record_property):
    # The INT8 GEMM produces [denominator, 1, -denominator, 0, ...]
    # across ranks. Its native BF16 epilogue therefore produces exactly
    # [1, 1/denominator, -1, 0, ...], independently of tie handling.
    aq = torch.zeros((tokens, K), dtype=torch.int8)
    aq[:, 0], aq[:, 1] = 64, 1
    weight = torch.zeros((K, N), dtype=torch.int8)
    if context.rank in (0, 2):
        weight[0] = (denominator // 64) * (1 if context.rank == 0 else -1)
    elif context.rank == 1:
        weight[1] = 1
    scale = torch.full((N,), 1 / denominator, dtype=torch.float32)
    bias = torch.zeros(N, dtype=torch.int32)

    local_partial = ((aq.int() @ weight.int() + bias).float() * scale).to(torch.bfloat16)
    reference = local_partial.to(device=context.device, dtype=torch.float32)
    dist.all_reduce(reference, op=dist.ReduceOp.SUM, group=context.group.device_group)
    reference = reference.cpu()
    expected_fp32 = torch.full((tokens, N), 1 / denominator, dtype=torch.float32)

    # Measure the actual BF16 HCCL path independently. Its reduction order
    # may round differently from FP32; record that difference without making
    # the native implementation satisfy a higher-precision accuracy contract.
    native_bf16 = local_partial.to(context.device)
    dist.all_reduce(native_bf16, op=dist.ReduceOp.SUM, group=context.group.device_group)
    native_outputs = [torch.empty_like(native_bf16) for _ in range(WORLD_SIZE)]
    dist.all_gather(native_outputs, native_bf16, group=context.group.device_group)
    torch.npu.synchronize()
    dist.barrier(group=context.group.cpu_group)
    native_outputs_cpu = [output.cpu() for output in native_outputs]
    native_results = []
    for rank, output in enumerate(native_outputs_cpu):
        actual = output.float()
        native_results.append(
            {
                "rank": rank,
                "values": torch.unique(actual).tolist(),
                "max_abs_error": (actual - reference).abs().max().item(),
            }
        )
    # Pack the logical [K, N] weight into the kernel's documented zN order;
    # the CPU GEMM reference above deliberately uses the unpacked weight.
    packed = (
        weight.t()
        .contiguous()
        .view(N // 256, 256, K // 32, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(-1)
        .to(context.device)
    )
    bucket = context.buckets[tokens]
    bucket.aq.copy_(aq)
    bucket.kernel(
        bucket.aq,
        packed,
        scale.to(context.device),
        bias.to(context.device),
        bucket.out,
        bucket.partials,
        bucket.inbox,
        bucket.flags,
        context.rank,
    )
    torch.npu.synchronize()
    outputs = [torch.empty_like(bucket.out) for _ in range(WORLD_SIZE)]
    dist.all_gather(outputs, bucket.out, group=context.group.device_group)
    # Isolate this state regression from cross-invocation inbox reuse:
    # no rank can start the next launch before every rank has completed.
    dist.barrier(group=context.group.cpu_group)

    outputs_cpu = [output.cpu() for output in outputs]
    fused_results = []
    for rank, output in enumerate(outputs_cpu):
        actual = output.float()
        fused_results.append(
            {
                "rank": rank,
                "values": torch.unique(actual).tolist(),
                "max_abs_error_vs_fp32": (actual - reference).abs().max().item(),
                "max_abs_error_vs_native_bf16": (actual - native_outputs_cpu[rank].float()).abs().max().item(),
            }
        )
    baseline = {
        "world_size": WORLD_SIZE,
        "tokens": tokens,
        "denominator": denominator,
        "fp32_reference_values": torch.unique(reference).tolist(),
        "ranks": native_results,
    }
    record_property("native_bf16_hccl", json.dumps(baseline, sort_keys=True))
    record_property("native_bf16_hccl_max_abs_error", max(result["max_abs_error"] for result in native_results))
    comparison = {**baseline, "fused_ranks": fused_results}
    comparison_json = json.dumps(comparison, sort_keys=True)
    record_property("bf16_butterfly_comparison", comparison_json)
    record_property("fused_max_abs_error_vs_fp32", max(result["max_abs_error_vs_fp32"] for result in fused_results))
    record_property(
        "fused_max_abs_error_vs_native_bf16", max(result["max_abs_error_vs_native_bf16"] for result in fused_results)
    )
    if context.rank == 0:
        print(f"BF16_BUTTERFLY_COMPARISON {comparison_json}", flush=True)

    assert torch.equal(reference, expected_fp32)
    # Every stage retains the same BF16 value locally and on the wire.
    # The first exchange rounds 1 + epsilon to 1, so the next exchange
    # cancels to zero on all ranks. Native HCCL may use another order;
    # its measured errors above are diagnostic, not acceptance thresholds.
    expected_butterfly = torch.zeros((tokens, N), dtype=torch.bfloat16)
    first_rank_bits = outputs_cpu[0].view(torch.int16)
    for rank, actual in enumerate(outputs_cpu):
        assert actual.dtype == torch.bfloat16
        assert torch.equal(actual, expected_butterfly), (
            f"TP{WORLD_SIZE} rank {rank}, tokens={tokens}, denominator={denominator}: "
            "BF16 butterfly cancellation did not produce zero"
        )
        assert torch.equal(actual.view(torch.int16), first_rank_bits), (
            f"TP{WORLD_SIZE} rank {rank}, tokens={tokens}, denominator={denominator}: "
            "BF16 butterfly ranks have different output bits"
        )


@pytest.mark.parametrize("tokens", (16, 32))
@torch.inference_mode()
def test_random_int8_locals_measure_native_bit_parity(context, tokens, record_property):
    # aq[:, 0] = 1 and scale = 1 make each rank's local BF16 output exactly
    # weight[0, :] on that rank, so every column is an independent random
    # int8 reduction over the TP ranks. This separates "the cancellation
    # sample coincides with HCCL" from "the general path is bit-equal".
    gen = torch.Generator().manual_seed(20261209 + 131 * context.rank + tokens)
    aq = torch.zeros((tokens, K), dtype=torch.int8)
    aq[:, 0] = 1
    weight = torch.zeros((K, N), dtype=torch.int8)
    weight[0] = torch.randint(-128, 128, (N,), generator=gen).to(torch.int8)
    scale = torch.ones(N, dtype=torch.float32)
    bias = torch.zeros(N, dtype=torch.int32)

    local_partial = ((aq.int() @ weight.int() + bias).float() * scale).to(torch.bfloat16)
    expected_local = weight[0].to(torch.bfloat16).expand(tokens, N)
    assert torch.equal(local_partial, expected_local)

    reference = local_partial.to(device=context.device, dtype=torch.float32)
    dist.all_reduce(reference, op=dist.ReduceOp.SUM, group=context.group.device_group)
    reference = reference.cpu()

    native_bf16 = local_partial.to(context.device)
    dist.all_reduce(native_bf16, op=dist.ReduceOp.SUM, group=context.group.device_group)
    native_outputs = [torch.empty_like(native_bf16) for _ in range(WORLD_SIZE)]
    dist.all_gather(native_outputs, native_bf16, group=context.group.device_group)
    torch.npu.synchronize()
    dist.barrier(group=context.group.cpu_group)
    native_outputs_cpu = [output.cpu() for output in native_outputs]

    packed = (
        weight.t()
        .contiguous()
        .view(N // 256, 256, K // 32, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(-1)
        .to(context.device)
    )
    bucket = context.buckets[tokens]
    bucket.aq.copy_(aq)
    bucket.kernel(
        bucket.aq,
        packed,
        scale.to(context.device),
        bias.to(context.device),
        bucket.out,
        bucket.partials,
        bucket.inbox,
        bucket.flags,
        context.rank,
    )
    torch.npu.synchronize()
    outputs = [torch.empty_like(bucket.out) for _ in range(WORLD_SIZE)]
    dist.all_gather(outputs, bucket.out, group=context.group.device_group)
    dist.barrier(group=context.group.cpu_group)
    outputs_cpu = [output.cpu() for output in outputs]

    first_bits = outputs_cpu[0].view(torch.int16)
    rank_bits_equal = all(
        torch.equal(output.view(torch.int16), first_bits) for output in outputs_cpu
    )
    native_bits_equal = all(
        torch.equal(output.view(torch.int16), native_outputs_cpu[0].view(torch.int16))
        for output in native_outputs_cpu
    )
    same_bits = sum(
        (outputs_cpu[rank].view(torch.int16) == native_outputs_cpu[rank].view(torch.int16))
        .sum()
        .item()
        for rank in range(WORLD_SIZE)
    )
    total = WORLD_SIZE * tokens * N
    max_abs_native = max(
        (outputs_cpu[rank].float() - native_outputs_cpu[rank].float()).abs().max().item()
        for rank in range(WORLD_SIZE)
    )
    max_abs_fp32 = max(
        (outputs_cpu[rank].float() - reference).abs().max().item() for rank in range(WORLD_SIZE)
    )
    max_abs_native_fp32 = max(
        (native_outputs_cpu[rank].float() - reference).abs().max().item()
        for rank in range(WORLD_SIZE)
    )
    summary = {
        "world_size": WORLD_SIZE,
        "tokens": tokens,
        "local_int8_range": [int(weight[0].min()), int(weight[0].max())],
        "fp32_reference_range": [
            float(reference.min()),
            float(reference.max()),
        ],
        "fused_rank_bits_equal": rank_bits_equal,
        "native_rank_bits_equal": native_bits_equal,
        "fused_vs_native_bit_ratio": same_bits / total,
        "fused_vs_native_max_abs": max_abs_native,
        "fused_vs_fp32_max_abs": max_abs_fp32,
        "native_vs_fp32_max_abs": max_abs_native_fp32,
    }
    record_property("bf16_butterfly_random", json.dumps(summary, sort_keys=True))
    if context.rank == 0:
        print(f"BF16_BUTTERFLY_RANDOM {json.dumps(summary, sort_keys=True)}", flush=True)

    # The new operator must at least be a rank-consistent reduction.
    assert rank_bits_equal
    # Bound gross errors against the FP32 sum; the per-step BF16 rounding
    # error of a 16-term int8 reduction is a few BF16 ulps, not a free pass.
    max_ref = reference.abs().max().item()
    ulp = 2.0 ** (math.floor(math.log2(max_ref)) - 7) if max_ref > 0 else 0.0
    assert max_abs_fp32 <= 8 * ulp, (max_abs_fp32, ulp)
    assert max_abs_native_fp32 <= 8 * ulp, (max_abs_native_fp32, ulp)
