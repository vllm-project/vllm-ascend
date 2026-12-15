# SPDX-License-Identifier: Apache-2.0
"""A3 TP4/16 fused o_proj SHMEM regressions; run isolated pytest ranks.

Launch with ``timeout --kill-after=30s 600s torchrun --standalone
--nproc_per_node=4 -m pytest --noconftest -q <this file>``; repeat with 16
ranks. The external deadline also bounds SHMEM polling, which HCCL cannot time
out. The precision (butterfly cancellation / random-int8) and the in-place
weight-refresh cases share one bootstrap fixture and one set of collective
helpers so the multi-card setup is written once.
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
MAX_TOKENS = 32
DIST_TIMEOUT = timedelta(seconds=300)


@pytest.fixture(scope="module")
def runtime():
    """Bootstrap HCCL, the SHMEM runtime, and the 16/32-token decode buckets."""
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
    # Match the worker's bootstrap ordering: libshmem must precede MemFabric and
    # the TileLang compiler. These imports belong to the isolated worker.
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
            group_name="o_proj_shmem_e2e",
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


def _packed_reference(weight):
    """CPU copy of the kernel's zN packing, used to check the packed tensor."""
    weight_nk = weight.t().contiguous()
    return weight_nk.view(N // 256, 256, K // 32, 32).permute(0, 2, 1, 3).contiguous().view(-1)


def _run_fused(runtime, bucket, aq, weight, scale, bias):
    """Run the fused GEMM + AllReduce kernel and return every rank's output."""
    bucket.aq.copy_(aq)
    bucket.kernel(
        bucket.aq,
        weight,
        scale,
        bias,
        bucket.out,
        bucket.partials,
        bucket.inbox,
        bucket.flags,
        runtime.rank,
    )
    torch.npu.synchronize()
    outputs = [torch.empty_like(bucket.out) for _ in range(WORLD_SIZE)]
    dist.all_gather(outputs, bucket.out, group=runtime.group.device_group)
    # Isolate this state regression from cross-invocation inbox reuse: no rank
    # can start the next launch before every rank has completed.
    dist.barrier(group=runtime.group.cpu_group)
    return [output.cpu() for output in outputs]


def _run_native_bf16(runtime, local_partial):
    """Native BF16 HCCL AllReduce of a CPU-computed local partial."""
    native = local_partial.to(runtime.device)
    dist.all_reduce(native, op=dist.ReduceOp.SUM, group=runtime.group.device_group)
    outputs = [torch.empty_like(native) for _ in range(WORLD_SIZE)]
    dist.all_gather(outputs, native, group=runtime.group.device_group)
    torch.npu.synchronize()
    dist.barrier(group=runtime.group.cpu_group)
    return [output.cpu() for output in outputs]


def _run_native_gemm(runtime, aq, weight, scale, bias):
    """The native static-W8A8 GEMM the fused path replaces, then a BF16 AllReduce."""
    import torch_npu

    local = torch_npu.npu_quant_matmul(
        aq.to(runtime.device),
        weight.to(runtime.device),
        scale.to(runtime.device),
        bias=bias.to(runtime.device),
        output_dtype=torch.bfloat16,
    )
    return _run_native_bf16(runtime, local)


def _rank_bits_equal(outputs):
    first = outputs[0].view(torch.int16)
    return all(torch.equal(output.view(torch.int16), first) for output in outputs)


def _max_abs(outputs, reference):
    # ``reference`` is either a single FP32 tensor (compare every output to it)
    # or a per-rank list from ``_run_native_bf16``/``_run_native_gemm``.
    if isinstance(reference, (list, tuple)):
        pairs = zip(outputs, reference)
    else:
        pairs = ((output, reference) for output in outputs)
    return max((output.float() - ref.float()).abs().max().item() for output, ref in pairs)


def _bf16_ulp(max_abs_value):
    return 2.0 ** (math.floor(math.log2(max_abs_value)) - 7) if max_abs_value > 0 else 0.0


def _cancellation_inputs(rank, tokens, denominator):
    # The INT8 GEMM produces [denominator, 1, -denominator, 0, ...] across ranks,
    # so the native BF16 epilogue gives [1, 1/denominator, -1, 0, ...].
    aq = torch.zeros((tokens, K), dtype=torch.int8)
    aq[:, 0], aq[:, 1] = 64, 1
    weight = torch.zeros((K, N), dtype=torch.int8)
    if rank in (0, 2):
        weight[0] = (denominator // 64) * (1 if rank == 0 else -1)
    elif rank == 1:
        weight[1] = 1
    scale = torch.full((N,), 1 / denominator, dtype=torch.float32)
    bias = torch.zeros(N, dtype=torch.int32)
    return aq, weight, scale, bias


def _random_inputs(rank, tokens):
    # aq[:, 0] = 1 and scale = 1 make each rank's local BF16 output exactly
    # weight[0, :], so every column is an independent random int8 reduction.
    gen = torch.Generator().manual_seed(20261209 + 131 * rank + tokens)
    aq = torch.zeros((tokens, K), dtype=torch.int8)
    aq[:, 0] = 1
    weight = torch.zeros((K, N), dtype=torch.int8)
    weight[0] = torch.randint(-128, 128, (N,), generator=gen).to(torch.int8)
    scale = torch.ones(N, dtype=torch.float32)
    bias = torch.zeros(N, dtype=torch.int32)
    return aq, weight, scale, bias


@pytest.mark.parametrize("tokens", (16, 32))
@pytest.mark.parametrize("case", ("tie", "non_tie", "random"))
@torch.inference_mode()
def test_fused_bf16_tracks_fp32_reference(runtime, tokens, case, record_property):
    denominator = {"tie": 256, "non_tie": 512}.get(case, 1)
    if case == "random":
        aq, weight, scale, bias = _random_inputs(runtime.rank, tokens)
    else:
        aq, weight, scale, bias = _cancellation_inputs(runtime.rank, tokens, denominator)

    local_partial = ((aq.int() @ weight.int() + bias).float() * scale).to(torch.bfloat16)
    # The FP32 all_reduce reference the fused path is measured against.
    reference = local_partial.to(device=runtime.device, dtype=torch.float32)
    dist.all_reduce(reference, op=dist.ReduceOp.SUM, group=runtime.group.device_group)
    reference = reference.cpu()
    native = _run_native_bf16(runtime, local_partial)

    bucket = runtime.buckets[tokens]
    fused = _run_fused(
        runtime,
        bucket,
        aq,
        _packed_reference(weight).to(runtime.device),
        scale.to(runtime.device),
        bias.to(runtime.device),
    )

    if case == "random":
        # Sanity: each local BF16 output equals weight[0, :] on that rank.
        assert torch.equal(local_partial, weight[0].to(torch.bfloat16).expand(tokens, N))
        ulp = _bf16_ulp(reference.abs().max().item())
        fused_vs_fp32 = _max_abs(fused, reference)
        native_vs_fp32 = _max_abs(native, reference)
        assert fused_vs_fp32 <= 8 * ulp, (fused_vs_fp32, ulp)
        assert native_vs_fp32 <= 8 * ulp, (native_vs_fp32, ulp)
    else:
        # The native FP32 butterfly reference is exactly 1/denominator.
        assert torch.equal(reference, torch.full((tokens, N), 1 / denominator, dtype=torch.float32))
        # The first exchange rounds 1 + epsilon to 1, so the next exchange
        # cancels to zero on every rank.
        expected_zero = torch.zeros((tokens, N), dtype=torch.bfloat16)
        for output in fused:
            assert output.dtype == torch.bfloat16
            assert torch.equal(output, expected_zero)

    # Every fused rank must be a bit-consistent reduction.
    assert _rank_bits_equal(fused)

    fused_vs_native = _max_abs(fused, native)
    record_property(
        "bf16_precision",
        json.dumps(
            {
                "world_size": WORLD_SIZE,
                "tokens": tokens,
                "case": case,
                "fused_vs_native_max_abs": fused_vs_native,
                "fused_vs_fp32_max_abs": _max_abs(fused, reference),
                "native_vs_fp32_max_abs": _max_abs(native, reference),
                "rank_bits_equal": True,
            },
            sort_keys=True,
        ),
    )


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
    context = W8A8OProjShmemContext(list(runtime.buckets.values()), runtime.rank, [])
    context.bind(layer, op)
    context.refresh_weights()
    assert torch.equal(op.weight.cpu(), _packed_reference(old_weight))

    bucket = runtime.buckets[tokens]
    fused_old = _run_fused(runtime, bucket, aq, op.weight, op.deq_scale, op.quant_bias)
    native_old = _run_native_gemm(runtime, aq, old_weight, scale, bias)
    assert _rank_bits_equal(fused_old)
    assert _rank_bits_equal(native_old)

    with torch.no_grad():
        layer.weight.data.copy_(new_weight.to(device))
    # The kernel reads the prepacked copy captured at bind time: before the
    # refresh it still serves the old weight, which is the bug being fixed.
    stale = _run_fused(runtime, bucket, aq, op.weight, op.deq_scale, op.quant_bias)
    native_new = _run_native_gemm(runtime, aq, new_weight, scale, bias)
    assert all(torch.equal(old.view(torch.int16), new.view(torch.int16)) for old, new in zip(fused_old, stale))
    assert any(not torch.equal(old.float(), new.float()) for old, new in zip(stale, native_new))

    context.refresh_weights()
    assert torch.equal(op.weight.cpu(), _packed_reference(new_weight))
    fused_new = _run_fused(runtime, bucket, aq, op.weight, op.deq_scale, op.quant_bias)
    assert _rank_bits_equal(fused_new)
    # The refreshed fused path must serve the new weight, not the old one.
    assert any(not torch.equal(old.float(), new.float()) for old, new in zip(fused_old, fused_new))

    ulp_old = _bf16_ulp(native_old[0].float().abs().max().item())
    ulp_new = _bf16_ulp(native_new[0].float().abs().max().item())
    max_abs_old = _max_abs(fused_old, native_old)
    max_abs_new = _max_abs(fused_new, native_new)
    assert max_abs_old <= ulp_old, (max_abs_old, ulp_old)
    assert max_abs_new <= ulp_new, (max_abs_new, ulp_new)
    record_property(
        "bf16_weight_refresh",
        json.dumps(
            {
                "world_size": WORLD_SIZE,
                "tokens": tokens,
                "old_fused_vs_native_max_abs": max_abs_old,
                "new_fused_vs_native_max_abs": max_abs_new,
                "old_bfloat16_ulp": ulp_old,
                "new_bfloat16_ulp": ulp_new,
            },
            sort_keys=True,
        ),
    )
