# SPDX-License-Identifier: Apache-2.0
"""Exercise dedicated HCCL windows and the fused kernel on A3 with TP 2, 4, 8 or 16.

    timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=4 \
        -m pytest --noconftest -qs -x <this file>

The external timeout also bounds device-side peer waits.
"""

import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
pytestmark = pytest.mark.skipif(
    WORLD_SIZE not in (2, 4, 8, 16) or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != WORLD_SIZE,
    reason="requires torchrun on one A3 host with TP 2, 4, 8 or 16",
)


def _all_ready(ready):
    status = torch.tensor([int(ready)])
    dist.all_reduce(status, op=dist.ReduceOp.MIN)
    return bool(status.item())


@pytest.fixture(scope="module")
def runtime():
    torch_npu = pytest.importorskip("torch_npu")
    from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc
    from vllm_ascend.worker.v2.o_proj import OProjFusion

    timeout = timedelta(seconds=300)
    dist.init_process_group("gloo", timeout=timeout)
    try:
        rank = dist.get_rank()
        torch_npu.npu.set_device(int(os.environ["LOCAL_RANK"]))
        if device_type_from_runtime_soc(torch_npu.npu.get_soc_version()) != AscendDeviceType.A3:
            pytest.skip("requires A3")
        group = dist.new_group(backend="hccl", timeout=timeout)
        fusion = OProjFusion()
        errors = [None] * WORLD_SIZE
        dist.all_gather_object(errors, fusion.load_error)
        assert not any(errors), f"o_proj load errors by rank: {errors}"
        assert _all_ready(fusion.ctx.available()), "o_proj unavailable on one or more ranks"
        fusion.tp = SimpleNamespace(rank_in_group=rank, world_size=WORLD_SIZE, cpu_group=dist.group.WORLD)
        try:
            assert fusion._prepare_workspace() is not None, "Failed to initialize o_proj HCCL windows"
            yield rank, group, fusion
        finally:
            fusion.close()
    finally:
        dist.destroy_process_group()


def _activation(rank, step, m, k, dynamic, generator):
    import torch_npu

    rows = torch.randint(-127, 128, (m, k), generator=generator).float()
    rows[:, 0] = 127
    if step == 0:
        rows[0].zero_()
    if dynamic:
        # Powers of two keep quantization exact as scales change across rows, ranks and replays.
        factors = 2.0 ** (torch.arange(m) + rank % 3 + step - 10)
        x = (rows * factors[:, None]).to(device="npu", dtype=torch.bfloat16)
        q, scale = torch_npu.npu_dynamic_quant(x, dst_type=torch.int8)
        return x, q, scale.reshape(m), torch.zeros(1, device="npu")

    if step:
        rows[0, :4] = torch.tensor([-160.0, 160.0, 0.5, 1.5])
    x = (rows / 8).to(device="npu", dtype=torch.bfloat16)
    scale = torch.tensor([8.0], device="npu")
    offset = torch.tensor([-2.0], device="npu")
    q = torch_npu.npu_quantize(x, scale.repeat(k).to(x.dtype), offset.repeat(k).to(x.dtype), torch.qint8, -1, False)
    return x, q, scale, offset


def _replay_pairs(calls, launch):
    # Record one BF16 and one prequantized launch. Refill the same input and
    # scale addresses, saving each output before the next replay overwrites it.
    captured = [
        (x.clone(), packed, scale.clone(), offset, deq, bias, torch.empty_like(out))
        for x, packed, scale, offset, deq, bias, out in calls[:2]
    ]
    stream = torch.npu.current_stream()
    launch(captured)
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph, stream=stream):
            launch(captured)
        for start in range(0, len(calls), 2):
            pair = calls[start : start + 2]
            for buffers, args in zip(captured, pair):
                buffers[0].copy_(args[0])
                buffers[2].copy_(args[2])
            graph.replay()
            for buffers, args in zip(captured, pair):
                args[-1].copy_(buffers[-1])
    finally:
        stream.synchronize()
        graph.reset()


@pytest.mark.parametrize("replay", [False, True], ids=["eager", "graph"])
@pytest.mark.parametrize(("m", "k", "n"), [(1, 64, 256), (1, 1024, 6144), (3, 320, 512), (8, 1024, 6144)])
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@torch.inference_mode()
def test_o_proj_allreduce(runtime, m, k, n, dynamic, replay):
    import torch_npu

    from vllm_ascend.ops.o_proj_allreduce import W8A8OProjAllReduceOp

    rank, group, fusion = runtime
    workspace = fusion.context.workspace
    generator = torch.Generator().manual_seed(20261215 + rank)
    weight = torch.randint(-128, 128, (k, n), dtype=torch.int8, generator=generator).npu()
    packed = W8A8OProjAllReduceOp.pack_weight(weight)
    deq = (torch.randint(1, 16, (n,), generator=generator).float() / 1024).npu()
    bias = torch.zeros(n, dtype=torch.int32, device="npu")
    if not dynamic and rank == 0:
        bias.fill_(1024)

    calls, local = [], []
    for step in range(4):
        x, q, scale, offset = _activation(rank, step, m, k, dynamic, generator)
        partial = torch_npu.npu_quant_matmul(
            q,
            weight,
            deq.bfloat16() if dynamic else deq,
            pertoken_scale=scale if dynamic else None,
            bias=bias if not dynamic and rank == 0 else None,
            output_dtype=torch.bfloat16,
        )
        local.append(partial)
        # The BF16 dynamic path must compute its scale inside the kernel.
        for activation, factor in ((x, torch.ones_like(offset) if dynamic else scale), (q, scale)):
            calls.append((activation, packed, factor, offset, deq, bias, torch.empty_like(partial)))

    def launch(batch):
        for args in batch:
            torch.ops._C_ascend.o_proj_allreduce(*args, workspace, rank, WORLD_SIZE, dynamic)

    if replay:
        # Eager warmup, first capture and recapture use different streams but the same window.
        launch(calls[:1])
        midpoint = len(calls) // 2
        try:
            for batch in (calls[:midpoint], calls[midpoint:]):
                assert fusion.prepare_graph_capture()
                assert fusion.context.workspace.data_ptr() == workspace.data_ptr()
                with torch.npu.stream(torch.npu.Stream()):
                    _replay_pairs(batch, launch)
        finally:
            fusion.prepare_graph_capture()
    else:
        launch(calls)

    native = torch.stack(local)
    results = torch.cat([native, torch.stack([args[-1] for args in calls])])
    ranks = [torch.empty_like(results) for _ in range(WORLD_SIZE)]
    dist.all_gather(ranks, results, group=group)
    dist.all_reduce(native, group=group)
    partials, fused = torch.stack(ranks).cpu().split([len(local), len(calls)], dim=1)

    # The fused butterfly rounds after each exchange. HCCL can sum in a different order.
    expected = partials
    while expected.size(0) > 1:
        expected = (expected[::2].float() + expected[1::2].float()).bfloat16()
    torch.testing.assert_close(fused, expected.repeat_interleave(2, dim=1).expand_as(fused), rtol=0, atol=0)
    tolerance = torch.finfo(torch.bfloat16).eps * (WORLD_SIZE - 1) * partials.float().abs().sum(dim=0)
    assert ((fused[0, ::2].float() - native.cpu().float()).abs() <= tolerance).all()
