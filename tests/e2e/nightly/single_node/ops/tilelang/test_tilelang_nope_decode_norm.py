# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950")


@pytest.mark.parametrize(
    "rows,slot_dtype,quantize", [(192, torch.int64, True), (256, torch.int64, True), (32, torch.int32, False)]
)
@torch.inference_mode()
def test_nope_decode_replays_with_live_slots(rows, slot_dtype, quantize, monkeypatch):
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    from vllm_ascend.attention.sfa_v1 import custom_kv_rmsnorm_rope
    from vllm_ascend.ops.tilelang.mla_preprocess.nope_decode_preprocess import get_nope_decode_norm

    rng = torch.Generator().manual_seed(531)
    qkv = torch.randn(rows, 2048, generator=rng).bfloat16().npu()
    q_weight = torch.randn(1536, generator=rng).bfloat16().npu()
    kv_weight = torch.randn(512, generator=rng).bfloat16().npu()
    slots = torch.arange(rows, device="npu", dtype=slot_dtype)
    cache = torch.full((2, 128, 1, 528), 0x5A, dtype=torch.uint8, device="npu")
    kernel = get_nope_decode_norm(torch.npu.current_device(), 1e-5, 1e-6, quantize_q=quantize)
    registry = JitWarmupRegistry(None)
    with registry.activate():
        kernel.register_warmup()
    registry.warmup()
    monkeypatch.setattr(kernel, "compile", lambda key: pytest.fail(f"recompiled {key}"))
    launch = kernel.prepare(qkv, slots, cache.view(torch.float8_e4m3fn), 528)
    assert launch is not None
    launch(q_weight, kv_weight)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = kernel.prepare(qkv, slots, cache.view(torch.float8_e4m3fn), 528)
        assert captured is not None
        q, projection = captured(q_weight, kv_weight)

    live_slots = torch.randperm(256, generator=rng)[:rows]
    live_slots[-1] = -1
    slots.copy_(live_slots)
    qkv.copy_(torch.randn(rows, 2048, generator=rng).bfloat16())
    cache.fill_(0x5A)
    graph.replay()

    ref_q = torch_npu.npu_rms_norm(qkv[:, :1536], q_weight, epsilon=1e-5)[0]
    assert torch.equal(q.cpu(), ref_q.cpu())
    if quantize:
        codes, scales = torch_npu.npu_dynamic_mx_quant(ref_q, dst_type=torch.float8_e4m3fn, scale_alg=0)
        assert projection is not None
        q_codes, q_scales = projection
        assert torch.equal(q_codes.view(torch.uint8).cpu(), codes.view(torch.uint8).cpu())
        assert torch.equal(q_scales.cpu(), scales.view(torch.uint8).cpu())
    else:
        assert projection is None

    kv = qkv[:, 1536:].view(rows, 1, 1, 512)
    _, codes, scales = custom_kv_rmsnorm_rope(kv, kv_weight, None, None, 512, 0, epsilon=1e-6)
    packed = torch.cat((codes.view(rows, 512).view(torch.uint8), scales.view(rows, 16).view(torch.uint8)), dim=1)
    expected = torch.full((256, 528), 0x5A, dtype=torch.uint8)
    expected[live_slots[:-1]] = packed[:-1].cpu()
    assert torch.equal(cache.view(256, 528).cpu(), expected)
