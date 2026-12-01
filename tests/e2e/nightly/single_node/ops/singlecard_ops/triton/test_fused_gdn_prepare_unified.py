# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401
from torch._dynamo.backends.common import aot_autograd

from vllm_ascend.ops.triton.fla.fused_gdn_prepare import fused_gdn_prepare


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens", [1, 17, 1024, 1025])
def test_strided_exact_bits_and_unchanged_inputs(dtype, tokens):
    width, heads, dim = 1277, 7, 33
    total = width + heads * dim
    raw = torch.randn((tokens * 2 + 1, total + 17), device="npu", dtype=dtype)
    ba_raw = torch.randn((tokens * 2 + 1, heads * 2 + 3), device="npu", dtype=torch.float32)
    x = raw[1::2, :total]
    ba = ba_raw[1::2, : heads * 2]
    # Include signed zero, infinity and NaNs: preparation must copy their bits.
    x[0, :4] = torch.tensor([-0.0, float("inf"), float("-inf"), float("nan")], device="npu", dtype=dtype)
    ba[0, :4] = torch.tensor([-0.0, float("inf"), float("-inf"), float("nan")], device="npu")
    before_x = x.clone()
    before_ba = ba.clone()
    qkv, z, b, a, core = fused_gdn_prepare(x, ba, width, heads, dim)
    int_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    for actual, expected, itype in [
        (qkv, x[:, :width], int_dtype),
        (z, x[:, width:].reshape(tokens, heads, dim), int_dtype),
        (b, ba[:, :heads], torch.int32),
        (a, ba[:, heads:], torch.int32),
        (x, before_x, int_dtype),
        (ba, before_ba, torch.int32),
    ]:
        assert torch.equal(actual.contiguous().view(itype).cpu(), expected.contiguous().view(itype).cpu())
    assert z.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert torch.count_nonzero(core).item() == 0


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("tokens", [2, 15, 16, 17, 63, 64, 65, 255, 256, 257, 511, 512, 513])
def test_dispatch_boundaries(tp, tokens):
    width, heads, dim = 8192 // tp, 32 // tp, 128
    x = torch.randn((tokens, width + heads * dim), device="npu", dtype=torch.bfloat16)
    ba = torch.randn((tokens, heads * 2), device="npu", dtype=torch.float32)
    qkv, z, b, a, core = fused_gdn_prepare(x, ba, width, heads, dim)
    for actual, expected in [(qkv, x[:, :width]), (b, ba[:, :heads]), (a, ba[:, heads:])]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert core.count_nonzero().item() == 0


@pytest.mark.parametrize("width,heads,dim", [(127, 7, 257), (9001, 7, 33), (127, 7, 1287)])
@pytest.mark.parametrize("tokens", [1, 17, 1025])
def test_core_dominant_and_wide_fallback(width, heads, dim, tokens):
    x = torch.randn((tokens, width + heads * dim), device="npu", dtype=torch.bfloat16)
    ba = torch.randn((tokens, heads * 2), device="npu", dtype=torch.float32)
    qkv, z, b, a, core = fused_gdn_prepare(x, ba, width, heads, dim)
    for actual, expected in [(qkv, x[:, :width]), (b, ba[:, :heads]), (a, ba[:, heads:])]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert core.count_nonzero().item() == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens", [8191, 8192, 8193, 32768])
@pytest.mark.parametrize("tp", [4, 8, 16])
def test_long_narrow_prefill_dispatch(dtype, tokens, tp):
    width, heads, dim = 8192 // tp, 32 // tp, 128
    x = torch.randn((tokens, width + heads * dim), device="npu", dtype=dtype)
    ba = torch.randn((tokens, heads * 2), device="npu", dtype=torch.float32)
    qkv, z, b, a, core = fused_gdn_prepare(x, ba, width, heads, dim)
    for actual, expected in [(qkv, x[:, :width]), (b, ba[:, :heads]), (a, ba[:, heads:])]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert core.count_nonzero().item() == 0


@pytest.mark.parametrize("tokens", [4, 16393])
def test_aot_avoids_cloning_fresh_outputs(tokens):
    width, heads, dim = 8192, 32, 128
    x = torch.randn((tokens, width + heads * dim), device="npu", dtype=torch.bfloat16)
    ba = torch.randn((tokens, heads * 2), device="npu", dtype=torch.float32)
    backend = aot_autograd(fw_compiler=lambda graph, _: graph.forward)
    compiled = torch.compile(fused_gdn_prepare, backend=backend, fullgraph=True)
    compiled(x, ba, width, heads, dim)
    torch.npu.synchronize()
    x.add_(1)
    ba.add_(1)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        qkv, z, b, a, core = compiled(x, ba, width, heads, dim)
        torch.npu.synchronize()
    for actual, expected in [
        (qkv, x[:, :width]),
        (z, x[:, width:].reshape(tokens, heads, dim)),
        (b, ba[:, :heads]),
        (a, ba[:, heads:]),
    ]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert z.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert core.count_nonzero().item() == 0
    assert sum(event.count for event in prof.key_averages() if event.key == "aten::clone") == 0
