# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from torch._dynamo.backends.common import aot_autograd
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.fla.fused_gdn_prepare import _GDN_PREPARE_KERNEL, fused_gdn_prepare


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


@pytest.mark.parametrize("x_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("ba_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens,width,heads,dim", [(1, 1, 1, 1), (17, 8192, 1024, 1), (8193, 1024, 7, 33)])
def test_all_dtype_pairs_and_head_limits(x_dtype, ba_dtype, tokens, width, heads, dim):
    x = torch.randn(tokens, width + heads * dim, device="npu", dtype=x_dtype)
    ba = torch.randn(tokens, 2 * heads, device="npu", dtype=ba_dtype)
    qkv, z, b, a, core = fused_gdn_prepare(x, ba, width, heads, dim)
    for actual, expected in [
        (qkv, x[:, :width]),
        (z, x[:, width:].reshape(tokens, heads, dim)),
        (b, ba[:, :heads]),
        (a, ba[:, heads:]),
    ]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert qkv.dtype == z.dtype == core.dtype == x_dtype
    assert b.dtype == a.dtype == ba_dtype
    assert all(t.is_contiguous() for t in (qkv, b, a, core))
    assert len({t.untyped_storage().data_ptr() for t in (x, ba, qkv, b, a, core)}) == 6
    assert z.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert core.count_nonzero().item() == 0


@pytest.mark.parametrize("tokens", [17, 8193, 65536])
def test_broadcast_rows_and_large_grid(tokens):
    # Unit column stride also permits repeated input rows; outputs must be dense.
    x = torch.randn(1, 3, device="npu", dtype=torch.bfloat16).expand(tokens, -1)
    ba = torch.randn(1, 2, device="npu", dtype=torch.float16).expand(tokens, -1)
    qkv, z, b, a, core = fused_gdn_prepare(x, ba, 1, 1, 2)
    for actual, expected in [(qkv, x[:, :1]), (z, x[:, 1:].reshape(tokens, 1, 2)), (b, ba[:, :1]), (a, ba[:, 1:])]:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert core.count_nonzero().item() == 0
    assert all(t.is_contiguous() for t in (qkv, b, a, core))


def test_aot_downstream_mutation_preserves_alias_contract():
    x = torch.randn(17, 12288, device="npu", dtype=torch.bfloat16)
    ba = torch.randn(17, 64, device="npu", dtype=torch.float32)
    x_before, ba_before = x.clone(), ba.clone()

    def forward(x, ba):
        qkv, z, b, a, core = fused_gdn_prepare(x, ba, 8192, 32, 128)
        core.add_(2)
        qkv.add_(1)
        return qkv, z, b, a, core

    compiled = torch.compile(forward, backend=aot_autograd(fw_compiler=lambda graph, _: graph.forward), fullgraph=True)
    qkv, z, b, a, core = compiled(x, ba)
    torch.testing.assert_close(qkv, x[:, :8192] + 1, rtol=0, atol=0)
    torch.testing.assert_close(core, torch.full_like(core, 2), rtol=0, atol=0)
    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
    torch.testing.assert_close(ba, ba_before, rtol=0, atol=0)
    assert z.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()


@pytest.mark.parametrize("tp", [2, 8])
def test_registered_warmup_variants_cover_real_npu_launches(tp):
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=32768),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[]),
    )
    layer = SimpleNamespace(
        vllm_config=config,
        key_dim=2048,
        value_dim=4096,
        num_v_heads=32,
        head_v_dim=128,
        tp_size=tp,
        gqa_interleaved_layout=False,
        in_proj_ba=SimpleNamespace(params_dtype=torch.bfloat16),
        out_proj=SimpleNamespace(),
    )
    compiled = []
    previous = triton.knobs.compilation.listener

    def listener(**event):
        if event["src"].name == "fused_gdn_prepare_kernel":
            compiled.append(event["cache_hit"])
        if previous is not None:
            previous(**event)

    triton.knobs.compilation.listener = listener
    try:
        for key in _GDN_PREPARE_KERNEL.get_warmup_keys(layer):
            _GDN_PREPARE_KERNEL.compile(key)
        warmed = len(compiled)
        width, heads = 8192 // tp, 32 // tp
        for tokens in (1, 4, 16, 17, 1024, 8192, 8193):
            x = torch.randn(tokens, width + heads * 128, dtype=torch.bfloat16, device="npu")
            ba = torch.randn(tokens, heads * 2, dtype=x.dtype, device=x.device)
            qkv, z, b, a, core = fused_gdn_prepare(x, ba, width, heads, 128)
            for actual, expected in (
                (qkv, x[:, :width]),
                (z, x[:, width:].reshape(tokens, heads, 128)),
                (b, ba[:, :heads]),
                (a, ba[:, heads:]),
            ):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert core.count_nonzero().item() == 0
        # Both compilation and persistent-cache reload would call the listener.
        assert len(compiled) == warmed
    finally:
        triton.knobs.compilation.listener = previous
