# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from torch._dynamo.backends.common import aot_autograd
from vllm.triton_utils import triton

from vllm_ascend.attention.gdn import _can_overlap_gdn_projections, _project_gdn_inputs
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.layernorm import AscendRMSNormGated
from vllm_ascend.ops.linear import AscendMergedColumnParallelLinear
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import (
    _GDN_PREPARE_KERNEL,
    GdnPrepareWarmupDescriptor,
    fused_gdn_prepare,
    fused_gdn_prepare_kernel,
)
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


def check_outputs(outputs, x, ba, width, heads):
    qkv, z, b, a, core = outputs
    for actual, expected in (
        (qkv, x[:, :width]),
        (z, x[:, width:].reshape(x.shape[0], heads, 128)),
        (b, ba[:, :heads]),
        (a, ba[:, heads:]),
        (core, torch.zeros_like(core)),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert z.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert all(t.is_contiguous() for t in (qkv, b, a, core))
    assert b.dtype == a.dtype == ba.dtype


@pytest.mark.parametrize(
    "tp,tokens,padding,dtype",
    [
        (1, 0, 0, torch.bfloat16),
        (1, 1, 0, torch.bfloat16),
        # Wide full-row tiles switch from one to two rows at 16 tokens.
        (1, 15, 0, torch.bfloat16),
        (1, 16, 0, torch.bfloat16),
        (1, 17, 17, torch.float16),
        (2, 4, 0, torch.bfloat16),
        # Width 2048 switches from two to four rows at 8192 tokens.
        (4, 8191, 0, torch.bfloat16),
        (4, 8192, 0, torch.bfloat16),
        # Width 1024 switches at 1024 and again at 8192 tokens.
        (8, 1023, 0, torch.bfloat16),
        (8, 1024, 0, torch.bfloat16),
        (8, 1025, 17, torch.float16),
        (8, 8191, 0, torch.bfloat16),
        (8, 8192, 0, torch.bfloat16),
        (8, 8193, 17, torch.float16),
        (16, 32768, 0, torch.bfloat16),
    ],
)
def test_kernels_exact_copy_zero(tp, dtype, tokens, padding):
    width, heads = 8192 // tp, 32 // tp
    x = torch.randn(tokens + 1, width + heads * 128 + padding, dtype=dtype, device="npu")[1:, : width + heads * 128]
    ba = torch.randn(tokens + 1, heads * 2 + padding, dtype=torch.float32, device="npu")[1:, : heads * 2]
    before_x, before_ba = x.clone(), ba.clone()
    outputs = fused_gdn_prepare(x, ba, width, heads, 128)
    check_outputs(outputs, x, ba, width, heads)
    torch.testing.assert_close(x, before_x, rtol=0, atol=0)
    torch.testing.assert_close(ba, before_ba, rtol=0, atol=0)


class _LocalProjection(torch.nn.Linear):
    gather_output = False

    @property
    def output_size_per_partition(self):
        return self.out_features

    def forward(self, x):
        return super().forward(x), None


@pytest.mark.parametrize("tokens", [4095, 4096, 8191, 8192])
@torch.inference_mode()
def test_gdn_dynamic_qkvz_projection(tokens, monkeypatch):
    if not get_current_hardware_profile().supports(HardwareCapability.GDN_PROJECTION_OVERLAP):
        pytest.skip("Requires GDN projection overlap")

    # Exercise the real column forward and quantization adapter without TP setup.
    proj = AscendMergedColumnParallelLinear.__new__(AscendMergedColumnParallelLinear)
    torch.nn.Module.__init__(proj)
    proj.custom_op = proj.bias = None
    proj.skip_bias_add = proj.gather_output = False
    proj.return_bias = True
    proj.tp_size = 1
    proj.tp_rank = 0
    proj.weight = torch.randint(-32, 32, (4096, 2560), dtype=torch.int8, device="npu")
    proj.weight_scale = torch.full((2560,), 0.01, dtype=torch.bfloat16, device="npu")
    scheme = AscendW8A8DynamicLinearMethod()
    proj.quant_method = AscendLinearMethod(scheme)
    layer = SimpleNamespace(
        in_proj_qkvz=proj,
        in_proj_ba=_LocalProjection(4096, 16, device="npu", dtype=torch.bfloat16, bias=False),
        tp_size=8,
        num_v_heads=64,
        out_proj=None,
    )
    hidden = torch.randn(tokens, 4096, device="npu", dtype=torch.bfloat16)
    expected_qkvz = proj(hidden)[0]
    expected_ba = layer.in_proj_ba(hidden)[0]
    apply = scheme.apply

    def check_prepared(module, x, *args, **kwargs):
        assert isinstance(x, PreparedLinearInput)
        return apply(module, x, *args, **kwargs)

    monkeypatch.setattr(scheme, "apply", check_prepared)
    qkvz, ba = _project_gdn_inputs(layer, hidden, packed=False)
    torch.testing.assert_close(qkvz, expected_qkvz, rtol=0, atol=0)
    torch.testing.assert_close(ba, expected_ba, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,heads,dim", [(1, 4, 64), (17, 8, 96), (120, 32, 128), (33, 4, 256)])
@torch.inference_mode()
def test_gdn_projection_and_strided_gate(tokens, heads, dim):
    if not get_current_hardware_profile().supports(HardwareCapability.GDN_PROJECTION_OVERLAP):
        pytest.skip("Requires GDN projection overlap")
    width = (heads + 2) * dim
    options = dict(device="npu", dtype=torch.bfloat16, bias=False)
    layer = SimpleNamespace(
        in_proj_qkvz=_LocalProjection(128, width + heads * dim, **options),
        in_proj_ba=_LocalProjection(128, 2 * heads, **options),
        tp_size=64 // heads,
        num_v_heads=64,
        out_proj=None,
    )
    hidden = torch.randn(tokens, 128, device="npu", dtype=torch.bfloat16)
    assert _can_overlap_gdn_projections(layer, hidden) == (tokens > 1)
    packed, ba = _project_gdn_inputs(layer, hidden, packed=False)
    torch.testing.assert_close(packed, layer.in_proj_qkvz(hidden)[0], rtol=0, atol=0)
    torch.testing.assert_close(ba, layer.in_proj_ba(hidden)[0], rtol=0, atol=0)

    # Include three inactive rows, as in a padded decode bucket.
    packed = torch.nn.functional.pad(packed, (0, 0, 0, 3))
    ba = torch.nn.functional.pad(ba, (0, 0, 0, 3))
    _, z, _, _, out = fused_gdn_prepare(packed, ba, width, heads, dim)
    assert z.data_ptr() == packed[:, width:].data_ptr()
    x = torch.randn_like(out[:tokens])
    norm = AscendRMSNormGated(dim, norm_before_gate=True, device=x.device, dtype=x.dtype)
    expected = norm.forward_oot(x, z[:tokens].contiguous())
    result = norm.forward_oot(x, z[:tokens], out=out[:tokens])
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(out[:tokens], expected, rtol=0, atol=0)
    torch.testing.assert_close(out[tokens:], torch.zeros_like(out[tokens:]), rtol=0, atol=0)


def test_aclgraph_replay_refreshes_outputs():
    tokens = 17
    x = torch.randn(tokens, 12288, dtype=torch.bfloat16, device="npu")
    ba = torch.randn(tokens, 64, dtype=torch.float32, device="npu")
    # Compile the Triton specialization before capture.
    fused_gdn_prepare(x, ba, 8192, 32, 128)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fused_gdn_prepare(x, ba, 8192, 32, 128)
    for _ in range(3):
        x.add_(1)
        ba.add_(1)
        outputs[-1].fill_(7)
        graph.replay()
        torch.npu.synchronize()
        check_outputs(outputs, x, ba, 8192, 32)


@pytest.mark.parametrize("width", [1023, 16385])
def test_column_tail_and_wide_projection(width):
    x = torch.randn(17, width + 4096, dtype=torch.bfloat16, device="npu")
    ba = torch.randn(17, 64, dtype=torch.float32, device="npu")
    check_outputs(fused_gdn_prepare(x, ba, width, 32, 128), x, ba, width, 32)


@pytest.mark.parametrize(
    "width,heads,dtype,counts,rows,cols",
    [
        (8192, 32, torch.bfloat16, (1, 4, 15), 1, 8192),
        (8192, 32, torch.bfloat16, (1024, 1025, 1031, 1040), 2, 8192),
        (1024, 4, torch.bfloat16, (8192, 8193, 8208), 4, 1024),
        (8192, 32, torch.float32, (1, 4, 16, 17), 1, 1024),
    ],
)
def test_token_counts_reuse_compiled_kernel(width, heads, dtype, counts, rows, cols):
    # Hold storage and metadata fixed while crossing runtime integer value and
    # divisibility classes. Each case remains within one row-tile configuration.
    maximum = max(counts)
    core_width = heads * 128
    x = torch.randn(maximum, width + core_width, dtype=dtype, device="npu")
    ba = torch.randn(maximum, heads * 2, dtype=torch.float32, device="npu")
    qkv = torch.empty(maximum, width, dtype=x.dtype, device=x.device)
    b = torch.empty(maximum, heads, dtype=ba.dtype, device=ba.device)
    a = torch.empty_like(b)
    core = torch.empty(maximum, heads, 128, dtype=x.dtype, device=x.device)
    compiled = []
    for tokens in counts:
        compiled.append(
            fused_gdn_prepare_kernel.warmup(
                qkv,
                b,
                a,
                core,
                x,
                ba,
                tokens,
                x.stride(0),
                ba.stride(0),
                width,
                heads,
                core_width,
                BLOCK_ROWS=rows,
                BLOCK_COLS=cols,
                BLOCK_CORE=min(cols, 1 << (core_width - 1).bit_length()),
                BLOCK_HEADS=1 << (heads - 1).bit_length(),
                grid=((tokens + rows - 1) // rows, (max(width, core_width) + cols - 1) // cols),
            )
        )
        check_outputs(
            fused_gdn_prepare(x[:tokens], ba[:tokens], width, heads, 128), x[:tokens], ba[:tokens], width, heads
        )
    assert compiled[0] is not None
    assert all(kernel is compiled[0] for kernel in compiled[1:])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tokens", [1, 17])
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


@pytest.mark.parametrize("width,heads,dim", [(127, 7, 257), (9001, 7, 33), (127, 7, 1287)])
@pytest.mark.parametrize("tokens", [1, 17])
def test_core_dominant_and_wide_fallback(width, heads, dim, tokens):
    x = torch.randn((tokens, width + heads * dim), device="npu", dtype=torch.bfloat16)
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
def test_all_dtype_pairs(x_dtype, ba_dtype):
    tokens, width, heads, dim = 17, 6143, 32, 128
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


@pytest.mark.parametrize("tokens,width,heads,dim", [(1, 1, 1, 1), (17, 8192, 1024, 1)])
def test_minimal_shape_and_head_limit(tokens, width, heads, dim):
    x = torch.randn(tokens, width + heads * dim, device="npu", dtype=torch.bfloat16)
    ba = torch.randn(tokens, 2 * heads, device="npu", dtype=torch.float32)
    qkv, z, b, a, core = fused_gdn_prepare(x, ba, width, heads, dim)
    for actual, expected in (
        (qkv, x[:, :width]),
        (z, x[:, width:].reshape(tokens, heads, dim)),
        (b, ba[:, :heads]),
        (a, ba[:, heads:]),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert core.count_nonzero().item() == 0


@pytest.mark.parametrize("tokens", [17, 65536])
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
    descriptor = GdnPrepareWarmupDescriptor(
        width=8192 // tp,
        heads=32 // tp,
        dim=128,
        dtype=torch.bfloat16,
        ba_dtype=torch.bfloat16,
        max_tokens=32768,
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
        for key in _GDN_PREPARE_KERNEL.get_warmup_keys(descriptor):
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
