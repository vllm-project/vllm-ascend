# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import torch_npu

from vllm_ascend.attention.attention_c8_mxfp import (
    mxfp_k_scale_slot_index,
    mxfp_packet_size_bytes,
    mxfp_paged_cache_views,
    scatter_mxfp_k_scale_cache,
    scatter_mxfp_pa_nz_kv_cache,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope import triton_split_qkv_rmsnorm_mrope
from vllm_ascend.ops.triton.linearnorm.tiled_mrope import compact
from vllm_ascend.ops.triton.qwen_c8_packed import prepare_packed_prefill
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Packed QFA on Ascend 950")
@pytest.mark.parametrize(
    "hq,hk,n", [(4, 1, 20480), (4, 1, 13312), (4, 1, 1025), (8, 1, 2049), (8, 2, 4096), (16, 1, 1025), (16, 1, 20480)]
)
@pytest.mark.parametrize("fragmented", [False, True])
def test_packed_prefill(hq, hk, n, fragmented):
    init_device_properties_triton()
    x = torch.randn(n, (hq + hk) * 512, device="npu", dtype=torch.bfloat16)
    qw = torch.randn(256, device=x.device, dtype=x.dtype)
    kw = torch.randn_like(qw)
    inv = torch.linspace(0.5, 2, 256 * hk, device=x.device, dtype=torch.bfloat16)
    pos = torch.randint(0, 131072, (3, n), device=x.device, dtype=torch.int64)
    cs = torch.randn(131072, 64, device=x.device, dtype=x.dtype)
    sections = [11, 11, 10]
    q, k, v, g = triton_split_qkv_rmsnorm_mrope(
        x, qw, kw, cs, hq, hk, 256, 1e-6, sections, True, 64, has_gate=True, positions=pos
    )
    pages = (n + 511) // 512 + 1
    pitch = mxfp_packet_size_bytes(hk, 512, 256, 256) + 256
    raw = torch.full((pages * pitch,), 13, dtype=torch.int8, device=x.device)
    views = mxfp_paged_cache_views(raw, pages, hk, 256, 256, 512, page_stride_bytes=pitch)
    sl = torch.randperm(n) + 7 if fragmented else torch.arange(n) + 128
    slots = ((pages - 1 - sl // 512) * 512 + sl % 512).int().to(x.device)
    q8, qs = torch_npu.npu_dynamic_mx_quant(q.view(n, hq, 256), dst_type=torch.float8_e4m3fn)
    k8, ks = torch_npu.npu_dynamic_mx_quant(k.view(n, hk, 256), dst_type=torch.float8_e4m3fn)
    v8 = torch_npu.npu_quantize(v, inv, None, torch.float8_e4m3fn, -1, False)
    scatter_mxfp_pa_nz_kv_cache(k8, v8.view(n, hk, 256), views[0], views[2], slots)
    scatter_mxfp_k_scale_cache(ks.view(torch.uint8), views[1], mxfp_k_scale_slot_index(slots, 512))
    ref = raw.clone()
    raw.fill_(13)
    result = prepare_packed_prefill(x, qw, kw, compact(pos, cs, sections), inv, slots, views, hq, hk, 1e-6, {})
    assert result is not None
    for expected, actual in zip((q8, qs, g, ref), (*result, raw)):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="GDN on Ascend 950")
@pytest.mark.parametrize("n", [127, 128, 1025])
def test_packed_gdn_tp2_output(n):
    from types import SimpleNamespace

    from vllm_ascend.ops.layernorm import LayerNormFn
    from vllm_ascend.ops.triton.fla.qwen_gdn_z import packed_norm

    init_device_properties_triton()
    heads = 32
    x = torch.randn(n, heads, 128, device="npu", dtype=torch.bfloat16)
    z = torch.randn(n, heads * 320, device=x.device, dtype=x.dtype)[:, heads * 192 :].view_as(x)
    weight = torch.randn(128, device=x.device, dtype=x.dtype)
    norm = SimpleNamespace(
        weight=weight, bias=None, eps=1e-6, norm_before_gate=True, group_size=None, activation="silu"
    )
    out = torch.empty_like(x)
    result = packed_norm(x, z, norm, out)
    if n < 128:
        assert result is None
        return
    assert result is out
    expected = LayerNormFn.apply(x, weight, None, z, norm.eps, None, True, True, "silu")
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert packed_norm(x, z.contiguous(), norm, out) is None
