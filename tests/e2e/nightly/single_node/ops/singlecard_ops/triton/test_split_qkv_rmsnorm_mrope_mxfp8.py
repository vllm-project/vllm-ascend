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
from vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope_mxfp8 import (
    triton_qfa_sigmoid_mul,
    triton_split_qkv_rmsnorm_mrope_mxfp8,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Packed QFA on Ascend 950")


@pytest.mark.parametrize(
    "hq,hk,n",
    [
        (4, 1, 20480),
        (4, 1, 13312),
        (4, 1, 1025),
        (8, 1, 2049),
        (8, 2, 4096),
        (16, 1, 1025),
        (16, 1, 20480),
    ],
)
@pytest.mark.parametrize("fragmented", [False, True])
def test_packed_prefill(hq, hk, n, fragmented):
    _check_packed_prefill(hq, hk, n, fragmented, torch.int64, torch.int32, torch.bfloat16)


@pytest.mark.parametrize("position_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("scale_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("fragmented", [False, True])
def test_minimum_prefill_dtypes(position_dtype, slot_dtype, scale_dtype, fragmented):
    _check_packed_prefill(4, 1, 1024, fragmented, position_dtype, slot_dtype, scale_dtype, skip_tail=True)


def _check_packed_prefill(hq, hk, n, fragmented, position_dtype, slot_dtype, scale_dtype, *, skip_tail=False):
    init_device_properties_triton()
    x = torch.randn(n, (hq + hk) * 512, device="npu", dtype=torch.bfloat16)
    qw = torch.randn(256, device=x.device, dtype=x.dtype)
    kw = torch.randn_like(qw)
    inv = torch.linspace(0.5, 2, 256 * hk, device=x.device, dtype=torch.bfloat16)
    pos = torch.randint(0, 131072, (3, n), device=x.device, dtype=torch.int64)
    if not fragmented:
        pos = pos[0]
    cs = torch.randn(131072, 64, device=x.device, dtype=x.dtype)
    sections = [11, 11, 10]
    q, k, v, g = triton_split_qkv_rmsnorm_mrope(
        x, qw, kw, cs, hq, hk, 256, 1e-6, sections, True, 64, has_gate=True, positions=pos
    )
    pages = (n + 511) // 512 + 1
    pitch = mxfp_packet_size_bytes(hk, 512, 256, 256) + (256 if fragmented else 0)
    raw = torch.full((pages * pitch,), 13, dtype=torch.int8, device=x.device)
    views = mxfp_paged_cache_views(raw, pages, hk, 256, 256, 512, page_stride_bytes=pitch)
    sl = torch.randperm(n) + 7 if fragmented else torch.arange(n) + 128
    slots = ((pages - 1 - sl // 512) * 512 + sl % 512).int().to(x.device)
    # The native scatter reference only sees live slots. Leave the last
    # packet row untouched to check that a negative mapping skips every store.
    valid_rows = n
    if skip_tail:
        valid_rows -= 1
        slots[-1] = -1
    live_slots = slots[:valid_rows]
    q8, qs = torch_npu.npu_dynamic_mx_quant(q.view(n, hq, 256), dst_type=torch.float8_e4m3fn)
    k8, ks = torch_npu.npu_dynamic_mx_quant(k.view(n, hk, 256), dst_type=torch.float8_e4m3fn)
    v8 = torch_npu.npu_quantize(v, inv, None, torch.float8_e4m3fn, -1, False)
    scatter_mxfp_pa_nz_kv_cache(k8[:valid_rows], v8.view(n, hk, 256)[:valid_rows], views[0], views[2], live_slots)
    scatter_mxfp_k_scale_cache(ks[:valid_rows].view(torch.uint8), views[1], mxfp_k_scale_slot_index(live_slots, 512))
    ref = raw.clone()
    raw.fill_(13)

    # Widen the original rounded scales so both paths use identical values.
    # Keep the reference on the native operators' original integer dtypes.
    pos = pos.to(position_dtype)
    slots = slots.to(slot_dtype)
    inv = inv.to(scale_dtype)

    def prepare(mapping, out=None):
        return triton_split_qkv_rmsnorm_mrope_mxfp8(
            x, qw, kw, pos, cs, inv, mapping, views, hq=hq, hk=hk, eps=1e-6, sections=sections, out=out
        )

    assert prepare(slots[:-1]) is None
    assert torch.all(raw == 13)
    buffers = None
    if fragmented:
        buffers = (
            torch.empty((n + 1, hq, 256), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((n + 1, hq, 4, 2), device=x.device, dtype=torch.uint8),
            x.new_empty((n + 1, hq * 256)),
        )
        for buf in buffers:
            buf.view(torch.uint8).fill_(13)
    result = prepare(slots, out=buffers)
    assert result is not None
    if buffers is not None:
        for buf, live in zip(buffers, result, strict=True):
            assert live.data_ptr() == buf.data_ptr()
            assert torch.all(buf[n].view(torch.uint8) == 13)
    for expected, actual in zip((q8, qs, g, ref), (*result, raw)):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    attn = torch.randn(n, hq, 256, device=x.device, dtype=x.dtype)
    out = attn.new_full((n + 1, hq, 256), 17)
    assert triton_qfa_sigmoid_mul(attn, result[2], out) is out
    expected = attn * g.view_as(attn).sigmoid()
    torch.testing.assert_close(out[:n], expected, rtol=0.008, atol=1e-5)
    assert (out[:n].float() - expected.float()).abs().max().item() <= 1.0
    assert torch.all(out[n] == 17)
