# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device import hardware_profile
from vllm_ascend.hisparse import cache_ops
from vllm_ascend.models.qwen4_exp import hisparse_c8
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat, qsa_c8_key_scale_bytes, qsa_c8_row_width
from vllm_ascend.ops.triton.qwen4_exp import qsa_int8_c8_gather


@pytest.mark.parametrize("format_name,head_dim,expected_width", [("INT8_C8", 256, 544), ("MXFP8_C8", 256, 544)])
def test_c8_pages_preserve_code_and_scale_bytes(format_name, head_dim, expected_width):
    fmt = getattr(QSAKVCacheFormat, format_name)
    rows, heads = 128, 2
    k_bytes = torch.arange(rows * heads * head_dim).to(torch.uint8).reshape(rows, heads, head_dim)
    v_bytes = k_bytes ^ 19
    if format_name == "INT8_C8":
        k_codes = k_bytes.view(torch.int8)
        v_codes = v_bytes.view(torch.int8)
        scales = torch.arange(rows * heads, dtype=torch.float32).reshape(rows, heads) / 512 + 0.001
    else:
        k_codes = k_bytes.view(torch.float8_e4m3fn)
        v_codes = v_bytes.view(torch.float8_e4m3fn)
        scales = torch.arange(rows * heads * (head_dim // 32)).to(torch.uint8).reshape(rows, heads, -1)
    packed = hisparse_c8._pack_c8_components(fmt, k_codes, v_codes, scales)
    assert packed.shape == (rows, expected_width * heads)
    payload = heads * (2 * head_dim + qsa_c8_key_scale_bytes(fmt, head_dim))
    assert torch.count_nonzero(packed[:, payload:]) == 0
    # Core uses BF16 storage as an opaque carrier. All bytes must survive it.
    keys, values, restored_scale = hisparse_c8._unpack_c8_pages(fmt, packed.view(torch.bfloat16)[None], heads, head_dim)
    torch.testing.assert_close(keys[0].view(torch.uint8), k_bytes)
    torch.testing.assert_close(values[0].view(torch.uint8), v_bytes)
    if format_name == "INT8_C8":
        assert restored_scale.is_contiguous()
        torch.testing.assert_close(restored_scale[0], scales.T)
    else:
        assert restored_scale.dtype == torch.float8_e8m0fnu
        torch.testing.assert_close(restored_scale[0].view(torch.uint8).flatten(-2), scales)


@pytest.mark.parametrize("rows", [1, 7])
def test_int8_pack_uses_unit_byte_view_stride_with_one_local_head(rows):
    fmt = QSAKVCacheFormat.INT8_C8
    head_dim = 256
    codes = torch.zeros((rows, 1, head_dim), dtype=torch.int8)
    storage = torch.arange(1, 129, dtype=torch.float32) / 128
    # Native K scale is a transposed [pages, heads, 128] slab. With one local
    # head the singleton stride is ignored by the contiguity check.
    scale = storage.as_strided((rows, 1), (1, 128), storage_offset=3)
    assert scale.is_contiguous()
    assert scale.contiguous().stride(-1) == 128

    packed = hisparse_c8._pack_c8_components(fmt, codes, codes, scale)

    expected = storage[3 : 3 + rows].view(torch.uint8).reshape(rows, 4)
    torch.testing.assert_close(packed[:, 2 * head_dim : 2 * head_dim + 4], expected)
    assert torch.count_nonzero(packed[:, 2 * head_dim + 4 :]) == 0


def test_resolved_int8_attention_chunks_and_keeps_group_and_tail_order(monkeypatch):
    fmt = QSAKVCacheFormat.INT8_C8
    head_dim = 256
    row_width = qsa_c8_row_width(fmt, 1, head_dim)
    backing = torch.zeros((3, 128, row_width), dtype=torch.uint8)
    packed = backing[::2].view(torch.bfloat16)
    backing[2, :, 0] = torch.arange(128).to(torch.uint8) + 40
    physical = torch.tensor([[0, 1, 2, 128, 256, 257, 258, 259, -1, 260, 261]] * 33, dtype=torch.int32)
    physical[-1].fill_(-1)
    query = torch.zeros((33, 2, head_dim), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    v_scale = torch.ones((1, head_dim))
    p_scale = torch.ones((1,))
    layer = SimpleNamespace(qsa_kv_format=fmt, num_kv_heads=1, head_dim=head_dim, fa_v=SimpleNamespace(scale=v_scale))
    layer.c8_p_scale = p_scale

    def gather(source, destination, row_ids):
        # Match the existing byte gather's virtual addressing across the backing gap.
        row_ids = row_ids.clamp_min(0).to(torch.int64)
        source_rows = source.view(torch.uint8)[row_ids // 128, row_ids % 128]
        destination.view(torch.uint8).copy_(source_rows.reshape_as(destination.view(torch.uint8)))

    monkeypatch.setattr(cache_ops, "gather_resident_rows", gather)
    captured = []

    def attention(query, keys, values, compact, table, req_ids, positions, seq_lens, output, **kw):
        captured.append(query.shape[0])
        assert kw["v_scale"] is v_scale and kw["p_scale"] is p_scale
        assert keys.dtype == values.dtype == torch.int8
        assert kw["k_scale"].shape == (query.shape[0], 1, 128)
        assert kw["query_start_loc"].tolist() == list(range(query.shape[0] + 1))
        if query.shape[0] == 32:
            assert keys[0, :6, 0, 0].tolist() == [40, 41, 42, 43, 44, 45]
            assert compact[0].tolist() == [0, -1, 4, 5, -1]
        output.copy_(seq_lens[:, None, None].expand_as(output))

    monkeypatch.setattr(hisparse_c8, "qsa_gbsa_attention", attention)
    lengths = hisparse_c8.attend_resolved_qsa_c8(layer, query, packed, physical, output)
    assert captured == [32, 1]
    assert lengths.tolist() == [6] * 32 + [0]
    assert output[:, 0, 0].tolist() == [6] * 32 + [0]


@pytest.mark.parametrize(
    "rows,variant,expected",
    [
        (18, "a3_eager", [18]),
        (56, "a3_eager", [56]),
        (77, "a3_eager", [64, 13]),
        (77, "default_chunk", [32, 32, 13]),
        (77, "other_hardware", [32, 32, 13]),
        (77, "mxfp8", [32, 32, 13]),
        (77, "other_head_dim", [32, 32, 13]),
        (77, "other_width", [32, 32, 13]),
        (77, "unsupported_cache", [32, 32, 13]),
    ],
)
def test_resolved_chunk64_requires_a3_fused_int8_layout(monkeypatch, rows, variant, expected):
    # Exercise the real layout and packed gather eligibility checks using CPU
    # storage with an NPU device label. The chunk spy replaces device execution.
    monkeypatch.setattr(qsa_int8_c8_gather, "HAS_TRITON", True)

    def supports(capability):
        assert capability is hardware_profile.HardwareCapability.QSA_INT8_C8_DECODE_CHUNK64
        return variant != "other_hardware"

    monkeypatch.setattr(hardware_profile, "get_current_hardware_profile", lambda: SimpleNamespace(supports=supports))

    class NPUTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    layer = SimpleNamespace(
        qsa_kv_format=QSAKVCacheFormat.MXFP8_C8 if variant == "mxfp8" else QSAKVCacheFormat.INT8_C8,
        num_kv_heads=1,
        head_dim=128 if variant == "other_head_dim" else 256,
    )
    physical = torch.empty((rows, 2047 if variant == "other_width" else 2051), dtype=torch.int32)
    physical = physical.as_subclass(NPUTensor)
    packed = torch.empty((2, 128, 416 if variant == "unsupported_cache" else 544), dtype=torch.uint8)
    packed = packed.as_subclass(NPUTensor)
    query = torch.empty((rows, 12, layer.head_dim), dtype=torch.bfloat16)
    calls = []

    def capture(layer, query, packed, physical, output, lengths, page_stride_rows, allow_fused_gather):
        assert query.shape[0] == physical.shape[0] == output.shape[0] == lengths.shape[0]
        calls.append(query.shape[0])
        lengths.fill_(128)

    monkeypatch.setattr(hisparse_c8, "_attend_resolved_qsa_c8_chunk", capture)
    lengths = hisparse_c8.attend_resolved_qsa_c8(
        layer, query, packed, physical, torch.empty_like(query), allow_fused_gather=variant != "default_chunk"
    )
    assert calls == expected
    assert lengths.tolist() == [128] * rows


def test_staged_mxfp8_attention_reconstructs_native_scales(monkeypatch):
    fmt = QSAKVCacheFormat.MXFP8_C8
    heads, head_dim = 1, 256
    static_scale = torch.arange(head_dim).to(torch.uint8)
    layer = SimpleNamespace(
        qsa_kv_format=fmt,
        num_kv_heads=heads,
        head_dim=head_dim,
        attn=SimpleNamespace(v_cache_scale=static_scale),
        v_cache_scale_reciprocal=torch.ones(head_dim),
    )

    def dynamic_mx_quant(tensor, dst_type):
        scale = torch.full((*tensor.shape[:-1], head_dim // 64, 2), 129, dtype=torch.uint8)
        return torch.zeros_like(tensor, dtype=torch.uint8).view(dst_type), scale

    def quantize_value(tensor, reciprocal, offset, dst_type, axis, div_mode):
        assert reciprocal is layer.v_cache_scale_reciprocal
        return torch.full_like(tensor, 7, dtype=torch.uint8).view(dst_type)

    monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", dynamic_mx_quant, raising=False)
    monkeypatch.setattr(torch_npu, "npu_quantize", quantize_value, raising=False)
    key = torch.zeros((128, heads, head_dim), dtype=torch.bfloat16)
    packed = hisparse_c8.pack_qsa_c8_rows(layer, key, key).view(torch.bfloat16)[None]

    def attention(query, keys, values, compact, table, req_ids, positions, seq_lens, output, **kw):
        assert query.dtype == keys.dtype == values.dtype == torch.float8_e4m3fn
        assert kw["q_scale"].shape == (1, 2, 4, 2)
        assert kw["k_scale"].shape == (1, 128, 1, 4, 2)
        assert kw["v_scale"].shape == (1, 2, 1, head_dim, 2)
        assert kw["v_scale"].is_contiguous()
        assert torch.all(values.view(torch.uint8) == 7)
        assert torch.all(kw["k_scale"].view(torch.uint8) == 129)
        torch.testing.assert_close(kw["v_scale"].view(torch.uint8)[0, 1, 0, :, 1], static_scale)
        return output

    monkeypatch.setattr(hisparse_c8, "qsa_gbsa_attention", attention)
    query = torch.zeros((1, 2, head_dim), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    result = hisparse_c8.attend_staged_qsa_c8(
        layer,
        query,
        packed,
        torch.tensor([[0, -1, -1, -1]], dtype=torch.int32),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        output,
    )
    assert result is output
