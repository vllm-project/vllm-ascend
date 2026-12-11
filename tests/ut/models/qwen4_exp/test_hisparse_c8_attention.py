# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import ast
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_hisparse_c8():
    qsa = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp"
    shared = ast.parse((qsa / "c8_formats.py").read_text())
    helpers = {"QSAKVCacheFormat", "qsa_c8_key_scale_bytes", "qsa_c8_row_width"}
    definitions = [
        node for node in shared.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in helpers
    ]
    source = qsa / "hisparse_c8.py"
    module = ast.parse(source.read_text())
    module.body = [
        node
        for node in module.body
        if not isinstance(node, (ast.Import, ast.ImportFrom))
        or (isinstance(node, ast.ImportFrom) and node.module == "__future__")
    ]
    module.body[2:2] = definitions
    namespace = {
        "torch": torch,
        "Enum": Enum,
        "TYPE_CHECKING": False,
        "INT8_C8_SCALE_BYTES": 4,
        "GBSA_COMPRESS_RATIO": 4,
        "GBSA_PAGE_SIZE": 128,
        "GBSA_RESIDUAL_TOKENS": 3,
    }
    exec(compile(module, str(source), "exec"), namespace)
    return namespace


@pytest.mark.parametrize("format_name,head_dim,expected_width", [("INT8_C8", 256, 544), ("MXFP8_C8", 192, 416)])
def test_c8_pages_preserve_code_and_scale_bytes(format_name, head_dim, expected_width):
    ops = _load_hisparse_c8()
    fmt = getattr(ops["QSAKVCacheFormat"], format_name)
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
    packed = ops["_pack_c8_components"](fmt, k_codes, v_codes, scales)
    assert packed.shape == (rows, expected_width * heads)
    payload = heads * (2 * head_dim + ops["qsa_c8_key_scale_bytes"](fmt, head_dim))
    assert torch.count_nonzero(packed[:, payload:]) == 0
    # Core uses BF16 storage as an opaque carrier. All bytes must survive it.
    keys, values, restored_scale = ops["_unpack_c8_pages"](fmt, packed.view(torch.bfloat16)[None], heads, head_dim)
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
    ops = _load_hisparse_c8()
    fmt = ops["QSAKVCacheFormat"].INT8_C8
    head_dim = 256
    codes = torch.zeros((rows, 1, head_dim), dtype=torch.int8)
    storage = torch.arange(1, 129, dtype=torch.float32) / 128
    # Native K scale is a transposed [pages, heads, 128] slab. With one local
    # head the singleton stride is ignored by the contiguity check.
    scale = storage.as_strided((rows, 1), (1, 128), storage_offset=3)
    assert scale.is_contiguous()
    assert scale.contiguous().stride(-1) == 128

    packed = ops["_pack_c8_components"](fmt, codes, codes, scale)

    expected = storage[3 : 3 + rows].view(torch.uint8).reshape(rows, 4)
    torch.testing.assert_close(packed[:, 2 * head_dim : 2 * head_dim + 4], expected)
    assert torch.count_nonzero(packed[:, 2 * head_dim + 4 :]) == 0


def test_resolved_int8_attention_chunks_and_keeps_group_and_tail_order(monkeypatch):
    ops = _load_hisparse_c8()
    fmt = ops["QSAKVCacheFormat"].INT8_C8
    head_dim = 256
    row_width = ops["qsa_c8_row_width"](fmt, 1, head_dim)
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

    monkeypatch.setitem(sys.modules, "vllm_ascend.hisparse.cache_ops", SimpleNamespace(gather_resident_rows=gather))
    captured = []

    def attention(
        query, keys, values, compact, table, req_ids, positions, seq_lens, output, v_scale_arg, p_scale_arg, **kw
    ):
        captured.append(query.shape[0])
        assert v_scale_arg is v_scale and p_scale_arg is p_scale
        assert keys.dtype == values.dtype == torch.int8
        assert kw["key_scales"].shape == (query.shape[0], 1, 128)
        assert kw["query_start_loc"].tolist() == list(range(query.shape[0] + 1))
        if query.shape[0] == 32:
            assert keys[0, :6, 0, 0].tolist() == [40, 41, 42, 43, 44, 45]
            assert compact[0].tolist() == [0, -1, 4, 5, -1]
        output.copy_(seq_lens[:, None, None].expand_as(output))

    monkeypatch.setitem(ops, "qsa_int8_c8_attention", attention)
    lengths = ops["attend_resolved_qsa_c8"](layer, query, packed, physical, output)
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
    ops = _load_hisparse_c8()
    # Exercise the real layout and packed gather eligibility checks using CPU
    # storage with an NPU device label. The chunk spy replaces device execution.
    triton_c8 = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/triton/qwen4_exp/c8.py"
    definitions = [
        node
        for node in ast.parse(triton_c8.read_text()).body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("supports_qsa_int8_c8_decode_layout", "supports_qsa_int8_c8_packed_pages")
    ]
    kernel_ops = {**ops, "HAS_TRITON": True, "_INT8_C8_DECODE_GROUPS": 512}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(triton_c8), "exec"), kernel_ops)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.qwen4_exp.c8", SimpleNamespace(**kernel_ops))

    chunk64_capability = object()

    def supports(capability):
        assert capability is chunk64_capability
        return variant != "other_hardware"

    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.device.hardware_profile",
        SimpleNamespace(
            HardwareCapability=SimpleNamespace(QSA_INT8_C8_DECODE_CHUNK64=chunk64_capability),
            get_current_hardware_profile=lambda: SimpleNamespace(supports=supports),
        ),
    )

    class NPUTensor(torch.Tensor):
        @property
        def device(self):
            return SimpleNamespace(type="npu")

    fmt = ops["QSAKVCacheFormat"]
    layer = SimpleNamespace(
        qsa_kv_format=fmt.MXFP8_C8 if variant == "mxfp8" else fmt.INT8_C8,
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

    monkeypatch.setitem(ops, "_attend_resolved_qsa_c8_chunk", capture)
    lengths = ops["attend_resolved_qsa_c8"](
        layer, query, packed, physical, torch.empty_like(query), allow_fused_gather=variant != "default_chunk"
    )
    assert calls == expected
    assert lengths.tolist() == [128] * rows


def test_staged_mxfp8_attention_reconstructs_native_scales(monkeypatch):
    ops = _load_hisparse_c8()
    fmt = ops["QSAKVCacheFormat"].MXFP8_C8
    heads, head_dim = 1, 192
    codes = torch.zeros((128, heads, head_dim), dtype=torch.uint8)
    key_scale = torch.full((128, heads, head_dim // 32), 129, dtype=torch.uint8)
    packed = ops["_pack_c8_components"](fmt, codes, codes, key_scale).view(torch.bfloat16)[None]
    static_scale = torch.arange(head_dim).to(torch.uint8)
    layer = SimpleNamespace(
        qsa_kv_format=fmt, num_kv_heads=heads, head_dim=head_dim, attn=SimpleNamespace(v_cache_scale=static_scale)
    )

    def dynamic_mx_quant(query, dst_type):
        query_scale = torch.full((*query.shape[:-1], head_dim // 64, 2), 127, dtype=torch.uint8)
        return torch.zeros_like(query, dtype=torch.uint8).view(dst_type), query_scale

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_mx_quant=dynamic_mx_quant))

    def attention(query, keys, values, compact, table, req_ids, positions, seq_lens, output, **kw):
        assert query.dtype == keys.dtype == values.dtype == torch.float8_e4m3fn
        assert kw["q_scale"].shape == (1, 2, 3, 2)
        assert kw["k_scale"].shape == (1, 128, 1, 3, 2)
        assert kw["v_scale"].shape == (1, 2, 1, head_dim, 2)
        assert kw["v_scale"].is_contiguous()
        assert torch.all(kw["k_scale"].view(torch.uint8) == 129)
        torch.testing.assert_close(kw["v_scale"].view(torch.uint8)[0, 1, 0, :, 1], static_scale)
        return output

    monkeypatch.setitem(ops, "qsa_gbsa_attention", attention)
    query = torch.zeros((1, 2, head_dim), dtype=torch.bfloat16)
    output = torch.empty_like(query)
    result = ops["attend_staged_qsa_c8"](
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
