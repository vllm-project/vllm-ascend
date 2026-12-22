# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device import hardware_profile
from vllm_ascend.hisparse import cache_ops
from vllm_ascend.models.qwen4_exp import hisparse, hisparse_c8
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
        (77, "mxfp8", [77]),
        (129, "mxfp8", [128, 1]),
        (63, "mxfp8", [63]),
        (77, "other_head_dim", [32, 32, 13]),
        (77, "other_width", [32, 32, 13]),
        (77, "unsupported_cache", [32, 32, 13]),
    ],
)
def test_resolved_chunk_size_requires_supported_fused_c8_layout(monkeypatch, rows, variant, expected):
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


@pytest.fixture
def mxfp8_layer(monkeypatch):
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
        codes = tensor.to(torch.uint8)
        scale = (codes[..., :8] + 129).unflatten(-1, (4, 2))
        return codes.view(dst_type), scale

    def quantize_value(tensor, reciprocal, offset, dst_type, axis, div_mode):
        assert reciprocal is layer.v_cache_scale_reciprocal
        return (tensor.to(torch.uint8) + 7).view(dst_type)

    monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", dynamic_mx_quant, raising=False)
    monkeypatch.setattr(torch_npu, "npu_quantize", quantize_value, raising=False)
    return layer


def test_staged_mxfp8_attention_reconstructs_native_scales(monkeypatch, mxfp8_layer):
    layer = mxfp8_layer
    heads, head_dim = layer.num_kv_heads, layer.head_dim
    static_scale = layer.attn.v_cache_scale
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


def test_resident_mxfp8_masks_padded_and_out_of_range_writes(mxfp8_layer):
    pages = torch.tensor([[3, 1], [4, 2], [0, 5]], dtype=torch.int32)
    storage = torch.empty((6, 128, 272), dtype=torch.bfloat16)
    native = hisparse_c8.bind_resident_qsa_c8(mxfp8_layer, storage, pages, 130)
    metadata = SimpleNamespace(
        num_reqs=3,
        num_actual_tokens=8,
        req_id_per_token=torch.tensor([0, 0, 1, 2, 2, 2, -1, 3], dtype=torch.int32),
        slot_mapping=torch.arange(9, 17),
    )
    indexer = SimpleNamespace(
        logical_positions=torch.tensor([129, 4, 5, 0, -1, 130, 3, 4], dtype=torch.int32),
        seq_lens=torch.tensor([130, 6, 1], dtype=torch.int32),
    )
    states = torch.tensor([2, -1, 1], dtype=torch.int32)
    device_slots = torch.tensor([641, -1, 10, 512, 12, 13, 14, 15], dtype=torch.int32)
    batch = hisparse_c8.prepare_resident_qsa_c8(native, metadata, indexer, states, device_slots)
    # Only the HiSparse device table addresses valid K/V. Host slots differ.
    assert batch.slots.tolist() == [641, -1, -1, 512, -1, -1, -1, -1]
    assert batch.seq_lens.tolist() == [130, 0, 1]
    assert batch.table[[0, 2]].tolist() == [[0, 5], [4, 2]]


@pytest.mark.parametrize("offset", [0, 1])
def test_resident_mxfp8_mtp2_reads_physical_pages_after_reorder(monkeypatch, mxfp8_layer, offset):
    layer = mxfp8_layer
    layer._resident_qsa_limit = 150
    step_states = torch.tensor([-1] * offset + [1, 0], dtype=torch.int32)
    states = step_states[offset:]
    table = torch.tensor([[5, 2], [3, 1]] + [[0, 0]] * offset, dtype=torch.int32)
    # Reserve the actual A5 TP2 stride. A neighbouring layer occupies the
    # region before our view and padding follows the four native planes.
    pool = torch.full((6, 887808), 99, dtype=torch.uint8)
    start = 544 * 128
    storage = pool[:, start : 2 * start].view(torch.bfloat16).unflatten(1, (128, 272))
    step_slots = torch.full((offset * 3 + 6,), -1, dtype=torch.int32)
    slots = step_slots[offset * 3 :]
    layer.hisparse_cache = SimpleNamespace(
        forward=SimpleNamespace(request_offset=offset, token_offset=offset * 3),
        runtime=SimpleNamespace(request_state_indices=step_states),
        view=SimpleNamespace(cache=storage),
        block_table=table,
        slot_mapping=step_slots,
    )
    # The resident path must not require a packed write target or a resolver.
    layer.index_group = SimpleNamespace(prepare_for_batch=lambda *_: None)
    layer.indexer = SimpleNamespace(token_topk=8)
    selected = torch.tensor([[3, 0, -1, -1, -1]] * 6, dtype=torch.int32)
    query = torch.zeros((6, 2, 256), dtype=torch.bfloat16)
    writes = []

    def store_native(keys, values, scales, k_cache, v_cache, s_cache, dst, *, v_scale, v_scale_cache):
        page, offset = dst // 128, dst % 128
        writes.append(dst.tolist())
        for cache, rows in ((k_cache, keys), (v_cache, values), (s_cache, scales)):
            cache.view(torch.uint8)[page, offset] = rows.view(torch.uint8)
        assert v_scale is layer.attn.v_cache_scale
        v_scale_cache.view(torch.uint8)[page.unique()] = v_scale.view(1, 1, 256, 1).expand(2, 1, 256, 2)

    def read_pages(query, keys, values, compact, mapped, req_ids, positions, seq_lens, output, **kw):
        assert compact.data_ptr() == selected.data_ptr()
        assert mapped.tolist() == table[states].tolist()
        assert kw["k_scale"].shape == (6, 128, 1, 4, 2)
        assert kw["v_scale"].shape == (6, 2, 1, 256, 2)
        for plane, offset in zip((keys, values, kw["k_scale"], kw["v_scale"]), (0, 32768, 65536, 66560)):
            assert plane.data_ptr() == storage.data_ptr() + offset
            assert plane.stride(0) == pool.stride(0)
        page = mapped[req_ids, positions // 128]
        output.copy_(values.view(torch.uint8)[page, positions % 128])
        return output

    monkeypatch.setattr(hisparse_c8, "store_qsa_mxfp8_kv", store_native)
    monkeypatch.setattr(hisparse_c8, "qsa_gbsa_attention", read_pages)

    def step(positions, first_code, expected_slots):
        metadata = SimpleNamespace(
            num_reqs=2,
            num_actual_tokens=6,
            resident_batch=None,
            req_id_per_token=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32),
            slot_mapping=torch.arange(10, 16),
        )
        slots.copy_(torch.tensor(expected_slots))
        pos = torch.tensor(positions, dtype=torch.int32)
        side = SimpleNamespace(logical_positions=pos, seq_lens=pos[2::3] + 1)
        key = torch.arange(first_code, first_code + 6, dtype=torch.bfloat16).view(6, 1, 1).expand(6, 1, 256)
        output = torch.empty_like(query)
        hisparse.run_qsa_hisparse(layer, metadata, side, selected, query, key, key + 10, output)
        assert writes == [expected_slots]
        writes.clear()
        torch.testing.assert_close(output, (key + 17).expand_as(query))
        native = layer._resident_qsa_c8
        assert native.pages is table
        torch.testing.assert_close(native.value_scale.view(torch.uint8)[5, 1, 0, :, 1], layer.attn.v_cache_scale)
        live = native.key_scale[slots // 128, slots % 128, 0, 0]
        torch.testing.assert_close(live, key[:, 0, 0].to(torch.uint8) + 129)

    step([127, 128, 129, 63, 64, 65], 1, [511, 128, 129, 703, 704, 705])
    # Reject both speculative tokens, compact the batch and replace the
    # second page in place. Neither the old page nor accepted rows may change.
    states.copy_(torch.tensor([0, 1]))
    table[1, 1] = 4
    step([64, 65, 66, 128, 129, 130], 21, [704, 705, 706, 512, 513, 514])
    keys = layer._resident_qsa_c8.key.view(torch.uint8)
    assert keys[3, 127, 0, 0] == 1 and keys[5, 63, 0, 0] == 4
    assert keys[1, :2, 0, 0].tolist() == [2, 3]
    assert keys[4, :3, 0, 0].tolist() == [24, 25, 26]
    assert keys[5, 64:67, 0, 0].tolist() == [21, 22, 23]
    assert (pool[:, :start] == 99).all() and (pool[:, start + 67584 :] == 99).all()
