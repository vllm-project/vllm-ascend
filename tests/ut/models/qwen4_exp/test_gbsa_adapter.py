from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import load_cpu_preparation
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.models.qwen4_exp import gbsa
from vllm_ascend.models.qwen4_exp.qsa import AscendQSABackend
from vllm_ascend.worker.v2.attn_utils import create_cache_component_views


@pytest.fixture
def gbsa_ops(monkeypatch):
    metadata = Mock(return_value=torch.empty(0))
    attention = Mock(
        side_effect=lambda query, *a, **kw: (torch.zeros_like(query, dtype=torch.bfloat16), torch.empty(0))
    )
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", metadata)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", attention)
    return metadata, attention


def test_int8_gbsa_masks_padding_even_with_positive_kv_length(monkeypatch):
    query = torch.ones(2, 2, 256, dtype=torch.bfloat16)
    cache = torch.zeros(1, 128, 1, 256, dtype=torch.int8)
    indices = torch.zeros(2, 4, dtype=torch.int32)
    table = torch.zeros(2, 1, dtype=torch.int32)
    lengths = torch.tensor([8, 8], dtype=torch.int32)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", Mock(return_value=(query, None)))
    monkeypatch.setattr(gbsa, "quantize_qsa_query", lambda q: (q.to(torch.int8), torch.ones(q.shape[:2])))
    monkeypatch.setattr(
        gbsa, "prepare_qsa_gbsa_inputs", Mock(return_value=(indices[:, None], table, lengths, None, table))
    )
    output = gbsa.qsa_gbsa_attention(
        query,
        cache,
        cache,
        indices,
        table,
        torch.arange(2),
        torch.tensor([7, -1]),
        lengths,
        torch.empty_like(query),
        prepared_metadata=torch.empty(0),
        k_scale=torch.ones(1, 1, 128),
        v_scale=torch.ones(1, 256),
        p_scale=torch.ones(1),
    )
    torch.testing.assert_close(output[0], query[0])
    assert not output[1].any()


def _make_qsa_kernel_page_cache(
    backing: torch.Tensor,
    *,
    dtype: torch.dtype,
    num_blocks: int,
    manager_block_size: int,
    kernel_block_size: int,
    num_kv_heads: int,
    head_size: int,
    head_size_v: int,
    storage_offset: int,
    block_stride: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build interleaved [K, V] kernel-page views via production AscendQSABackend helpers."""
    spec = FullAttentionSpec(
        block_size=manager_block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        head_size_v=head_size_v,
        dtype=dtype,
    )
    shapes, dtypes = AscendQSABackend.get_runtime_shapes_and_dtypes(
        spec,
        num_blocks,
        kernel_block_size=kernel_block_size,
    )
    kernel_pages = manager_block_size // kernel_block_size
    assert block_stride % kernel_pages == 0
    raw = backing[storage_offset : storage_offset + num_blocks * block_stride]
    key, value = create_cache_component_views(raw, shapes, dtypes, block_stride // kernel_pages)
    return key, value


@pytest.mark.parametrize(("heads", "hnd"), [(1, False), (1, True), (2, False), (2, True)])
def test_mxfp8_operator_attributes(gbsa_ops, heads, hnd):
    query = torch.empty(1, 12, 256, dtype=torch.float8_e4m3fn)
    axes = (heads, 128) if hnd else (128, heads)
    groups = (heads, 2) if hnd else (2, heads)
    keys = torch.empty(2, *axes, 256, dtype=query.dtype)
    scale = torch.float8_e8m0fnu
    gbsa.qsa_gbsa_attention(
        query,
        keys,
        keys,
        torch.tensor([[0, -1, -1, -1]], dtype=torch.int32),
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.empty_like(query, dtype=torch.bfloat16),
        q_scale=torch.empty(1, 12, 4, 2, dtype=scale),
        k_scale=torch.empty(2, *axes, 4, 2, dtype=scale),
        v_scale=torch.empty(2, *groups, 256, 2, dtype=scale),
    )
    for op in gbsa_ops:
        op.assert_called_once()
        assert op.call_args.kwargs["layout_kv"] == ("PA_BNBD" if hnd else "PA_BBND")
        assert op.call_args.kwargs["quant_mode"] == 6
        assert op.call_args.kwargs["mask_mode"] == 1


@pytest.mark.parametrize("hnd", [False, True])
def test_mxfp8_accepts_non_contiguous_aligned_scales_and_rejects_unaligned(gbsa_ops, hnd):
    query = torch.empty(1, 12, 256, dtype=torch.float8_e4m3fn)
    axes = (1, 128) if hnd else (128, 1)
    groups = (1, 2) if hnd else (2, 1)
    scale = torch.float8_e8m0fnu
    stride_ok = 67584  # 132 * 512 bytes (MXFP8 block-packed kernel page stride)
    backing = torch.empty(2 * stride_ok, dtype=torch.uint8)
    keys = backing.view(torch.float8_e4m3fn).as_strided((2, *axes, 256), (stride_ok, 256, 256, 1))
    k_scale = backing.view(scale).as_strided((2, *axes, 4, 2), (stride_ok, 8, 8, 2, 1), storage_offset=65536)
    v_scale = backing.view(scale).as_strided((2, *groups, 256, 2), (stride_ok, 512, 512, 2, 1), storage_offset=66560)
    assert not k_scale.is_contiguous() and not v_scale.is_contiguous()
    gbsa.qsa_gbsa_attention(
        query,
        keys,
        keys,
        torch.tensor([[0, -1, -1, -1]], dtype=torch.int32),
        torch.tensor([[0, 1]], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        torch.empty_like(query, dtype=torch.bfloat16),
        q_scale=torch.empty(1, 12, 4, 2, dtype=scale),
        k_scale=k_scale,
        v_scale=v_scale,
    )
    gbsa_ops[0].assert_called_once()

    # CANN GBSA requires vDequantScale stride(0) aligned to 512 bytes (EZ0028).
    stride_bad = 65792  # +256B unaligned
    bad_backing = torch.empty(2 * stride_bad, dtype=torch.uint8)
    bad_v_scale = bad_backing.view(scale).as_strided((2, *groups, 256, 2), (stride_bad, 512, 512, 2, 1))
    with pytest.raises(ValueError, match="512 bytes"):
        gbsa.qsa_gbsa_attention(
            query,
            keys,
            keys,
            torch.tensor([[0, -1, -1, -1]], dtype=torch.int32),
            torch.tensor([[0, 1]], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([3], dtype=torch.int32),
            torch.tensor([4], dtype=torch.int32),
            torch.empty_like(query, dtype=torch.bfloat16),
            q_scale=torch.empty(1, 12, 4, 2, dtype=scale),
            k_scale=k_scale,
            v_scale=bad_v_scale,
        )


@pytest.mark.parametrize("group_ids", [(0, 1), (31, 32), (95, 96)])
@pytest.mark.parametrize("storage_page_size", [128, 384, 768])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tail_tokens", range(4))
def test_qsa_gbsa_uses_kernel_paged_cache(gbsa_ops, dtype, tail_tokens, storage_page_size, group_ids):
    calls = []

    def metadata(indices, counts, query_heads, kv_heads, head_dim, block_shape, **kwargs):
        assert block_shape == [1, 4]
        assert head_dim == 128
        assert kwargs["residual_block_mode"] == 1
        assert kwargs["seqused_kv"].tolist() == [sequence_length]
        return torch.empty(0)

    def attention(query, keys, values, indices, counts, block_shape, **kwargs):
        calls.append((keys.data_ptr(), values.data_ptr(), kwargs["block_table"].clone()))
        results = []
        for row in range(query.shape[0]):
            explicit = indices[0, row, : counts[0, row]].tolist()
            sequence_length = int(kwargs["seqused_kv"][row])
            selected_tokens: list[int] = []
            for block in explicit:
                selected_tokens.extend(token for token in range(block * 4, block * 4 + 4) if token < sequence_length)
            selected_tokens.extend(range(sequence_length // 4 * 4, sequence_length))
            table = kwargs["block_table"][row]
            physical = table[torch.tensor(selected_tokens) // 128].long()
            offsets = torch.tensor(selected_tokens) % 128
            selected_keys = keys[physical, offsets].float().repeat_interleave(2, dim=1)
            selected_values = values[physical, offsets].float().repeat_interleave(2, dim=1)
            scores = torch.einsum("hd,shd->hs", query[row].float(), selected_keys)
            probabilities = (scores / 128**0.5).softmax(-1)
            results.append(torch.einsum("hs,shd->hd", probabilities, selected_values))
        return torch.stack(results).to(query.dtype), torch.empty(0)

    gbsa_ops[0].side_effect = metadata
    gbsa_ops[1].side_effect = attention

    torch.manual_seed(42 + tail_tokens)
    query = torch.randn(1, 4, 128, dtype=dtype)
    keys = torch.randn(3, storage_page_size, 2, 128, dtype=dtype)
    values = torch.randn_like(keys)
    sequence_length = (max(group_ids) + 1) * 4 + tail_tokens
    logical_blocks = (sequence_length + storage_page_size - 1) // storage_page_size
    manager_table = torch.tensor([[(index + 2) % 3 for index in range(logical_blocks)]], dtype=torch.int32)
    subpages = storage_page_size // 128
    block_table = (manager_table.unsqueeze(-1) * subpages + torch.arange(subpages)).flatten(1).to(torch.int32)
    seq_lens = torch.tensor([sequence_length], dtype=torch.int32)
    groups = torch.tensor(group_ids, dtype=torch.int32)
    tail = torch.arange(sequence_length - tail_tokens, sequence_length, dtype=torch.int32)
    compact_indices = torch.cat((groups, tail, torch.full((3 - tail_tokens,), -1, dtype=torch.int32))).view(1, -1)
    output = torch.empty_like(query)

    # Aligned storage is contiguous [K128,V128] pairs. MRV2 IDs stay unchanged.
    dtype_size = keys.element_size()
    page_bytes = 128 * 2 * 128 * dtype_size
    block_stride = subpages
    backing = torch.zeros(3 * block_stride * 2 * page_bytes, dtype=torch.int8)
    input_keys, input_values = _make_qsa_kernel_page_cache(
        backing,
        dtype=dtype,
        num_blocks=3,
        manager_block_size=storage_page_size,
        kernel_block_size=128,
        num_kv_heads=2,
        head_size=128,
        head_size_v=128,
        storage_offset=0,
        block_stride=block_stride * 2 * page_bytes,
    )
    for manager in range(3):
        for subpage in range(subpages):
            page = manager * block_stride + subpage
            input_keys[page].copy_(keys[manager, subpage * 128 : (subpage + 1) * 128])
            input_values[page].copy_(values[manager, subpage * 128 : (subpage + 1) * 128])
    input_table = block_table

    result = gbsa.qsa_gbsa_attention(
        query,
        input_keys,
        input_values,
        compact_indices,
        input_table,
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([sequence_length - 1], dtype=torch.int32),
        seq_lens,
        output,
    )

    assert result is output
    selected_tokens = [token for group in group_ids for token in range(group * 4, group * 4 + 4)]
    selected_tokens.extend(range(sequence_length - tail_tokens, sequence_length))
    tokens = torch.tensor(selected_tokens)
    physical = manager_table[0, tokens // storage_page_size].long()
    offsets = tokens % storage_page_size
    ref_keys = keys[physical, offsets].float().repeat_interleave(2, dim=1)
    ref_values = values[physical, offsets].float().repeat_interleave(2, dim=1)
    scores = torch.einsum("hd,shd->hs", query[0].float(), ref_keys) / 128**0.5
    expected_output = torch.einsum("hs,shd->hd", scores.softmax(-1), ref_values).to(dtype)
    torch.testing.assert_close(output[0], expected_output)
    assert calls[0][0] == input_keys.data_ptr()
    assert calls[0][1] == input_values.data_ptr()
    expected = manager_table.unsqueeze(-1) * block_stride + torch.arange(subpages)
    torch.testing.assert_close(calls[0][2], expected.flatten(1).to(torch.int32))


def test_qsa_gbsa_reuses_step_zero_mtp_tail(gbsa_ops):
    query = torch.randn(4, 4, 128, dtype=torch.bfloat16)
    keys = torch.randn(2, 128, 2, 128, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    compact_indices = torch.tensor([[24, 25, 100, 101, -1]] * 4, dtype=torch.int32)
    output = torch.empty_like(query)

    gbsa.qsa_gbsa_attention(
        query,
        keys,
        values,
        compact_indices,
        torch.tensor([[0]], dtype=torch.int32),
        torch.tensor([0, 0, 0, 0], dtype=torch.int32),
        torch.tensor([101, 102, 103, 104], dtype=torch.int32),
        torch.tensor([105], dtype=torch.int32),
        output,
    )

    call = gbsa_ops[0].call_args
    indices, counts = call.args[:2]
    visible_lengths = call.kwargs["seqused_kv"]
    assert visible_lengths.tolist() == [102, 102, 102, 102]
    assert counts[0].tolist() == [1, 1, 1, 1]
    assert indices[0, :, :2].tolist() == [[24, 25]] * 4


@pytest.mark.parametrize("tail", range(4))
def test_qsa_gbsa_preserves_all_512_groups_with_implicit_tail(gbsa_ops, tail):
    tail_indices = torch.arange(2048, 2048 + tail, dtype=torch.int32)
    compact_indices = torch.cat(
        (
            torch.arange(512, dtype=torch.int32),
            tail_indices,
            torch.full((3 - tail,), -1, dtype=torch.int32),
        )
    ).view(1, -1)
    query = torch.randn(1, 4, 128, dtype=torch.bfloat16)
    keys = torch.randn(17, 128, 2, 128, dtype=torch.bfloat16)
    values = torch.randn_like(keys)

    gbsa.qsa_gbsa_attention(
        query,
        keys,
        values,
        compact_indices,
        torch.arange(17, dtype=torch.int32).view(1, -1),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([2047 + tail], dtype=torch.int32),
        torch.tensor([2048 + tail], dtype=torch.int32),
        torch.empty_like(query),
    )

    call = gbsa_ops[0].call_args
    indices, counts = call.args[:2]
    visible_lengths = call.kwargs["seqused_kv"]
    assert indices.shape == (2, 1, 512)
    assert visible_lengths.tolist() == [2048 + tail]
    assert counts[:, 0].tolist() == [512, 512]
    assert indices[0, 0].tolist() == list(range(512))


def test_gbsa_uses_cann_transformer_op_api_without_bundled_sources():
    root = Path(__file__).resolve().parents[4]
    bundled_source = root / "csrc/attention/generic_block_sparse_attention"
    binding = (root / "csrc/torch_binding.cpp").read_text()
    loader = (root / "csrc/aclnn_torch_adapter/op_api_common.h").read_text()

    assert not bundled_source.exists()
    assert "EXEC_NPU_CMD(aclnnGenericBlockSparseAttentionMetadata," in binding
    assert '"npu_generic_block_sparse_attention_metadata(' in binding
    assert 'return "libopapi_transformer.so";' in loader


@pytest.mark.parametrize("manager_block_size", [128, 384, 896])
@pytest.mark.parametrize("head_size", [64, 128])
def test_kernel_page_views_preserve_packed_addresses(manager_block_size, head_size):
    kernel_size, heads, num_blocks = 128, 1, 3
    page_bytes = kernel_size * heads * head_size * 2
    manager_bytes = manager_block_size * heads * head_size * 2
    block_stride = 2 * manager_bytes
    backing = torch.zeros(num_blocks * block_stride + 32, dtype=torch.int8)
    cache = _make_qsa_kernel_page_cache(
        backing,
        dtype=torch.float16,
        num_blocks=num_blocks,
        manager_block_size=manager_block_size,
        kernel_block_size=kernel_size,
        num_kv_heads=heads,
        head_size=head_size,
        head_size_v=head_size,
        storage_offset=32,
        block_stride=block_stride,
    )
    key, value = cache
    factor = manager_block_size // kernel_size
    manager_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
    virtual_table = (manager_table.unsqueeze(-1) * factor + torch.arange(factor)).flatten(1)
    slots = torch.tensor(
        [
            0,
            127,
            manager_block_size - 1,
            manager_block_size,
            3 * manager_block_size - 1,
            -1,
            3 * manager_block_size + 17,
        ]
    )
    physical = virtual_table
    assert key.shape[1] == value.shape[1] == kernel_size
    assert key.untyped_storage().data_ptr() == backing.untyped_storage().data_ptr()
    for logical_page, physical_page in zip(virtual_table[0].tolist(), physical[0].tolist(), strict=True):
        manager, subpage = divmod(logical_page, factor)
        expected = 32 + manager * block_stride + subpage * 2 * page_bytes
        assert key[physical_page].data_ptr() - backing.data_ptr() == expected
        assert value[physical_page].data_ptr() - backing.data_ptr() == expected + page_bytes
    # The unchanged store kernel consumes already-physical token slots.
    physical_slots = slots[:5]
    blocks, offsets = physical_slots // kernel_size, physical_slots % kernel_size
    actual_offsets = (blocks * key.stride(0) + offsets * key.stride(1)) * 2
    expected_offsets = torch.tensor(
        [
            (slot // manager_block_size) * block_stride
            + ((slot % manager_block_size) // kernel_size) * 2 * page_bytes
            + (slot % kernel_size) * head_size * 2
            for slot in slots[:5].tolist()
        ]
    )
    torch.testing.assert_close(actual_offsets, expected_offsets)
    # Writes to the final subpage of block 2 must not alter block 0 or 1.
    last_page = 2 * (block_stride // (2 * page_bytes)) + factor - 1
    key[last_page].fill_(3)
    value[last_page].fill_(7)
    assert torch.count_nonzero(backing[32 : 32 + 2 * block_stride]) == 0
    k_start = 32 + 2 * block_stride + (factor - 1) * 2 * page_bytes
    torch.testing.assert_close(
        backing[k_start : k_start + page_bytes].view(torch.float16),
        torch.full((page_bytes // 2,), 3, dtype=torch.float16),
    )


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_whole_page_kernel_pairs_reuse_mrv2_ids(num_kv_heads):
    # TP8/TP4 local KV geometry: seven 128-token pairs fill each manager
    # page, including the page shared with the corresponding GDN states.
    manager_size, kernel_size, num_blocks, head_size = 896, 128, 3, 128
    page_bytes = kernel_size * num_kv_heads * head_size * 2
    manager_bytes = 7 * 2 * page_bytes
    backing = torch.zeros(num_blocks * manager_bytes, dtype=torch.int8)
    keys, values = _make_qsa_kernel_page_cache(
        backing,
        dtype=torch.bfloat16,
        num_blocks=num_blocks,
        manager_block_size=manager_size,
        kernel_block_size=kernel_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        head_size_v=head_size,
        storage_offset=0,
        block_stride=manager_bytes,
    )
    assert keys.shape == values.shape == (21, 128, num_kv_heads, 128)
    assert keys.stride(0) * keys.element_size() == 2 * page_bytes
    assert values.data_ptr() - keys.data_ptr() == page_bytes
    # Cross a manager boundary: K6,V6 must be followed immediately by K7,V7.
    keys[6].fill_(3)
    values[6].fill_(5)
    keys[7].fill_(7)
    values[7].fill_(9)
    for page, value in ((12, 3), (13, 5), (14, 7), (15, 9)):
        torch.testing.assert_close(
            backing[page * page_bytes : (page + 1) * page_bytes].view(torch.bfloat16),
            torch.full((page_bytes // 2,), value, dtype=torch.bfloat16),
        )
    # The existing MRV2 IDs and token slots address these interleaved views.
    block_ids = torch.tensor([6, 7, 13, 14, 20])
    slots = torch.tensor([895, 896, 1791, 1792, 2687])
    torch.testing.assert_close(slots // kernel_size, block_ids)
    for slot in slots.tolist():
        page, token = divmod(slot, kernel_size)
        expected = page * 2 * page_bytes + token * num_kv_heads * head_size * 2
        assert keys[page, token].data_ptr() - backing.data_ptr() == expected


def test_qsa_gbsa_validates_packed_query_boundaries_and_max_len(gbsa_ops):
    fn = gbsa.qsa_gbsa_attention
    query = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    keys = torch.randn(2, 128, 2, 128, dtype=torch.bfloat16)
    indices = torch.tensor([[0, -1, -1, -1, -1]] * 3, dtype=torch.int32)
    args = (
        query,
        keys,
        keys,
        indices,
        torch.tensor([[0], [1]], dtype=torch.int32),
        torch.tensor([0, 0, 1], dtype=torch.int32),
        torch.tensor([1, 2, 0], dtype=torch.int32),
        torch.tensor([3, 1], dtype=torch.int32),
        torch.empty_like(query),
    )

    with pytest.raises(ValueError, match="int64"):
        fn(*args, query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32), max_query_len=2)
    with pytest.raises(ValueError, match="max_query_len"):
        fn(*args, query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int64))
    with pytest.raises(ValueError, match="positive"):
        fn(*args, query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int64), max_query_len=0)

    # Seven live requests replay an eight-row single-token draft graph.
    offsets = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 7], dtype=torch.int64)
    lengths = torch.tensor([1] * 7 + [0], dtype=torch.int32)
    query = torch.zeros(8, 4, 128, dtype=torch.bfloat16)
    fn(
        query,
        keys,
        keys,
        indices[:1].expand(8, -1).contiguous(),
        torch.zeros(8, 1, dtype=torch.int32),
        torch.arange(8, dtype=torch.int32),
        lengths - 1,
        lengths,
        torch.empty_like(query),
        query_start_loc=offsets,
        max_query_len=1,
    )
    metadata, _ = gbsa_ops
    metadata.assert_called_once()
    torch.testing.assert_close(metadata.call_args.kwargs["cu_seqlens_q"], torch.arange(9))
    torch.testing.assert_close(metadata.call_args.kwargs["seqused_kv"], lengths)


def test_mxfp8_packed_query_length_dispatch(gbsa_ops, monkeypatch):
    # Execute the preparation kernel via the CPU interpreter. Observe which buffer reaches GBSA.
    prepare = Mock(wraps=gbsa.prepare_qsa_gbsa_inputs)
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", prepare)
    keys = torch.empty(2, 128, 1, 256, dtype=torch.float8_e4m3fn)
    scale = torch.float8_e8m0fnu

    def run(offsets, rows, supplied=None):
        query = torch.empty(rows, 12, 256, dtype=keys.dtype)
        gbsa.qsa_gbsa_attention(
            query,
            keys,
            keys,
            torch.full((rows, 5), -1, dtype=torch.int32),
            torch.tensor([[0], [1]], dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int32),
            torch.arange(rows, dtype=torch.int32),
            torch.tensor([1, 0], dtype=torch.int32),
            torch.empty_like(query, dtype=torch.bfloat16),
            query_start_loc=offsets,
            max_query_len=2,
            used_q=supplied,
            q_scale=torch.empty(rows, 12, 4, 2, dtype=scale),
            k_scale=torch.empty(2, 128, 1, 4, 2, dtype=scale),
            v_scale=torch.empty(2, 2, 1, 256, 2, dtype=scale),
        )
        return prepare.call_args.kwargs.get("used_q_out"), gbsa_ops[1].call_args.kwargs["seqused_q"]

    offsets = torch.tensor([0, 2, 2])
    written, used = run(offsets, 2)
    assert written is used and used.tolist() == [1, 0]
    supplied = torch.tensor([0, 0], dtype=torch.int32)
    written, used = run(offsets, 2, supplied)
    assert written is None and used is supplied
    # No writer for the second request, or offsets incompatible with contiguous loads.
    for boundaries, rows in [(torch.tensor([0, 1, 1]), 1), (torch.tensor([0, 9, 2, 9, 2])[::2], 2)]:
        written, used = run(boundaries, rows)
        assert written is None and used.tolist() == [1, 0]
