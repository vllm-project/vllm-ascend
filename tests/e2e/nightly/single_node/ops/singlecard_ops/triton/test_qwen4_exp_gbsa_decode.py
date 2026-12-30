# SPDX-License-Identifier: Apache-2.0
"""Compare fixed-width GBSA decode metadata against the adapter's PyTorch path."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

from vllm_ascend.models.qwen4_exp import input_adapter
from vllm_ascend.models.qwen4_exp.c8_formats import QSAKVCacheFormat
from vllm_ascend.ops.triton.qwen4_exp.gbsa_decode import prepare_decode_counts
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO


@pytest.mark.parametrize(
    "rows,heads,dtype,stride,with_mask",
    [
        (1, 1, torch.int32, 1, True),
        (13, 2, torch.int64, 1, True),
        (64, 4, torch.int32, 1, False),
        (65, 2, torch.int64, 2, True),
        (2048, 8, torch.int32, 1, True),
        (2049, 9, torch.int64, 1, False),
        (8193, 17, torch.int32, 2, True),
        (13, 2, torch.int16, 2, False),
        (65, 1, torch.int8, 1, True),
    ],
)
def test_decode_counts(rows, heads, dtype, stride, with_mask):
    indices = torch.tensor([-1, 0, 1, 1, 1, 2, 2, -1], dtype=dtype).repeat((rows + 7) // 8)[:rows]
    positions = torch.tensor([-1, 4, 2, 3, 4, 131071, 7, 15], dtype=torch.int64).repeat((rows + 7) // 8)[:rows]
    lengths = torch.tensor([0, 4, min(131072, torch.iinfo(dtype).max), 9], dtype=dtype)

    def to_device(x):
        return x.repeat_interleave(stride).npu()[::stride]

    counts, mask = prepare_decode_counts(
        to_device(indices), to_device(positions), to_device(lengths), heads, 16, with_mask=with_mask
    )
    selected = lengths[indices.long()]
    visible = torch.minimum((positions + 1).clamp_min(0), selected).int()
    expected = (visible // GBSA_COMPRESS_RATIO).clamp_max(16)
    torch.testing.assert_close(counts.cpu(), expected.expand(heads, -1))
    if with_mask:
        torch.testing.assert_close(mask.cpu(), ((positions >= 0) & (selected > 0)).view(-1, 1, 1))
    else:
        assert mask is None


def test_decode_counts_preserves_wide_request_indices():
    indices = torch.tensor([2**32, -1, -5, 0, 3], dtype=torch.int64, device="npu")
    positions = torch.full((5,), 15, dtype=torch.int64, device="npu")
    lengths = torch.tensor([16, 0, 8], dtype=torch.int64, device="npu")
    counts, mask = prepare_decode_counts(indices, positions, lengths, 1, 16)
    torch.testing.assert_close(counts.cpu(), torch.tensor([[0, 2, 0, 4, 0]], dtype=torch.int32))
    torch.testing.assert_close(mask.cpu().flatten(), torch.tensor([False, True, False, True, False]))


def test_decode_counts_fallback():
    rows = torch.zeros(2049, device="npu", dtype=torch.int32)
    for x in (rows[:0], rows[:1].float(), rows[:1].bool(), rows[:1].reshape(1, 1)):
        assert prepare_decode_counts(x, x, rows, 1, 16) is None
    assert prepare_decode_counts(rows[:1], rows[:1], rows, 0, 16) is None
    assert prepare_decode_counts(rows[:2], rows[:1], rows, 1, 16) is None


def test_adapter_refreshes_c8_mask_in_place(monkeypatch):
    adapter = object.__new__(input_adapter.Qwen4ExpPreparedInputAdapter)
    adapter._graph_query_offsets = {}
    adapter._metadata_buffers = {}
    layer = SimpleNamespace(
        indexer=SimpleNamespace(token_topk=64, compress_ratio=GBSA_COMPRESS_RATIO),
        kv_cache=[object()],
        num_heads=4,
        head_dim=128,
    )
    main = SimpleNamespace(
        num_actual_tokens=4,
        max_query_len=2,
        block_table=torch.zeros((2, 8), dtype=torch.int32, device="npu"),
        qsa_graph_query_offsets=torch.tensor([0, 2, 4], dtype=torch.int64, device="npu"),
    )
    raw = SimpleNamespace(
        token_to_req=torch.tensor([0, 0, 1, -1], dtype=torch.int64, device="npu"),
        logical_positions=torch.tensor([7, 8, 3, -1], dtype=torch.int64, device="npu"),
        seq_lens=torch.tensor([9, 4], dtype=torch.int32, device="npu"),
    )
    seen = []

    def metadata(indices, counts, *args, **kwargs):
        seen.append(counts.cpu())
        return counts.flatten().clone()

    monkeypatch.setattr(input_adapter, "resolve_qsa_kv_layout", lambda cache: (1, "PA_BNBD"))
    monkeypatch.setattr(input_adapter, "generic_block_sparse_attention_metadata", metadata)
    pointers = None
    for last_length, padding_position, expected_counts, expected_mask in [
        (4, -1, [2, 2, 1, 0], [True, True, True, False]),
        (0, 3, [2, 2, 0, 0], [True, True, False, False]),
    ]:
        raw.seq_lens[-1] = last_length
        raw.logical_positions[-1] = padding_position
        adapter._prepare_gbsa(
            layer,
            main,
            raw,
            full_graph=True,
            kv_format=QSAKVCacheFormat.INT8_C8,
            prepared_this_step={},
        )
        torch.testing.assert_close(seen[-1], torch.tensor([expected_counts], dtype=torch.int32))
        torch.testing.assert_close(main.qsa_c8_has_visible.cpu().flatten(), torch.tensor(expected_mask))
        current = (main.qsa_c8_has_visible.data_ptr(), main.qsa_c8_gbsa_metadata.data_ptr())
        if pointers is not None:
            assert current == pointers
        pointers = current


@pytest.mark.parametrize(
    "requests,width,length", [(1, 1, 16384), (4, 1, 131072), (1, 4, 16384), (4, 4, 131072), (1, 4096, 131072)]
)
def test_bf16_metadata_uses_index_geometry(requests, width, length):
    rows, groups = requests * width, 512
    counts = torch.full((1, rows), groups, dtype=torch.int32, device="npu")
    lengths = torch.full((requests,), length, dtype=torch.int32, device="npu")
    offsets = torch.arange(0, rows + 1, width, dtype=torch.int64, device="npu")
    kwargs = dict(
        cu_seqlens_q=offsets,
        seqused_kv=lengths,
        max_seqlen_q=width,
        max_seqlen_kv=139264,
        softmax_precision=0,
        residual_block_mode=1,
    )
    shape = (1, rows, groups)

    def metadata(indices):
        return input_adapter.generic_block_sparse_attention_metadata(indices, counts, 4, 1, 256, [1, 4], **kwargs).cpu()

    reference = metadata(torch.zeros(shape, dtype=torch.int32, device="npu"))
    torch.testing.assert_close(metadata(torch.zeros(shape, dtype=torch.int32, device="npu")), reference, atol=0, rtol=0)
    for indices in [
        torch.randint(0, groups, shape, dtype=torch.int32, device="npu"),
        torch.full(shape, torch.iinfo(torch.int32).min, dtype=torch.int32, device="npu"),
        torch.empty(shape, dtype=torch.int32, device="npu"),
    ]:
        torch.testing.assert_close(metadata(indices), reference, atol=0, rtol=0)
