# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare Ling CSA prefill on A3 with the original per-head FP32 selector."""

from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401

import vllm_ascend.ops  # noqa: F401  # Register ops before attention/device imports.
from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolMetadata
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.bailing_moe_v3 import csa_prefill
from vllm_ascend.models.bailing_moe_v3 import indexer as csa

HEADS = 32
HEAD_DIM = 128
RATIO = 4
BUDGET = 2048


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires A3 Triton")
@pytest.mark.parametrize("shape", [(129, HEAD_DIM), (3840, HEADS, HEAD_DIM)])
@torch.inference_mode()
def test_ling_prefill_e4m3_matches_eager(shape):
    torch.npu.set_device(0)
    rng = torch.Generator().manual_seed(19)
    x = torch.randn(shape, generator=rng).bfloat16()
    rows = x.view(-1, HEAD_DIM)
    rows[0].zero_()
    rows[1] *= 2**-28
    rows[2] *= 2**10
    # Exercise both sides of the scale change and even/odd halfway cases.
    for row, peak in enumerate((446, 448, 450), start=3):
        rows[row, 0] = peak
        rows[row, 1:7] = torch.tensor([1.0625, -1.1875, 0.5 / 512, -1.5 / 512, 2.5 / 512, -0.0])
    x = x.npu()
    for matrix in (torch.eye(HEAD_DIM), torch.randn(HEAD_DIM, HEAD_DIM, generator=rng).sign()):
        rotation = matrix.npu()
        expected = csa._quantize(x, rotation)
        actual = csa._quantize(x, rotation, fused_prefill=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _random_e4m3(shape, rng):
    # Simulate the post-Hadamard values on CPU. A3 stores dequantized BF16.
    x = torch.randn(shape, generator=rng).bfloat16().float()
    scale = torch.exp2(torch.log2(x.abs().amax(-1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max).ceil())
    return ((x / scale).to(torch.float8_e4m3fn).float() * scale).bfloat16().npu()


def _reference(q, weights, cache, metadata, pages):
    keys = cache.index_select(0, metadata.block_table[0, :pages].long()).reshape(-1, HEAD_DIM).float()
    visible = metadata.positions + 1
    selected = []
    tile = max(1, min(128, csa._MAX_PREFILL_DOT_ELEMENTS // (HEADS * keys.shape[0])))
    for start in range(0, q.shape[0], tile):
        rows = slice(start, start + tile)
        scores = csa.csa_block_scores(q[rows], keys, weights[rows])
        selected.append(csa.csa_select_tokens(scores, visible[rows], RATIO, BUDGET))
    return torch.cat(selected)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires A3 LightningIndexerV2")
@pytest.mark.parametrize(
    ("length", "rows", "page_size", "padding", "tied"),
    [
        pytest.param(BUDGET + 129, 256, 160, 0, False, id="cross-token-budget"),
        pytest.param(4098, 256, 160, 0, True, id="prefer-earlier-groups-on-ties"),
        pytest.param(4097, 257, 32, 0, True, id="single-row-fp32-remainder"),
        pytest.param(7693, 259, 32, 0, False, id="short-final-remainder"),
        pytest.param(7680, 3840, 32, 0, False, id="tp0-prefill-chunk-two"),
        pytest.param(15360, 3840, 32, 0, False, id="tp0-prefill-chunk-four"),
        pytest.param(40959, 3840, 32, 0, False, id="tp0-40k-tail"),
        pytest.param(32771, 256, 160, 16, False, id="long-strided-cache"),
    ],
)
@torch.inference_mode()
def test_ling_csa_prefill_token_ids(monkeypatch, length, rows, page_size, padding, tied):
    torch.npu.set_device(0)
    rng = torch.Generator().manual_seed(31)
    pages = (length + RATIO * page_size - 1) // (RATIO * page_size)
    # Leave page zero unused and distribute the logical pages across physical gaps.
    table = (torch.randperm(pages + 2, generator=rng)[:pages] + 1).int().npu().unsqueeze(0)
    if page_size == 32:
        # A 640-token logical page spans five 128-token kernel pages.
        table = torch.nn.functional.pad(table, (0, 8195 - pages))
    storage_shape = (pages + 3, page_size + padding, 1, HEAD_DIM)
    storage = (
        torch.ones(storage_shape, dtype=torch.bfloat16, device="npu") if tied else _random_e4m3(storage_shape, rng)
    )
    cache = storage[:, :page_size]
    q = _random_e4m3((rows, HEADS, HEAD_DIM), rng)
    weights = torch.randn(rows, HEADS, generator=rng).bfloat16().float().npu() * HEADS**-0.5 * HEAD_DIM**-0.5
    if padding:
        # Force isolated repairs between ordinary rows in the long-context case.
        weights[1::32].zero_()
    starts = torch.tensor([0, rows], dtype=torch.int32)
    lengths = torch.tensor([length], device="npu", dtype=torch.int32)
    metadata = AscendIndexerKPoolMetadata(
        block_table=table,
        slot_mapping=torch.full((rows,), -1, dtype=torch.int64, device="npu"),
        seq_lens=(lengths // RATIO).long(),
        positions=torch.arange(length - rows, length, dtype=torch.int64, device="npu"),
        block_size=page_size,
        compress_ratio=RATIO,
        cum_query_lens=starts[1:].npu(),
        raw_seq_lens=lengths,
        num_actual_tokens=rows,
        query_start_loc=starts.npu(),
        pool_tail=(lengths % RATIO).long(),
    )
    attn = SimpleNamespace(
        max_query_len=rows, indexer_max_seq_len=length, query_start_loc_cpu=starts, dspark_graph=False
    )
    indexer = SimpleNamespace(
        ratio=RATIO,
        head_dim=HEAD_DIM,
        topk_tokens=BUDGET,
        topk_output_width=BUDGET + RATIO - 1,
        indexer=SimpleNamespace(n_heads=HEADS),
    )
    expected = _reference(q, weights, cache, metadata, pages)
    prefill = csa.ling_csa_prefill
    repaired_rows = None

    def record_prefill(*args, **kwargs):
        nonlocal repaired_rows
        result, repair = prefill(*args, **kwargs)
        assert repair.device == q.device and repair.shape == (rows,)
        repaired_rows = int(repair.cpu().sum())
        return result, repair

    monkeypatch.setattr(csa, "ling_csa_prefill", record_prefill)
    actual = csa.AscendLingCSAIndexer._score(indexer, q, weights, cache, metadata, attn)
    assert repaired_rows is not None, "The test must exercise the fused selector"
    if tied:
        assert repaired_rows == rows
    elif padding:
        assert 0 < repaired_rows < rows
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Grouped SFA uses the first token of each group, including a short
    # causal tail. In particular, padding must stay -1 rather than becoming 0.
    attn.grouped_prefill = True
    blocks = csa.AscendLingCSAIndexer._score(indexer, q, weights, cache, metadata, attn)
    torch.testing.assert_close(blocks.cpu(), expected.cpu()[:, ::RATIO] // RATIO, rtol=0, atol=0)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires A3 LightningIndexerV2")
@torch.inference_mode()
def test_ling_csa_mixed_prefill_keeps_request_offsets_and_tie_order(monkeypatch):
    torch.npu.set_device(0)
    rng = torch.Generator().manual_seed(37)
    page_size = 32
    lengths = [7693, 4143, 3151]
    widths = [257, 384, 3]
    offsets = [0, *accumulate(widths)]
    starts = torch.tensor(offsets, dtype=torch.int32)
    pages = (max(lengths) + RATIO * page_size - 1) // (RATIO * page_size)
    cache = _random_e4m3((len(lengths) * pages + 1, page_size, 1, HEAD_DIM), rng)
    table = (torch.randperm(len(lengths) * pages, generator=rng) + 1).reshape(len(lengths), pages).int().npu()
    positions = torch.cat(
        [torch.arange(length - width, length, device="npu") for length, width in zip(lengths, widths)]
    )
    q = _random_e4m3((offsets[-1], HEADS, HEAD_DIM), rng)
    weights = torch.randn(q.shape[:2], generator=rng).npu() * HEADS**-0.5 * HEAD_DIM**-0.5
    weights[widths[0] : widths[0] + widths[1]].zero_()
    lengths_device = torch.tensor(lengths, dtype=torch.int32, device="npu")
    metadata = AscendIndexerKPoolMetadata(
        block_table=table,
        slot_mapping=torch.full_like(positions, -1),
        seq_lens=lengths_device // RATIO,
        positions=positions,
        block_size=page_size,
        compress_ratio=RATIO,
        raw_seq_lens=lengths_device,
        num_actual_tokens=q.shape[0],
        query_start_loc=starts.npu(),
        pool_tail=lengths_device % RATIO,
    )
    attn = SimpleNamespace(
        max_query_len=max(widths), indexer_max_seq_len=max(lengths), query_start_loc_cpu=starts, dspark_graph=False
    )
    indexer = SimpleNamespace(
        ratio=RATIO,
        head_dim=HEAD_DIM,
        topk_tokens=BUDGET,
        topk_output_width=BUDGET + RATIO - 1,
        indexer=SimpleNamespace(n_heads=HEADS),
    )
    expected = []
    for req, (begin, end) in enumerate(zip(offsets, offsets[1:])):
        rows = slice(begin, end)
        request = SimpleNamespace(block_table=table[req : req + 1], positions=positions[rows])
        expected.append(_reference(q[rows], weights[rows], cache, request, pages))

    prefill = csa.ling_csa_prefill
    calls = []

    def record_prefill(query, weights, cache, metadata, repair_pages, dot_budget):
        calls.append((query.shape[0], metadata.query_start_loc.cpu().tolist(), repair_pages))
        return prefill(query, weights, cache, metadata, repair_pages, dot_budget)

    monkeypatch.setattr(csa, "ling_csa_prefill", record_prefill)
    actual = csa.AscendLingCSAIndexer._score(indexer, q, weights, cache, metadata, attn)
    assert calls == [(257, [0, 257], pages), (384, [0, 384], pages)]
    torch.testing.assert_close(actual, torch.cat(expected), rtol=0, atol=0)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires A3")
@torch.inference_mode()
def test_repair_uses_original_reduction_shape(monkeypatch):
    """Compacting to 25 rows changed an FP32 winner at a 7,680-token prefix."""
    torch.npu.set_device(0)
    rows, blocks = 267, 1920
    cache = torch.zeros(blocks // 32, 32, 1, HEAD_DIM, dtype=torch.bfloat16, device="npu")
    table = torch.arange(blocks // 32, dtype=torch.int32, device="npu")[None, :]
    metadata = SimpleNamespace(block_table=table, positions=torch.arange(7680 - rows, 7680, device="npu"))
    q = torch.zeros(rows, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="npu")
    weights = torch.zeros(rows, HEADS, device="npu")
    keys = torch.full((rows, 512), -1.0, device="npu")
    repair = torch.arange(24, 249, 9, device="npu")
    tail = torch.tensor([257, 266], device="npu")
    shapes = []

    def scores(query, bank, gate):
        shapes.append(query.shape[0])
        logits = torch.zeros(query.shape[0], bank.shape[0], dtype=torch.float32, device=query.device)
        # At equal zero, later positive zeros outrank earlier negative zeros.
        logits[:, :32] = -0.0
        return logits

    monkeypatch.setattr(csa_prefill, "csa_block_scores", scores)
    csa_prefill._repair_groups(keys, repair, tail, q, weights, cache, metadata, blocks // 32, 128)
    assert shapes == [128, 11]
    selected = keys.index_select(0, torch.cat((repair, tail))).cpu().sort(dim=1).values
    torch.testing.assert_close(selected, torch.arange(32, 544, dtype=torch.float32).expand_as(selected), rtol=0, atol=0)
    assert (keys[0] == -1).all()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="A3 grouped SFA")
@pytest.mark.parametrize(("rows", "prefix"), [(3840, 0), (7680, 0), (3840, 3840), (321, 4096)])
@torch.inference_mode()
def test_ling_prefill_grouped_sfa_pages(rows, prefix):
    """Check striped causal rows against the unstriped TND implementation."""
    from vllm_ascend.utils import enable_custom_op

    torch.npu.set_device(0)
    enable_custom_op()
    rng = torch.Generator().manual_seed(rows + prefix)
    length = prefix + rows
    pages = (length + 127) // 128
    table = torch.randperm(pages, generator=rng)
    key = torch.randn((pages, 128, 1, 512), generator=rng, dtype=torch.bfloat16)
    rope = torch.randn((pages, 128, 1, 64), generator=rng, dtype=torch.bfloat16)
    visible = torch.arange(prefix + 1, length + 1, dtype=torch.int32)
    full = visible // 4
    # Select the most recent 512 complete groups and any causal remainder.
    idx = torch.arange(513, dtype=torch.int32)[None, :] + (full - 512).clamp_min(0)[:, None]
    idx.masked_fill_(idx * 4 >= visible[:, None], -1)
    args = dict(
        query=torch.randn((rows, 8, 512), generator=rng, dtype=torch.bfloat16).npu(),
        query_rope=torch.randn((rows, 8, 64), generator=rng, dtype=torch.bfloat16).npu(),
        actual_seq_lengths_query=torch.tensor([rows], dtype=torch.int32).npu(),
        actual_seq_lengths_kv=torch.tensor([length], dtype=torch.int32).npu(),
        sparse_indices=idx.unsqueeze(1).npu(),
        sparse_block_size=4,
        scale_value=1 / 24,
        layout_query="TND",
        sparse_mode=3,
        attention_mode=2,
        return_softmax_lse=False,
    )
    op = torch.ops._C_ascend.npu_sparse_flash_attention
    dense = key[table].flatten(0, 1)[:length].npu()
    dense_rope = rope[table].flatten(0, 1)[:length].npu()
    reference = op(key=dense, value=dense, key_rope=dense_rope, block_table=None, layout_kv="TND", **args)[0]
    kv = key.npu()
    actual = op(
        key=kv, value=kv, key_rope=rope.npu(), block_table=table.int()[None, :].npu(), layout_kv="PA_BSND", **args
    )[0]
    assert torch.equal(actual.cpu(), reference.cpu())
