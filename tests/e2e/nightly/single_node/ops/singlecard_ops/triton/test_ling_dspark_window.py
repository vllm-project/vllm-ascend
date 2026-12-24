# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401
from vllm.config.compilation import CUDAGraphMode

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.paged_mla_cache_read import load_mla_cache_rows_by_slots
from vllm_ascend.models.bailing_moe_v3 import dspark
from vllm_ascend.models.bailing_moe_v3.ops.ling_dspark_window import build_ling_dspark_compact_window

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")

QUERY_WIDTH = 5
WINDOW_SIZE = 2048 + QUERY_WIDTH
INDEX_WIDTH = 2080
HEADS = 8
LATENT_DIM = 512
ROPE_DIM = 64
SCALE = 192**-0.5


@pytest.mark.parametrize(
    "use_v2_model_runner,use_dcp,expected",
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_ling_dspark_builder_selects_device_tiling(monkeypatch, use_v2_model_runner, use_dcp, expected):
    def initialize_base(builder, *_):
        builder.use_pcp = False
        builder.use_dcp = use_dcp

    monkeypatch.setattr(dspark.AscendMLAMetadataBuilder, "__init__", initialize_base)
    device = torch.device("npu")
    rotary = SimpleNamespace(cos_sin_cache=torch.empty((64, ROPE_DIM), dtype=torch.bfloat16, device=device))
    impl = SimpleNamespace(
        rotary_emb=rotary,
        dtype=torch.bfloat16,
        num_heads=HEADS,
        num_kv_heads=1,
        kv_lora_rank=LATENT_DIM,
        qk_rope_head_dim=ROPE_DIM,
    )
    config = SimpleNamespace(
        use_v2_model_runner=use_v2_model_runner,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            static_forward_context={"draft": SimpleNamespace(impl=impl)},
        ),
        speculative_config=SimpleNamespace(
            enforce_eager=False,
            num_speculative_tokens=QUERY_WIDTH,
            draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(swa_window_size=WINDOW_SIZE - QUERY_WIDTH)),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=QUERY_WIDTH + 1),
    )
    builder = dspark._LingDraftBuilder(SimpleNamespace(block_size=640), ["draft"], config, device)
    assert builder.ling_device_tiling is expected
    if expected:
        assert builder.window_indices.shape == (QUERY_WIDTH, 1, INDEX_WIDTH)


def _check_compact_metadata(lengths, block_table, page_size, slots, compact_lengths, indices):
    expected_slots = torch.full(slots.shape, -1, dtype=torch.int64)
    expected_indices = torch.full((len(lengths), QUERY_WIDTH, INDEX_WIDTH), -1, dtype=torch.int32)
    kept = [min(length, WINDOW_SIZE) for length in lengths]
    for request, (length, count) in enumerate(zip(lengths, kept)):
        positions = torch.arange(length - count, length)
        pages = block_table[request, positions // page_size].long()
        expected_slots[request, :count] = pages * page_size + positions % page_size
        expected_indices[request, :, :count] = torch.arange(count, dtype=torch.int32)
    torch.testing.assert_close(slots.cpu(), expected_slots, rtol=0, atol=0)
    torch.testing.assert_close(compact_lengths.cpu(), torch.tensor(kept, dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(indices.cpu(), expected_indices.view(-1, 1, INDEX_WIDTH), rtol=0, atol=0)


def test_ling_dspark_compact_window_long_replay():
    initial = [0, 5, 639, 640, 641, 2052, 2053, 2054, 20_000, 40_000, 1_048_576]
    batch = len(initial)
    page_size = 128
    pages = (max(initial) + page_size - 1) // page_size
    storage = torch.randperm(batch * (pages + 4), generator=torch.Generator().manual_seed(27), dtype=torch.int32).view(
        batch, pages + 4
    )
    table = storage[:, :pages]
    table_device = storage.npu()[:, :pages]
    lengths = torch.tensor(initial, device="npu", dtype=torch.int32)
    capacity = (WINDOW_SIZE + page_size - 1) // page_size * page_size
    slots = torch.empty((batch, capacity), device="npu", dtype=torch.int64)
    compact_lengths = torch.empty_like(lengths)
    indices = torch.empty((batch * QUERY_WIDTH, 1, INDEX_WIDTH), device="npu", dtype=torch.int32)

    def run():
        build_ling_dspark_compact_window(
            lengths,
            table_device,
            QUERY_WIDTH,
            WINDOW_SIZE,
            page_size,
            slots=slots,
            kv_lengths=compact_lengths,
            indices=indices,
        )

    run()
    _check_compact_metadata(initial, table, page_size, slots, compact_lengths, indices)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()

    updated = [40_000, 0, 5, 641, 0, 2054, 2053, 2052, 1_048_576, 20_000, 0]
    lengths.copy_(torch.tensor(updated, dtype=torch.int32))
    table.copy_(table.flip(1))
    table_device.copy_(table)
    graph.replay()
    _check_compact_metadata(updated, table, page_size, slots, compact_lengths, indices)


def _reference_attention(query, query_rope, key, key_rope, block_table, lengths):
    page_size = key.shape[1]
    result = torch.zeros_like(query, dtype=torch.float32)
    for request, length in enumerate(lengths):
        if length == 0:
            continue
        positions = torch.arange(max(length - WINDOW_SIZE, 0), length)
        pages = block_table[request, positions // page_size].long()
        offsets = positions % page_size
        k = key[pages, offsets, 0].float()
        k_rope = key_rope[pages, offsets, 0].float()
        rows = slice(request * QUERY_WIDTH, (request + 1) * QUERY_WIDTH)
        scores = torch.einsum("qhd,kd->qhk", query[rows].float(), k)
        scores += torch.einsum("qhd,kd->qhk", query_rope[rows].float(), k_rope)
        result[rows] = torch.einsum("qhk,kd->qhd", (scores * SCALE).softmax(dim=-1), k)
    return result


@pytest.mark.parametrize("page_size", [128, 640])
@torch.inference_mode()
def test_ling_dspark_window_paged_attention_replay(page_size):
    initial = [5, 641, 2054, 2565, 0]
    batch_size = len(initial)
    pages_per_request = (max(initial) + page_size - 1) // page_size
    pages = batch_size * pages_per_request
    tokens = batch_size * QUERY_WIDTH
    generator = torch.Generator().manual_seed(17)

    query = torch.randn(tokens, HEADS, LATENT_DIM, generator=generator).bfloat16()
    query_rope = torch.randn(tokens, HEADS, ROPE_DIM, generator=generator).bfloat16()
    key_storage = torch.randn(pages, page_size, 1, LATENT_DIM + 32, generator=generator).bfloat16()
    rope_storage = torch.randn(pages, page_size, 1, ROPE_DIM + 32, generator=generator).bfloat16()
    table_storage = torch.full((batch_size, pages_per_request + 4), -1, dtype=torch.int32)
    table_storage[:, :pages_per_request] = torch.randperm(pages, generator=generator, dtype=torch.int32).view(
        batch_size, pages_per_request
    )

    q, q_rope = query.npu(), query_rope.npu()
    k = key_storage.npu()[..., :LATENT_DIM]
    k_rope = rope_storage.npu()[..., :ROPE_DIM]
    table = table_storage.npu()[:, :pages_per_request]
    kv_lengths = torch.tensor(initial, device="npu", dtype=torch.int32)
    query_ends = torch.arange(QUERY_WIDTH, tokens + 1, QUERY_WIDTH, device="npu", dtype=torch.int32)
    compact_pages = (WINDOW_SIZE + page_size - 1) // page_size
    compact_capacity = compact_pages * page_size
    compact_table = torch.arange(batch_size * compact_pages, device="npu", dtype=torch.int32).view(
        batch_size, compact_pages
    )
    slots = torch.empty((batch_size, compact_capacity), device="npu", dtype=torch.int64)
    compact_lengths = torch.empty_like(kv_lengths)
    indices = torch.empty((tokens, 1, INDEX_WIDTH), device="npu", dtype=torch.int32)

    def run():
        build_ling_dspark_compact_window(
            kv_lengths,
            table,
            QUERY_WIDTH,
            WINDOW_SIZE,
            page_size,
            slots=slots,
            kv_lengths=compact_lengths,
            indices=indices,
        )
        packed = load_mla_cache_rows_by_slots(k, k_rope, slots)
        compact_k, compact_rope = packed.split((LATENT_DIM, ROPE_DIM), dim=-1)
        compact_k = compact_k.contiguous().view(-1, page_size, 1, LATENT_DIM)
        compact_rope = compact_rope.contiguous().view(-1, page_size, 1, ROPE_DIM)
        output, _, _ = torch.ops._C_ascend.npu_sparse_flash_attention(
            query=q,
            key=compact_k,
            value=compact_k,
            sparse_indices=indices,
            scale_value=SCALE,
            sparse_block_size=1,
            block_table=compact_table,
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_kv=compact_lengths,
            query_rope=q_rope,
            key_rope=compact_rope,
            layout_query="TND",
            layout_kv="PA_BSND",
            sparse_mode=0,
            attention_mode=2,
            return_softmax_lse=False,
        )
        return output

    def check(actual, lengths):
        block_table = table_storage[:, :pages_per_request]
        _check_compact_metadata(lengths, block_table, page_size, slots, compact_lengths, indices)
        expected = _reference_attention(
            query, query_rope, key_storage[..., :LATENT_DIM], rope_storage[..., :ROPE_DIM], block_table, lengths
        )
        torch.testing.assert_close(actual.cpu().float(), expected, rtol=0.04, atol=0.008)

    check(run(), initial)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = run()
    updated = [2565, 2053, 0, 639, 5]
    kv_lengths.copy_(torch.tensor(updated, dtype=torch.int32))
    table_storage[:, :pages_per_request] = table_storage[:, :pages_per_request].flip(1)
    table.copy_(table_storage[:, :pages_per_request])
    graph.replay()
    check(actual, updated)
