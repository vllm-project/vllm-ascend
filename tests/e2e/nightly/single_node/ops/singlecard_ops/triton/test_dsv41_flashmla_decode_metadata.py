# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.dsa_v41_flashmla_metadata import FlashMLADraftMetadataBuilder
from vllm_ascend.core.kv_cache_interface import AscendSlidingWindowMLASpec
from vllm_ascend.models.deepseek_v41.flashmla_kv.batch_swa import can_batch, flush_swa_groups
from vllm_ascend.models.deepseek_v41.flashmla_kv.decode_metadata import (
    allocate_swa_rows,
    build_row_owner,
    build_swa_rows,
    map_long_rows,
)
from vllm_ascend.ops.triton.build_window_indices import build_window_indices_triton


@pytest.mark.parametrize("page_size", [64, 128])
def test_flashmla_decode_rows_match_physical_pages_and_pad(page_size):
    def npu(values, dtype=torch.int32):
        return torch.tensor(values, dtype=dtype, device="npu")

    metadata = SimpleNamespace(
        block_table=npu([[2, 3], [4, 5], [0, 0]]),
        query_start_loc=npu([0, 2, 3, 4]),
        flat_slot_mapping=npu([135, 136, 260, -1, -1], torch.int64),
        seq_lens=npu([256, 256, 0]),
        storage_block_size=page_size,
        num_reqs=3,
    )
    logical = npu(
        [[0, page_size + 1, -1], [page_size - 1, 2 * page_size - 1, 0], [4, page_size, 0], [0, 0, 0], [0, 0, 0]]
    )
    lengths = npu([3, 2, 2, 3, 3])
    positions = npu([7, 8, 4, 1000, 2000], torch.int64)
    rows = allocate_swa_rows(positions, logical.shape[1], positions.numel())
    write_slots = positions.new_empty(positions.numel(), dtype=torch.int32)
    build_swa_rows(metadata, logical, lengths, positions, 1024, rows, write_slots=write_slots)

    expected = npu(
        [
            [2 * page_size, 3 * page_size + 1, -1],
            [3 * page_size - 1, 4 * page_size - 1, -1],
            [4 * page_size + 4, 5 * page_size, -1],
            [-1, -1, -1],
            [-1, -1, -1],
        ]
    )
    torch.testing.assert_close(rows[0][:, :3], expected)
    torch.testing.assert_close(rows[0][:, 3:], torch.full_like(rows[0][:, 3:], -1))
    torch.testing.assert_close(rows[1], npu([7, 8, 4, 0, 0]))
    torch.testing.assert_close(rows[2], npu([False, False, False, True, True], torch.bool))
    torch.testing.assert_close(rows[3], npu([1024, 1024, 1024, 0, 0]))
    torch.testing.assert_close(write_slots, npu([135, 136, 260, -1, -1]))

    metadata.flashmla_row_owner = torch.empty_like(positions, dtype=torch.int32)
    build_row_owner(metadata.query_start_loc, metadata.flashmla_row_owner)
    torch.testing.assert_close(metadata.flashmla_row_owner, npu([0, 0, 1, 2, -1]))
    long_slots = map_long_rows(logical, lengths, metadata, page_size, positions.numel())
    torch.testing.assert_close(long_slots, rows[0])


@pytest.mark.parametrize("requests,slot_dtype", [(8, torch.int64), (256, torch.int32)])
def test_batched_flashmla_swa_matches_independent_groups_on_replay(requests, slot_dtype):
    device = torch.device("npu")
    width = 128
    tokens = requests * 4
    token_ids = torch.arange(tokens, dtype=torch.int32, device=device)
    positions = 124 + token_ids % 133
    starts = torch.arange(requests + 1, dtype=torch.int32, device=device) * 4
    logical, lengths = build_window_indices_triton(positions, width)
    entries = []
    for group in range(2):
        pages = torch.full((requests, 3), group * 4 + 1, dtype=torch.int32, device=device)
        pages[:, 1] += 1
        pages[::3, 1] = 0
        req = SimpleNamespace(
            causal=True,
            num_prefills=0,
            replay_seq_lens=None,
            storage_block_size=width,
            num_input_tokens=tokens,
            num_reqs=requests,
            positions=positions,
            query_start_loc=starts,
            flat_slot_mapping=(token_ids + group * width).to(slot_dtype),
            block_table=pages,
            ori_sparse_indices=logical,
            ori_topk_length=lengths,
            flashmla_long_topk=512,
        )
        builder = SimpleNamespace(
            _window_size=width, common_v41_batch_metadata={"a5-causal-swa:w128": (logical, lengths)}
        )
        assert can_batch(req, builder)
        assert not can_batch(SimpleNamespace(**(vars(req) | {"replay_seq_lens": lengths})), builder)
        assert not can_batch(SimpleNamespace(**(vars(req) | {"causal": False})), builder)
        entries.append((builder, req, allocate_swa_rows(positions, width, tokens), torch.empty_like(token_ids)))

    flush_swa_groups(entries)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        consumed = [tuple(t.clone() for t in (*rows, writes)) for _, _, rows, writes in entries]

    for active_tokens in (tokens, tokens - 1, 0):
        starts.clamp_max_(active_tokens)
        positions.add_(1)
        build_window_indices_triton(positions, width, indices_output=logical, lengths_output=lengths)
        for _, req, _, _ in entries:
            req.block_table.add_(101)
            req.block_table[::3, 1] = 0
            req.flat_slot_mapping[::7] = -1
        flush_swa_groups(entries)
        graph.replay()
        for (_, req, _, _), output in zip(entries, consumed):
            expected = allocate_swa_rows(positions, width, tokens)
            write_slots = torch.empty_like(token_ids)
            build_swa_rows(req, logical, lengths, positions, 512, expected, write_slots=write_slots)
            for got, want in zip(output, (*expected, write_slots)):
                torch.testing.assert_close(got, want)


def test_dspark_flashmla_graph_reads_refreshed_swa_rows():
    device = torch.device("npu")
    tokens, requests, query_width, page_size = 48, 16, 3, 128
    text_config = SimpleNamespace(sliding_window=page_size, head_dim=512)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text_config),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens, max_num_seqs=requests),
        speculative_config=SimpleNamespace(method="dspark", num_speculative_tokens=query_width),
    )
    spec = AscendSlidingWindowMLASpec(
        block_size=page_size,
        num_kv_heads=1,
        head_size=528,
        dtype=torch.uint8,
        sliding_window=page_size,
        cache_dtype_str="dsv41_flashmla_swa_fp8_e8m0",
        model_version="deepseek_v41",
    )
    builder = FlashMLADraftMetadataBuilder(spec, [], config, device, build_query_metadata=False)

    def build(live_requests, page, position):
        live_tokens = live_requests * query_width
        offsets = (torch.arange(requests + 1, dtype=torch.int32) * query_width).clamp_max_(live_tokens)
        rows = torch.arange(tokens, device=device)
        slot_mapping = torch.where(rows < live_tokens, page * page_size + rows, -1)
        common = SimpleNamespace(
            slot_mapping=slot_mapping,
            block_table_tensor=torch.full((requests, 2), page, dtype=torch.int32, device=device),
            query_start_loc=offsets.to(device),
            query_start_loc_cpu=offsets,
            seq_lens=torch.full((requests,), position + query_width, dtype=torch.int32, device=device),
            num_reqs=requests,
            num_input_tokens=tokens,
            num_actual_tokens=tokens,
            max_query_len=query_width,
            max_seq_len=position + query_width,
            positions=position + rows % query_width,
            causal=False,
        )
        return builder.build(0, common, num_actual_reqs=live_requests, rope_views=(None, None))

    captured = build(requests, 2, 20)
    captured_rows = captured.flashmla_decode_rows
    addresses = tuple(tensor.data_ptr() for tensor in captured_rows)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        slots, positions, invalid, _ = (tensor.clone() for tensor in captured_rows)
        writes = captured.flashmla_write_slots.clone()

    for live_requests, page, position in [(8, 3, 40), (9, 4, 60), (0, 5, 80)]:
        replay = build(live_requests, page, position)
        assert tuple(tensor.data_ptr() for tensor in replay.flashmla_decode_rows) == addresses
        assert replay.flashmla_write_slots.data_ptr() == captured.flashmla_write_slots.data_ptr()
        graph.replay()
        torch.npu.synchronize()
        rows = torch.arange(tokens, dtype=torch.int32, device=device)
        live = rows < live_requests * query_width
        columns = torch.arange(slots.shape[1], dtype=torch.int32, device=device)
        expected_slots = torch.where(live[:, None] & (columns < position + query_width), page * page_size + columns, -1)
        torch.testing.assert_close(slots, expected_slots)
        torch.testing.assert_close(positions, torch.where(live, position + rows % query_width, 0))
        torch.testing.assert_close(invalid, ~live)
        torch.testing.assert_close(writes, torch.where(live, page * page_size + rows, -1))


@pytest.mark.parametrize("page_size", [128, 64])
def test_flashmla_replay_uses_refreshed_long_row_owner(page_size):
    from vllm_ascend.third_party import flashmla
    from vllm_ascend.third_party.flashmla._load import external_flashmla_root

    root = external_flashmla_root()
    if not flashmla.is_flashmla_available() or root is None or not (root / "flashmla_kv").is_dir():
        pytest.skip("requires the Ascend FlashMLA wheel with the pinned TileLang KV sources")

    from vllm_ascend.models.deepseek_v41.flashmla_kv.cache import write

    device = "npu"
    num_tokens = 256
    num_reqs = 64
    topk = 512
    page_count = 1040
    pool_size = 16
    g = torch.Generator().manual_seed(82)

    def cache(rows, width):
        value = torch.zeros((pool_size, rows, 1, width), dtype=torch.uint8, device=device)
        slots = torch.arange(rows, pool_size * rows, dtype=torch.int32, device=device)
        latent = torch.randn((slots.numel(), 512), generator=g, dtype=torch.bfloat16).to(device) * 0.1
        write(value, slots, latent)
        return value

    swa_cache = cache(128, 528)
    long_cache = cache(page_size, 288)
    starts = torch.empty(num_reqs + 1, dtype=torch.int32, device=device)
    lengths = torch.empty(num_reqs, dtype=torch.int32, device=device)
    pages = torch.empty((num_reqs, page_count), dtype=torch.int32, device=device)
    owner = torch.empty(num_tokens, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(query_start_loc=starts, seq_lens=lengths, block_table=pages, flashmla_row_owner=owner)
    logical = torch.empty((num_tokens, topk), dtype=torch.int32, device=device)
    valid_lengths = torch.empty(num_tokens, dtype=torch.int32, device=device)
    positions = torch.empty(num_tokens, dtype=torch.int32, device=device)
    swa_slots = torch.empty((num_tokens, 128), dtype=torch.int32, device=device)
    native_lengths = torch.empty(num_tokens, dtype=torch.int32, device=device)
    query = torch.randn((num_tokens, 64, 512), generator=g, dtype=torch.bfloat16).to(device) * 0.1
    rope = torch.zeros((131400, 64), dtype=torch.float32, device=device)
    rope[:, :32] = 1
    sink = torch.zeros(64, dtype=torch.float32, device=device)

    def set_inputs(live_rows: int):
        row = torch.arange(num_tokens)
        req = row // 4
        live = row < live_rows
        ref_pages = torch.randint(1, pool_size, (num_reqs, page_count), dtype=torch.int32, generator=g)
        ref_pages[:, 7] = 0
        ref_logical = torch.randint(0, 131072, (num_tokens, topk), dtype=torch.int32, generator=g)
        ref_logical[:, 0] = -1
        ref_logical[:, 1] = 7 * page_size + 1
        ref_lengths = (row * 13 + live_rows).remainder(topk + 1).to(torch.int32)
        ref_swa = torch.arange(128, 256, dtype=torch.int32).expand(num_tokens, 128).clone()
        ref_swa[~live] = -1
        starts.copy_((torch.arange(num_reqs + 1, dtype=torch.int32) * 4).clamp_max_(live_rows))
        lengths.copy_(torch.where(torch.arange(num_reqs) * 4 < live_rows, 131300, 0))
        pages.copy_(ref_pages)
        logical.copy_(ref_logical)
        valid_lengths.copy_(ref_lengths)
        positions.copy_(torch.where(live, row + 131073, 0))
        swa_slots.copy_(ref_swa)
        native_lengths.copy_(live.to(torch.int32) * topk)
        build_row_owner(starts, owner)

        page_ids = ref_logical.clamp_min(0) // page_size
        physical = ref_pages[req[:, None], page_ids.clamp_max(page_count - 1)]
        valid = (
            live[:, None]
            & (torch.arange(topk)[None, :] < ref_lengths[:, None])
            & (ref_logical >= 0)
            & (page_ids < page_count)
            & (physical > 0)
        )
        expected_owner = torch.where(live, req, -1).to(torch.int32)
        expected_slots = torch.where(valid, physical * page_size + ref_logical % page_size, -1).to(torch.int32)
        return expected_owner.to(device), expected_slots.to(device)

    def attention(slots):
        return flashmla.decode(
            False,
            0.0,
            positions,
            False,
            64,
            rope,
            8,
            32,
            True,
            True,
            True,
            query,
            swa_cache,
            swa_slots,
            512**-0.5,
            512,
            attn_sink=sink,
            extra_k_cache=long_cache,
            extra_indices_in_kvcache=slots,
            extra_topk_length=native_lengths,
        )

    set_inputs(num_tokens)
    attention(map_long_rows(logical, valid_lengths, metadata, page_size, num_tokens))
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        slots = map_long_rows(logical, valid_lengths, metadata, page_size, num_tokens)
        output = attention(slots)
    for live_rows in (num_tokens, 36, 52, 220, 0, num_tokens):
        expected_owner, expected_slots = set_inputs(live_rows)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(owner, expected_owner)
        torch.testing.assert_close(slots, expected_slots)
        expected_output = attention(expected_slots)
        for result, expected in zip(output[:2], expected_output[:2], strict=True):
            torch.testing.assert_close(result.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
