# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention.mla_v1 import AscendMLADecodeMetadata, AscendMLAMetadata, DecodeMLAPreprocessResult
from vllm_ascend.models.bailing_moe_v3 import dspark

PAGE = 128
QUERIES = 5
WINDOW = 2048 + QUERIES


@pytest.mark.parametrize("steps", [3, 4, 5, 6, 7])
def test_draft_width_keeps_full_history_and_training_config(steps):
    cfg = SimpleNamespace(swa_window_size=2048, block_size=5)
    assert dspark._draft_window(cfg, steps) == 2048 + steps
    assert cfg.block_size == 5


def test_verify_width_includes_the_anchor():
    with pytest.raises(ValueError, match="at most 7"):
        dspark._draft_window(SimpleNamespace(swa_window_size=2048), 8)


def test_draft_rope_uses_local_text_table_and_repeats_each_half():
    cache = torch.arange(10 * 64).reshape(10, 64).bfloat16()
    positions = torch.tensor([[9, 0, 2], [4, 2, 7]], dtype=torch.int32).t()
    cos, sin = dspark._draft_rope(SimpleNamespace(cos_sin_cache=cache), positions)

    rows = cache[[9, 4, 0, 2, 2, 7]]
    for actual, expected in ((cos, rows[:, :32]), (sin, rows[:, 32:])):
        assert actual.shape == (6, 1, 1, 64)
        torch.testing.assert_close(actual[:, 0, 0, :32], expected)
        torch.testing.assert_close(actual[:, 0, 0, 32:], expected)


def _metadata(table, lengths):
    tokens = len(lengths) * QUERIES
    starts = torch.arange(0, tokens + 1, QUERIES, dtype=torch.int32)
    seq_lens = torch.tensor(lengths, dtype=torch.int32)
    return AscendMLAMetadata(
        num_actual_tokens=tokens,
        slot_mapping=torch.arange(tokens),
        query_start_loc=starts,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens,
        block_tables=table,
        num_decodes=len(lengths),
        num_decode_tokens=tokens,
        num_prefills=0,
        causal=False,
        decode=AscendMLADecodeMetadata(
            input_positions=torch.cat([torch.arange(n - QUERIES, n) for n in lengths]),
            block_table=table,
            seq_lens=seq_lens,
            max_seq_lens=max(lengths),
            seq_lens_list=list(lengths),
            actual_seq_lengths_q=starts[1:].tolist(),
        ),
    )


def _decode_inputs(result, block_size, metadata):
    assert block_size == PAGE
    assert not metadata.causal
    return result, metadata


def test_exact_window_keeps_original_cache_and_metadata():
    table = torch.arange(17, dtype=torch.int32)[None, :]
    meta = _metadata(table, [WINDOW])
    result = DecodeMLAPreprocessResult()
    actual, info = dspark._windowed_decode(_decode_inputs, WINDOW, result, PAGE, meta)
    assert actual is result and info is meta


def _read_rows_on_cpu(latent, rope, slots):
    rows = torch.cat((latent, rope), dim=-1).reshape(-1, latent.shape[-1] + rope.shape[-1])
    slots = slots.flatten()
    return rows[slots.clamp_min(0)].masked_fill((slots < 0)[:, None], 0)


@pytest.mark.parametrize("lengths", [(2307,), (2307, 17), (WINDOW + 1, WINDOW)])
def test_noncausal_block_shares_one_history_window_per_request(monkeypatch, lengths):
    monkeypatch.setattr(dspark, "load_mla_cache_rows_by_slots", _read_rows_on_cpu)
    # At length 2307 history starts at offset 126 and the queries span two pages.
    # Physical pages run backwards, interleaved with an unrelated sequence.
    table = torch.arange(1, 39, dtype=torch.int32).view(19, 2).t().flip(1)[: len(lengths)]
    meta = _metadata(table.clone(), lengths)
    slots = torch.arange(39 * PAGE)
    cache = torch.stack((slots // PAGE, slots % PAGE, -slots % PAGE), dim=-1).view(39, PAGE, 1, 3).bfloat16()
    original = cache.clone()
    queries = torch.arange(meta.num_decode_tokens).reshape(-1, 1, 1)
    result = DecodeMLAPreprocessResult(ql_nope=queries, k_nope=cache[..., :2], k_pe=cache[..., 2:])
    compact, actual = dspark._windowed_decode(_decode_inputs, WINDOW, result, PAGE, meta)

    info = actual.decode
    assert compact.ql_nope is queries
    assert info.actual_seq_lengths_q == list(range(QUERIES, meta.num_decode_tokens + 1, QUERIES))
    assert info.seq_lens_list == [min(n, WINDOW) for n in lengths]
    assert info.max_seq_lens == WINDOW
    assert info.block_table.shape == (len(lengths), 17)
    assert compact.k_nope.is_contiguous() and compact.k_pe.is_contiguous()
    packed = torch.cat((compact.k_nope, compact.k_pe), dim=-1)
    for i, n in enumerate(lengths):
        # Recover the full logical sequence independently, then take the same
        # 2048 history rows and all 5 queries for the entire non-causal block.
        history = original[table[i].long()].reshape(-1, 3)[:n]
        expected = history[-WINDOW:]
        rows = packed[info.block_table[i].long()].reshape(-1, 3)
        torch.testing.assert_close(rows[: len(expected)], expected)
        assert torch.count_nonzero(rows[len(expected) :]) == 0

    torch.testing.assert_close(cache, original)
    torch.testing.assert_close(meta.decode.block_table, table)
    assert meta.decode.seq_lens_list == list(lengths)


def test_graph_gather_tracks_device_lengths_across_rejection_and_window_boundary(monkeypatch):
    monkeypatch.setattr(dspark, "load_mla_cache_rows_by_slots", _read_rows_on_cpu)
    table = torch.arange(1, 39, dtype=torch.int32).view(19, 2).t().flip(1)
    slots = torch.arange(39 * PAGE)
    cache = torch.stack((slots // PAGE, slots % PAGE, -slots % PAGE), dim=-1).view(39, PAGE, 1, 3).bfloat16()
    result = DecodeMLAPreprocessResult(k_nope=cache[..., :2], k_pe=cache[..., 2:])
    meta = _metadata(table, [QUERIES, QUERIES])
    device_lengths = torch.tensor([QUERIES, QUERIES], dtype=torch.int32)
    # Simulate graph capture with only K dummy query tokens. The host
    # lengths used here must never determine the captured gather offsets.
    meta.decode = dspark._LingDraftDecodeMetadata(
        **vars(meta.decode), graph_window_size=WINDOW, window_seq_lens=device_lengths
    )
    for lengths in ((QUERIES, 37), (WINDOW + 1, WINDOW), (2307, 17), (2303, 22)):
        device_lengths.copy_(torch.tensor(lengths))
        compact, actual = dspark._windowed_decode(_decode_inputs, WINDOW, result, PAGE, meta)
        assert actual.decode.block_table.shape == (2, 17)
        packed = torch.cat((compact.k_nope, compact.k_pe), dim=-1)
        for row, n in enumerate(lengths):
            history = cache[table[row].long()].reshape(-1, 3)[:n]
            expected = history[-WINDOW:]
            replay = packed[actual.decode.block_table[row].long()].reshape(-1, 3)
            torch.testing.assert_close(replay[: len(expected)], expected)
            assert torch.count_nonzero(replay[len(expected) :]) == 0
    assert meta.decode.seq_lens_list == [QUERIES, QUERIES]


def test_graph_rope_storage_refreshes_in_place(monkeypatch):
    builder = dspark._LingDraftBuilder.__new__(dspark._LingDraftBuilder)
    builder.rotary = SimpleNamespace(cos_sin_cache=torch.arange(64 * 64).view(64, 64).bfloat16())
    builder.graph_window_size = WINDOW
    builder.graph_cos = torch.empty((2 * QUERIES, 1, 1, 64), dtype=torch.bfloat16)
    builder.graph_sin = torch.empty_like(builder.graph_cos)
    builder.num_decodes = 2
    builder.num_decode_tokens = 2 * QUERIES
    common = _metadata(torch.zeros((2, 1), dtype=torch.int32), [QUERIES, QUERIES])
    initial = dspark._LingDraftDecodeMetadata(**vars(common.decode))
    monkeypatch.setattr(
        dspark.AscendMLAMetadataBuilder, "build_decode_metadata", lambda self, prefix, common: replace(initial)
    )
    captured = builder.build_decode_metadata(0, common)
    initial.input_positions = torch.tensor([4, 5, 6, 7, 8, 23, 24, 25, 26, 27])
    updated = builder.build_decode_metadata(0, common)
    assert captured.cos.data_ptr() == updated.cos.data_ptr()
    assert captured.sin.data_ptr() == updated.sin.data_ptr()
    assert captured.window_seq_lens.data_ptr() == common.seq_lens.data_ptr()
    expected = dspark._draft_rope(builder.rotary, initial.input_positions)
    torch.testing.assert_close(captured.cos, expected[0])
    torch.testing.assert_close(captured.sin, expected[1])


def test_draft_rope_covers_target_verification_capture(monkeypatch):
    # V2 builds metadata for all groups before running the target. This is
    # wider than the draft query even when both forwards use exact graphs.
    monkeypatch.setattr(dspark.AscendMLAMetadataBuilder, "__init__", lambda *args: None)
    rotary = SimpleNamespace(cos_sin_cache=torch.arange(512 * 64).view(512, 64).bfloat16())
    layer = SimpleNamespace(impl=SimpleNamespace(rotary_emb=rotary))
    spec = SimpleNamespace(
        enforce_eager=False,
        draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(swa_window_size=2048)),
        num_speculative_tokens=QUERIES,
    )
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={"draft": layer}, cudagraph_mode=True),
        speculative_config=spec,
        scheduler_config=SimpleNamespace(max_num_seqs=16, max_num_batched_tokens=512),
    )
    builder = dspark._LingDraftBuilder(None, ["draft"], cfg, torch.device("cpu"))
    common = _metadata(torch.ones(16, 1, dtype=torch.int32), [QUERIES] * 16)
    initial = dspark._LingDraftDecodeMetadata(**vars(common.decode))
    monkeypatch.setattr(
        dspark.AscendMLAMetadataBuilder, "build_decode_metadata", lambda self, prefix, common: replace(initial)
    )
    builder.num_decodes = 16
    for width in (QUERIES + 1, QUERIES, 1):
        rows = 16 * width
        builder.num_decode_tokens = rows
        initial.input_positions = torch.arange(rows)
        info = builder.build_decode_metadata(0, common)
        assert info.cos.shape == (rows, 1, 1, 64)
        assert info.cos.data_ptr() == builder.graph_cos.data_ptr()
        torch.testing.assert_close(info.sin, dspark._draft_rope(rotary, initial.input_positions)[1])
