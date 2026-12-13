# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the in-graph FlashMLA draft decode metadata refresh.

Covers the pieces that let FULL DFlash2 draft replay skip the per-propose
host metadata build: FlashMLAMetadataBuilder.update_draft_decode_metadata
recomputing retained buffers from live input views, the band Q clamp reading
the wired live sample positions, and the DFlashAclGraphManager replay
shortcut for backends that support in-graph updates.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import DFlashCudaGraphManager
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend
from vllm_ascend.attention.flashmla import (
    FLASHMLA_BAND_MASK_MODE,
    FLASHMLA_CAUSAL_MASK_MODE,
    FlashMLADecode,
    FlashMLAMetadataBuilder,
    FlashMLAReplayState,
)
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import AscendDFlashSpeculator


def make_builder(mask_mode):
    builder = FlashMLAMetadataBuilder.__new__(FlashMLAMetadataBuilder)
    builder.device = "cpu"
    builder.buffers = {}
    builder._split_window_queries = False
    builder.dcp_size = 1
    builder.use_rope = False
    builder.quant_max_cache_len = None
    builder._query_position_limit = None
    builder._draft_band_source = None
    builder.adapter = SimpleNamespace(
        config=SimpleNamespace(mask_mode=mask_mode),
        build_metadata=MagicMock(return_value=torch.zeros(4, dtype=torch.int32)),
    )
    return builder


def make_flash(adapter, tokens=4, rows=2, columns=4):
    return FlashMLADecode(
        adapter=adapter,
        query=None,
        schedule=None,
        cu=torch.zeros(rows + 1, dtype=torch.int32),
        used_q=torch.zeros(rows, dtype=torch.int32),
        cache_lens=torch.zeros(rows, dtype=torch.int32),
        block_table=torch.zeros((rows, columns), dtype=torch.int32),
        slots=torch.full((tokens,), -1, dtype=torch.int64),
        positions=torch.zeros(tokens, dtype=torch.int64),
        token_live=torch.zeros(tokens, dtype=torch.bool),
        live_boundaries=torch.zeros(tokens + 1, dtype=torch.int32),
        attn_mask=None,
        cos=None,
        sin=None,
        current=None,
        output_mask=None,
    )


def attach_replay_state(flash, query_start_loc, seq_lens, block_table, slot_mapping, positions, num_decodes):
    flash.replay_state = FlashMLAReplayState(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table_tensor=block_table,
        slot_mapping=slot_mapping,
        positions=positions,
        num_decodes=num_decodes,
        num_decode_tokens=flash.slots.shape[0],
        padding_rows=0,
    )


def test_update_recomputes_buffers_from_live_sources():
    builder = make_builder(FLASHMLA_CAUSAL_MASK_MODE)
    flash = make_flash(builder.adapter)
    seq_lens = torch.tensor([10, 20], dtype=torch.int64)
    attach_replay_state(
        flash,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int64),
        seq_lens=seq_lens,
        block_table=torch.arange(8, dtype=torch.int32).view(2, 4),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        positions=torch.arange(4, dtype=torch.int64),
        num_decodes=2,
    )

    builder.update_draft_decode_metadata(flash)

    assert flash.cu.tolist() == [0, 2, 4]
    assert flash.used_q.tolist() == [2, 2]
    assert flash.cache_lens.tolist() == [10, 20]
    assert flash.slots.tolist() == [0, 1, 2, 3]
    assert flash.positions.tolist() == [0, 1, 2, 3]
    assert flash.token_live.all()
    assert flash.schedule is not None

    # The replay state holds live views: a later length change is picked up.
    seq_lens[1] = 7
    builder.update_draft_decode_metadata(flash)
    assert flash.cache_lens.tolist() == [10, 7]


def test_band_clamp_reads_wired_live_positions():
    builder = make_builder(FLASHMLA_BAND_MASK_MODE)
    flash = make_flash(builder.adapter, tokens=8)
    attach_replay_state(
        flash,
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int64),
        seq_lens=torch.tensor([10, 20], dtype=torch.int64),
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int64),
        positions=torch.arange(8, dtype=torch.int64),
        num_decodes=2,
    )
    # First Q position per request is sample_pos[stride * i] - 1: 4 and 13.
    sample_pos = torch.tensor([5, 0, 0, 0, 14, 0, 0, 0], dtype=torch.int64)
    builder.set_draft_band_source(sample_pos, 4, 16)

    builder.update_draft_decode_metadata(flash)

    # Far from the limit the clamp is a no-op; near it the row is clipped.
    assert flash.used_q.tolist() == [4, 3]


def test_eager_limit_context_takes_precedence_over_wired_source():
    builder = make_builder(FLASHMLA_BAND_MASK_MODE)
    flash = make_flash(builder.adapter, tokens=8)
    attach_replay_state(
        flash,
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int64),
        seq_lens=torch.tensor([10, 20], dtype=torch.int64),
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int64),
        positions=torch.arange(8, dtype=torch.int64),
        num_decodes=2,
    )
    sample_pos = torch.tensor([5, 0, 0, 0, 14, 0, 0, 0], dtype=torch.int64)
    builder.set_draft_band_source(sample_pos, 4, 16)

    with builder.limit_query_positions(torch.tensor([1, 9], dtype=torch.int64), 10):
        builder.update_draft_decode_metadata(flash)

    # The host-gated context (limit 10) wins over the wired source (limit 16).
    assert flash.used_q.tolist() == [4, 1]


def test_prepare_graph_forward_repoints_positions_to_live_buffer():
    builder = make_builder(FLASHMLA_CAUSAL_MASK_MODE)
    flash = make_flash(builder.adapter)
    attach_replay_state(
        flash,
        query_start_loc=torch.tensor([0, 2, 4], dtype=torch.int64),
        seq_lens=torch.tensor([10, 20], dtype=torch.int64),
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        # The capture-time dummy zeros tensor that must be replaced.
        positions=torch.zeros(4, dtype=torch.int64),
        num_decodes=2,
    )
    live_positions = torch.arange(64, dtype=torch.int64)
    speculator = AscendDFlashSpeculator.__new__(AscendDFlashSpeculator)
    speculator.input_buffers = SimpleNamespace(positions=live_positions)
    metadata = {"self_attn": SimpleNamespace(external_flashmla=flash)}

    with patch.object(DFlashSpeculator, "_prepare_graph_forward", lambda self, num_reqs, md: None):
        speculator._prepare_graph_forward(2, metadata)
    assert flash.replay_state.positions is live_positions

    # Without capture metadata there is nothing to repoint.
    with patch.object(DFlashSpeculator, "_prepare_graph_forward", lambda self, num_reqs, md: None):
        speculator._prepare_graph_forward(2, None)


def test_run_fullgraph_shortcuts_when_backend_updates_metadata():
    sentinel = object()
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    cases = [
        # GQA drafts: length prep and FlashAttn tiling already run in-graph.
        SimpleNamespace(attn_backends={"self_attn": AscendFlashAttentionBackend}),
        # MLA drafts with in-graph FlashMLA refresh wired up.
        SimpleNamespace(
            attn_backends={"self_attn": AscendMLABackend},
            supports_decode_metadata_update=True,
        ),
    ]
    for speculator in cases:
        manager.speculator = speculator
        with patch.object(DFlashCudaGraphManager, "run_fullgraph", lambda self, desc: sentinel):
            assert manager.run_fullgraph(SimpleNamespace()) is sentinel


def test_run_fullgraph_keeps_updatable_replay_without_support():
    manager = DFlashAclGraphManager.__new__(DFlashAclGraphManager)
    manager.speculator = SimpleNamespace(
        attn_backends={"self_attn": AscendMLABackend},
        supports_decode_metadata_update=False,
        draft_graph_replay_metadata=None,
    )
    # FIA-style replay still requires host-built metadata.
    try:
        manager.run_fullgraph(SimpleNamespace())
    except AssertionError as exc:
        assert "FIA graph replay requires attention metadata" in str(exc)
    else:
        raise AssertionError("expected the updatable replay metadata assertion")
