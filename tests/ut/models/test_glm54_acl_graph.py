# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.models.glm54.acl_graph import DecodeBuffers, init_replicated_draft_graph, refresh_decode_buffers


def builder():
    return NS(
        vllm_config=NS(
            scheduler_config=NS(max_num_batched_tokens=8, max_num_seqs=4),
            compilation_config=NS(max_cudagraph_capture_size=8),
            parallel_config=NS(prefill_context_parallel_size=2),
        )
    )


def batch(rows, live, base=0, pcp=False):
    slots = torch.arange(rows) + base
    return NS(
        num_actual_tokens=live,
        num_input_tokens=rows,
        positions=slots + 10,
        slot_mapping=slots,
        query_start_loc=torch.arange(0, rows + 1, 2),
        seq_lens=torch.arange(rows // 2) + base + 2,
        block_table=torch.full((rows // 2, 2), base),
        pcp_partitioned=pcp,
        pcp_has_global_prefill=False,
        pcp_slot_mapping=torch.arange(2 * rows) + base,
        dcp_context=NS(
            kv_gather_block_ids=None,
            slot_mapping=slots + 1,
            block_table=torch.full((rows // 2, 2), base + 1),
            seq_lens=torch.arange(rows // 2) + base,
        ),
    )


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16])
def test_replay_uses_current_slots_and_separate_banks(dtype):
    main, window = builder(), builder()
    first, local = batch(8, 8), batch(8, 8, 8)
    refresh_decode_buffers(main, first)
    refresh_decode_buffers(window, local)

    def lookup(cache, slots, positions):
        return torch.where(positions >= 0, cache[slots.clamp_min(0)], 0)

    cache = torch.arange(32).to(dtype)
    replay = torch.jit.trace(lookup, (cache, first.slot_mapping, first.positions))
    for base, rows, live in [(4, 4, 3), (3, 8, 6), (0, 8, 0)]:
        current = batch(rows, live, base)
        refresh_decode_buffers(main, current)
        assert current.slot_mapping.data_ptr() == first.slot_mapping.data_ptr()
        assert current.cum_query_lens.data_ptr() == first.query_start_loc[1:].data_ptr()
        assert first.slot_mapping[live:].eq(-1).all()
        assert first.dcp_context.slot_mapping[live:].eq(-1).all()
        assert first.block_table[0, 0] == base and first.dcp_context.block_table[0, 0] == base + 1
        assert first.cum_query_lens[-1] == rows
        expected = torch.zeros_like(cache[:8])
        expected[:live] = cache[base : base + live]
        torch.testing.assert_close(replay(cache, first.slot_mapping, first.positions), expected)
        assert local.slot_mapping.tolist() == list(range(8, 16))


def test_pcp_preserves_peer_rows_and_rejects_prefill():
    buffers = DecodeBuffers(builder().vllm_config)
    m = batch(4, 1, pcp=True)
    m.slot_mapping = m.pcp_slot_mapping
    buffers.refresh(m)
    assert m.slot_mapping.tolist() == list(range(8))
    assert m.positions.tolist() == [10, -1, -1, -1]
    m.dcp_context.kv_gather_block_ids = torch.tensor([1])
    with pytest.raises(ValueError, match="prefill"):
        buffers.refresh(m)


def test_layout_change_cannot_replace_capture_address():
    b = builder()
    m = batch(4, 4)
    refresh_decode_buffers(b, m)
    changed = batch(4, 4)
    changed.block_table = changed.block_table.int()
    with pytest.raises(ValueError, match="layout changed"):
        refresh_decode_buffers(b, changed)


def test_legacy_and_context_only_keep_native_dispatch():
    assert not init_replicated_draft_graph(NS(), None)
    assert not init_replicated_draft_graph(NS(_replicated_pcp_draft=True, context_kv_only=True), None)


def test_replicated_graph_uses_global_aux_rows(monkeypatch):
    modes = NS(FULL=1, FULL_DECODE_ONLY=2)
    monkeypatch.setitem(sys.modules, "vllm.config.compilation", NS(CUDAGraphMode=modes))
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backend", NS(AttentionCGSupport=NS(UNIFORM_BATCH=NS(value=1))))
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils",
        NS(get_eagle3_aux_layers_from_config=lambda spec: spec.layers),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.worker.v2.spec_decode.dflash.aclgraph",
        NS(DFlashAclGraphManager=lambda config, device, mode, **kw: NS(mode=mode, **kw)),
    )
    model = NS(hf_text_config=NS(model_type="glm_loop_text"), dtype=torch.bfloat16, get_hidden_size=lambda: 4)
    runner = NS(
        vllm_config=NS(model_config=model),
        _replicated_pcp_draft=True,
        context_kv_only=False,
        attn_cg_support=NS(min_cg_support=NS(value=0)),
        speculative_config=NS(layers=(1, 4, 8)),
        _aux_staging=None,
        max_num_reqs=3,
        num_query_per_req=8,
        device="cpu",
        _num_graph_context_tokens=lambda n: 8 * n,
    )
    full = NS(decode_mode=lambda: modes.FULL)
    assert not init_replicated_draft_graph(runner, full)
    runner.attn_cg_support.min_cg_support.value = 1
    assert not init_replicated_draft_graph(runner, NS(decode_mode=lambda: 0))
    assert init_replicated_draft_graph(runner, full)
    assert runner._aux_staging.shape == (24, 12)
    assert runner._aux_staging.dtype == torch.bfloat16
    manager = runner.query_cudagraph_manager
    assert manager.speculator is runner and manager.mode == modes.FULL_DECODE_ONLY
    assert manager.decode_query_lens == {8: 3}
