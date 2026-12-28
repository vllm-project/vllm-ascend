# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector, MooncakePushConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullConnectorWorker
from vllm_ascend.models.deepseek_v41 import decoder_replay_state as replay_mod
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers

C, S, D = replay_mod._DP_FLAG_COMPACT, replay_mod._DP_FLAG_SKIP, replay_mod._DP_FLAG_DUMMY


@pytest.fixture
def state(monkeypatch):
    monkeypatch.setattr(replay_mod, "get_mrv2_in_profile_run", lambda: False)
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=32),
        cache_config=SimpleNamespace(block_size=2),
        parallel_config=SimpleNamespace(data_parallel_size=1, tensor_parallel_size=1),
    )
    st = replay_mod.DecoderReplayState(cfg, AscendDecoderReplayLayers(2, lambda *s: s, []), torch.device("cpu"))
    st.slots = torch.empty((1, 32), dtype=torch.int64)
    monkeypatch.setattr(st, "_gather", Mock())
    monkeypatch.setattr(st, "_build_metadata", Mock(return_value={}))
    return st


def _enable_dp(state, monkeypatch, peer_flags: int, peer_tokens: int = 4):
    state.layers.window, state.config.scheduler_config.max_num_batched_tokens = 128, 8192
    state.config.parallel_config.data_parallel_size, state.config.parallel_config.tensor_parallel_size = 2, 4
    state.rows = torch.zeros(256, dtype=torch.int64)
    monkeypatch.setattr(replay_mod, "should_skip_allreduce_across_dp_group", lambda _: False)
    monkeypatch.setattr(replay_mod, "should_skip_dp_coordination", lambda: False)
    monkeypatch.setattr(replay_mod, "get_dp_group", lambda: SimpleNamespace(rank_in_group=0, cpu_group=object()))
    peer = torch.tensor([peer_flags, peer_tokens], dtype=torch.int32)
    monkeypatch.setattr(replay_mod.dist, "all_reduce", lambda t, group=None: t.__setitem__((slice(None), 1), peer))


def _chunk(
    q: int, seq: int, prefill: int, *, computed=None, prefilling=True, runs_as_decode=None, dummy=False, padded=None
):
    padded = q if padded is None else padded
    pos, slots = torch.zeros(padded, dtype=torch.int64), torch.full((1, padded), -1, dtype=torch.int64)
    pos[:q], slots[0, :q] = torch.arange(seq - q, seq), torch.arange(q)
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens_after_padding=padded,
        query_start_loc=torch.tensor([0, q], dtype=torch.int32),
        query_start_loc_np=np.array([0, q], dtype=np.int32),
        is_prefilling_np=np.array([prefilling], dtype=np.bool_),
        prefill_runs_as_decode_np=None if runs_as_decode is None else np.array([runs_as_decode], dtype=np.bool_),
        idx_mapping_np=np.array([0], dtype=np.int32),
        seq_lens=torch.tensor([seq], dtype=torch.int32),
        seq_lens_np=np.array([seq], dtype=np.int32),
        prefill_len_np=np.array([prefill], dtype=np.int32),
        num_computed_prefill_tokens_np=np.array([seq - q if computed is None else computed], dtype=np.int32),
        positions=pos,
        max_query_len=q,
        attn_state=None,
        is_dummy=dummy,
    )
    return replay_mod.DecoderReplayInputs(
        batch, (torch.zeros((1, 1), dtype=torch.int32),), slots, [], torch.zeros(1, dtype=torch.int32)
    )


@pytest.mark.parametrize(
    ("q", "seq", "prefill", "computed", "expect_skip", "expect_kept", "expect_floor", "expect_compact"),
    [
        (200, 200, 500, None, True, 1, 199, True),  # far chunk (tail_start=244)
        (100, 300, 500, None, False, 56, 244, True),  # straddling tail_start
        (1, 371, 500, None, False, 1, 244, False),  # floor active at computed=370
        (1, 372, 500, 370, False, 1, 244, False),  # optimistic seq_lens_np uses computed=370
        (100, 471, 500, None, False, 100, None, False),  # floor expires at computed=371
        (1, 8193, 8704, None, True, 1, 8192, False),  # 1-token far chunk
    ],
)
def test_stateless_tail_replay_plan(
    state, q, seq, prefill, computed, expect_skip, expect_kept, expect_floor, expect_compact
):
    state.layers.window, state.config.scheduler_config.max_num_batched_tokens = 128, 8192
    plan = state._build_replay_plan(_chunk(q, seq, prefill, computed=computed))
    floor = None if plan.decoder_replay_floor is None else plan.decoder_replay_floor.tolist()
    assert (plan.skip_all_local, plan.kept_lens.tolist(), plan.requires_compaction, floor) == (
        expect_skip,
        [expect_kept],
        expect_compact,
        None if expect_floor is None else [expect_floor],
    )


def _cfg(
    *,
    pcp=1,
    dcp=1,
    pp=1,
    mode=CUDAGraphMode.NONE,
    cap=0,
    policy="fcfs",
    batched=32,
    long_th=0,
    vl=False,
    draft=0,
    drop=0,
):
    spec = (
        None
        if not (draft or drop)
        else SimpleNamespace(
            max_num_new_slots_for_drafting=draft, enable_adaptive_verification=bool(drop), num_speculative_tokens=drop
        )
    )
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp, pipeline_parallel_size=pp
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=mode, max_cudagraph_capture_size=cap),
        scheduler_config=SimpleNamespace(
            max_num_seqs=4, max_num_batched_tokens=batched, policy=policy, long_prefill_token_threshold=long_th
        ),
        model_config=SimpleNamespace(supports_multimodal_inputs=vl),
        speculative_config=spec,
    )


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        (_cfg(), 4),
        (_cfg(vl=True), 4),
        (_cfg(draft=2), 4),
        (_cfg(mode=CUDAGraphMode.FULL_DECODE_ONLY, cap=4), 8),
        (_cfg(mode=CUDAGraphMode.FULL_DECODE_ONLY, cap=0), None),
        (_cfg(mode=CUDAGraphMode.FULL_DECODE_ONLY, cap=4, vl=True), None),
        (_cfg(mode=CUDAGraphMode.FULL, cap=4), None),
        (_cfg(policy="priority"), None),
        (_cfg(batched=2), None),
        (_cfg(long_th=2), None),
        (_cfg(draft=5, drop=3), None),
        (_cfg(pcp=2), 4),
        (_cfg(pcp=2, dcp=2), None),
        (_cfg(pp=2), None),
    ],
)
def test_skip_tail_min_remaining_guards(cfg, expected):
    assert replay_mod._skip_tail_min_remaining(cfg, window=2) == expected


@pytest.mark.parametrize(
    ("prod", "cons", "push", "ok"),
    [(True, False, False, True), (False, True, False, False), (True, False, True, False)],
)
def test_tail_skip_kv_connector_guards(state, monkeypatch, prod, cons, push, ok):
    conn = (
        MooncakePushConnector.__new__(MooncakePushConnector)
        if push
        else MooncakePullConnector.__new__(MooncakePullConnector)
    )
    if not push:
        conn.connector_worker = MooncakePullConnectorWorker.__new__(MooncakePullConnectorWorker)
    state.config.kv_transfer_config = SimpleNamespace(is_kv_producer=prod, is_kv_consumer=cons)
    monkeypatch.setattr(replay_mod, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(replay_mod, "get_kv_transfer_group", lambda: conn)
    assert state._kv_connector_allows_tail_skip() is ok


@pytest.mark.parametrize(
    ("keeps_row", "has_mm", "prefilling", "expect_skip", "expect_actual"),
    [
        (False, False, True, True, 1),
        (True, False, True, False, 8),
        (False, True, True, False, 2),
        (False, False, False, False, 8),
    ],
)
def test_tail_skip_request_guards(state, keeps_row, has_mm, prefilling, expect_skip, expect_actual):
    state.keeps_rows[0], state.has_mm_req[0] = keeps_row, has_mm
    state.prepare(_chunk(8, 8, 12, prefilling=prefilling), CUDAGraphMode.NONE)
    assert (state.layers.skip_decoder, state.num_actual_tokens) == (expect_skip, expect_actual)


@pytest.mark.parametrize(
    ("peer_flags", "local_dummy", "expect_skip", "expect_veto"),
    [
        (C | S, False, True, False),
        (D, False, True, False),
        (C | S, True, True, False),
        (D, True, False, False),
        (C, False, False, True),
    ],
)
def test_dp_skip_coordination(state, monkeypatch, peer_flags, local_dummy, expect_skip, expect_veto):
    _enable_dp(state, monkeypatch, peer_flags)
    monkeypatch.setattr(replay_mod, "shared_expert_dp_enabled", lambda: True)
    state.prepare(_chunk(200, 200, 500, prefilling=not local_dummy, dummy=local_dummy), CUDAGraphMode.NONE)
    assert state.layers.skip_decoder is expect_skip
    if not expect_veto:
        state._gather.assert_not_called()
        return
    assert (state.num_actual_tokens, state.num_tokens, state.dp_tokens.tolist()) == (1, 4, [4, 4])
    assert state.layers.rows is not None and state.layers.rows.numel() == 4
    assert state._gather.call_args.kwargs["decoder_replay_floor"].tolist() == [199]


@pytest.mark.parametrize(("q", "seq", "padded", "runs_as_decode"), [(5, 305, 8, None), (1, 301, 4, True)])
def test_floor_only_preserves_padding_phase_and_cut_visibility(state, monkeypatch, q, seq, padded, runs_as_decode):
    _enable_dp(state, monkeypatch, peer_flags=1, peer_tokens=2)
    state.layers.first_swa_prefix, state.config.model_config = "cut.swa", SimpleNamespace(max_model_len=1024)
    monkeypatch.setattr(replay_mod, "get_cos_and_sin_dsa", lambda pos, use_cache=False: (pos, pos))
    seen: dict[str, Any] = {}

    def entry(tag):
        return (
            0,
            ["cut.swa", "dec.swa"],
            SimpleNamespace(build=lambda _i, c, **_k: seen.setdefault(tag, c), take_device_metadata_tasks=lambda: []),
        )

    state.builders, state.first_swa_builder = [entry("dec")], entry("cut")
    monkeypatch.setattr(state, "_build_metadata", replay_mod.DecoderReplayState._build_metadata.__get__(state))
    state.prepare(_chunk(q, seq, 500, runs_as_decode=runs_as_decode, padded=padded), CUDAGraphMode.NONE)
    dec, cut = seen["dec"], seen["cut"]
    assert not state.layers.skip_decoder and state.layers.rows is None and state.layers.context_factory is not None
    assert (dec.replay_start.tolist(), cut.replay_start.tolist(), dec.is_prefilling.tolist()) == (
        [244],
        [0],
        [not bool(runs_as_decode)],
    )
    assert (dec.num_actual_tokens, dec.num_input_tokens, dec.slot_mapping.tolist()) == (
        q,
        padded,
        list(range(q)) + [-1] * (padded - q),
    )


@pytest.mark.parametrize(
    ("q", "seq", "veto", "expect_skip", "expect_kept", "expect_floor"),
    [
        (200, 200, False, True, None, None),  # far chunk: global PCP skip
        (200, 200, True, False, [1], [199, 199]),  # far chunk + DP veto: 1-row PCP compact
        (100, 300, False, False, [56], [244, 244]),  # straddling tail_start: PCP compact
        (40, 340, False, False, None, [244, 244]),  # uncompacted tail: PCP floor-only metadata
        (2, 2, True, False, None, None),  # cold far chunk without compaction: no inner floor on veto
    ],
)
def test_pcp_tail_skip_compact_and_floor(state, monkeypatch, q, seq, veto, expect_skip, expect_kept, expect_floor):
    state.layers.window, state.config.scheduler_config.max_num_batched_tokens = 128, 8192
    state.config.parallel_config.prefill_context_parallel_size = 2
    state.config.model_config = SimpleNamespace(max_model_len=1024)
    state.rows = torch.zeros(256, dtype=torch.int64)
    if veto:
        _enable_dp(state, monkeypatch, peer_flags=C, peer_tokens=4)
        state.config.parallel_config.tensor_parallel_size = 1
    n_seg, local_q = (2, q // 2) if q >= 4 else (1, 1)
    q_loc = [0, q // 4, local_q] if n_seg == 2 else [0, 1]
    s_lens = [seq - q + q // 4, seq] if n_seg == 2 else [seq]
    local_batch = SimpleNamespace(
        num_reqs=n_seg,
        num_tokens_after_padding=local_q,
        query_start_loc=torch.tensor(q_loc, dtype=torch.int32),
        query_start_loc_np=np.array(q_loc, dtype=np.int32),
        is_prefilling_np=np.ones(n_seg, dtype=np.bool_),
        idx_mapping_np=np.zeros(n_seg, dtype=np.int32),
        seq_lens=torch.tensor(s_lens, dtype=torch.int32),
        seq_lens_np=np.array(s_lens, dtype=np.int32),
        positions=torch.arange(local_q, dtype=torch.int64),
        max_query_len=local_q,
        attn_state=None,
        is_dummy=False,
    )
    pcp_ctx = SimpleNamespace(
        global_batch=SimpleNamespace(
            num_reqs=1,
            query_start_loc_np=np.array([0, q], dtype=np.int32),
            seq_lens_np=np.array([seq], dtype=np.int32),
            prefill_len_np=np.array([500], dtype=np.int32),
            num_computed_prefill_tokens_np=np.array([seq - q], dtype=np.int32),
            is_prefilling_np=np.array([True], dtype=np.bool_),
            idx_mapping_np=np.array([0], dtype=np.int32),
        )
    )
    inp = replay_mod.DecoderReplayInputs(
        local_batch,
        (torch.zeros((1, 1), dtype=torch.int32),),
        torch.arange(q, dtype=torch.int64).unsqueeze(0),
        [],
        torch.zeros(n_seg, dtype=torch.int32),
        pcp_ctx,
    )
    build_pcp = Mock(return_value=object())
    seen: dict[str, Any] = {}
    monkeypatch.setattr(state, "_build_replay_pcp_context", build_pcp)
    if expect_kept is None and expect_floor is not None:
        monkeypatch.setattr(replay_mod, "get_cos_and_sin_dsa", lambda pos, use_cache=False: (pos, pos))
        state.builders = [
            (
                0,
                ["dec.swa"],
                SimpleNamespace(
                    build=lambda _i, c, **kw: seen.update(c=c, kw=kw), take_device_metadata_tasks=lambda: []
                ),
            )
        ]
        monkeypatch.setattr(state, "_build_metadata", replay_mod.DecoderReplayState._build_metadata.__get__(state))

    state.prepare(inp, CUDAGraphMode.NONE)
    assert state.layers.skip_decoder is expect_skip
    if expect_kept is not None:
        assert build_pcp.call_args.args[1].tolist() == expect_kept
        assert state._gather.call_args.args[0].encoder_replay_start.tolist() == expect_floor
    elif expect_floor is not None:
        assert state.layers.rows is None and seen["c"].pcp_context is pcp_ctx and seen["c"].pcp_cache_group_idx == 0
        assert seen["c"].replay_start.tolist() == expect_floor and seen["c"].slot_mapping.tolist() == list(range(q))
        assert seen["kw"]["build_compressor_metadata"] is False
    else:
        build_pcp.assert_not_called()
        state._gather.assert_not_called()
        assert state._has_floor_metadata is False
