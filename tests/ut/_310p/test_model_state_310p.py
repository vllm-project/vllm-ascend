# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for 310P model-state classes."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend._310p.attention.gdn_310 import AscendGatedDeltaNetAttention310
from vllm_ascend._310p.models.qwen4_exp.model_state import AscendQwen4Exp310ModelState
from vllm_ascend._310p.worker.v2.model_state import (
    Ascend310PMambaHybridModelState,
    Ascend310PModelState,
)
from vllm_ascend._310p.worker.v2.sampler import Ascend310PSampler
from vllm_ascend.worker.v2.model_states.default import AscendModelState
from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState


def test_310p_hybrid_postprocess_filters_padding_indices() -> None:
    state = object.__new__(Ascend310PMambaHybridModelState)
    state.num_accepted_tokens_gpu = torch.zeros(4, dtype=torch.int32)
    state._num_accepted_tokens_cpu = np.zeros(4, dtype=np.int32)
    state._align_mode = False
    state.prefix_caching = False
    state.recoverssm = None
    idx_mapping = torch.tensor([0, -1, 2], dtype=torch.int32)

    state.postprocess_state(idx_mapping, num_sampled=3)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, np.array([3, 0, 3, 0], dtype=np.int32))

    num_sampled = torch.tensor([2, 9, 4], dtype=torch.int32)
    state.postprocess_state(idx_mapping, num_sampled=num_sampled)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, np.array([2, 0, 4, 0], dtype=np.int32))


def test_310p_hybrid_model_state_initializes_full_upstream_contract() -> None:
    assert issubclass(Ascend310PMambaHybridModelState, AscendMambaHybridModelState)
    state = object.__new__(Ascend310PMambaHybridModelState)
    state.max_num_reqs = 4
    state._align_mode = False
    state.prefix_caching = False
    recover_state = object()
    config = object()
    model = object()
    encoder_cache = object()
    device = torch.device("cpu")

    def init_parent(self, *_args):
        self.recoverssm = recover_state

    with (
        patch.object(AscendMambaHybridModelState, "__init__", side_effect=init_parent, autospec=True) as parent_init,
        patch.object(Ascend310PMambaHybridModelState, "_replace_310p_rope_state") as replace_rope,
        # CPU-only UT never registers PrivateUse1 hooks, so the pinned
        # staging allocation must be disabled here.
        patch(
            "vllm_ascend._310p.worker.v2.model_state.is_pin_memory_available",
            return_value=False,
        ),
    ):
        Ascend310PMambaHybridModelState.__init__(state, config, model, encoder_cache, device)
    parent_init.assert_called_once_with(state, config, model, encoder_cache, device)
    replace_rope.assert_called_once_with(encoder_cache)
    assert state.recoverssm is recover_state
    assert isinstance(state._capture_seq_lens_by_ptr, dict)


def test_model_state_uses_greedy_sampler() -> None:
    model_state = object.__new__(Ascend310PModelState)
    model_state.rope_state = None
    # AscendModelState.prepare_inputs probes the engram hook via self.model.
    model_state.model = SimpleNamespace()

    model_inputs = model_state.prepare_inputs(SimpleNamespace(), req_states=None)
    sampler, speculator = model_state.custom_sampler(object())

    assert model_inputs == {}
    assert isinstance(sampler, Ascend310PSampler)
    assert speculator is None


def test_model_state_refreshes_full_graph_seq_lens_buffers() -> None:
    model_state = object.__new__(Ascend310PModelState)
    model_state._capture_seq_lens_by_ptr = {}
    shared_capture_buffer = torch.full((4,), -1, dtype=torch.int32)
    second_capture_buffer = torch.full((3,), -1, dtype=torch.int32)

    model_state._record_capture_seq_lens(shared_capture_buffer[:2])
    model_state._record_capture_seq_lens(shared_capture_buffer)
    model_state._record_capture_seq_lens(second_capture_buffer)
    model_state._refresh_capture_seq_lens(torch.tensor([17, 9], dtype=torch.int32))

    torch.testing.assert_close(shared_capture_buffer, torch.tensor([17, 9, 0, 0], dtype=torch.int32))
    torch.testing.assert_close(second_capture_buffer, torch.tensor([17, 9, 0], dtype=torch.int32))


def test_model_state_only_refreshes_seq_lens_for_full_runtime() -> None:
    model_state = object.__new__(Ascend310PModelState)
    capture_seq_lens = torch.full((2,), -1, dtype=torch.int32)
    model_state._capture_seq_lens_by_ptr = {}
    capture_batch = SimpleNamespace(seq_lens=capture_seq_lens)
    input_batch = SimpleNamespace(seq_lens=torch.tensor([11, 12], dtype=torch.int32))

    with patch.object(AscendModelState, "prepare_attn", return_value={}):
        model_state.prepare_attn(
            capture_batch,
            CUDAGraphMode.NONE,
            (),
            object(),
            [],
            object(),
            for_capture=True,
        )
        model_state.prepare_attn(input_batch, CUDAGraphMode.PIECEWISE, (), object(), [], object())
        torch.testing.assert_close(capture_seq_lens, torch.full((2,), -1, dtype=torch.int32))

        model_state.prepare_attn(input_batch, CUDAGraphMode.FULL, (), object(), [], object())
        torch.testing.assert_close(capture_seq_lens, input_batch.seq_lens)


def test_qwen4_long_graph_uses_context_resolved_after_model_load():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32768))
    state._graph_arange = torch.arange(2048)
    state._graph_qsa_capacity = 1
    state._visible_kv = None
    state._qsa_rows = None
    state._qsa_compress_ratio = 4

    # KV cache sizing can reduce the configured context before graph capture.
    state.vllm_config.model_config.max_model_len = 9473
    state._init_qsa_graph_inputs()

    assert state._qsa_rows is not None
    assert state._qsa_rows[0][3].shape == (9473,)
    assert state._qsa_rows[0][4].shape == (2368,)
    assert state._graph_group_columns[-1].item() == 2367


def test_qsa_verify_reuses_visible_kv_buffers_without_indexer():
    from vllm_ascend._310p.models.qwen4_exp.qsa_sparse import graph_paged_qsa

    state = object.__new__(AscendQwen4Exp310ModelState)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4))
    state._graph_arange = torch.arange(4)
    state._graph_qsa_capacity = 2
    state._graph_query_len = 2
    state._visible_kv = None
    cache = (torch.zeros(2, 2, 1, 1), torch.zeros(2, 2, 1, 1))
    state._graph_qsa_layers = [
        SimpleNamespace(
            layer_name="main", kv_cache=cache, indexer=SimpleNamespace(raw_key_cache=SimpleNamespace(prefix="raw"))
        )
    ]
    batch = SimpleNamespace(num_tokens_after_padding=2, num_tokens=2, num_reqs=1, seq_lens_np=np.array([2]))
    metadata = dict(
        main=SimpleNamespace(slot_mapping=torch.tensor([2, 3]), block_table=torch.tensor([[1, 0]])),
        raw=SimpleNamespace(logical_positions=torch.tensor([0, 1]), token_to_req=torch.tensor([0, 0])),
    )
    captured = state._prepare_qsa_inputs(batch, metadata, True, None)
    replay = state._prepare_qsa_inputs(batch, metadata, False, None)
    assert captured.selection.indices.data_ptr() == replay.selection.indices.data_ptr()
    q = torch.zeros(2, 1, 1)
    out = torch.empty_like(q)
    graph_paged_qsa(None, None, None, q, q, torch.tensor([2.0, 4.0]).view_as(q), cache, out, captured, 1.0, 4)
    assert out.flatten().tolist() == [2.0, 3.0]


def test_qwen4_native_decode_allocates_sparse_inputs_below_budget():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=1024))
    state._graph_arange = torch.arange(2048)
    state._graph_qsa_capacity = 1
    state._visible_kv = None
    state._qsa_rows = None
    state._qsa_compress_ratio = 4

    state._init_qsa_graph_inputs()
    assert state._qsa_rows is None

    state._use_native_qsa_decode = True
    state._init_qsa_graph_inputs()
    assert state._qsa_rows[0][3].shape == (2048,)
    assert state._qsa_rows[0][4].shape == (512,)


def test_qwen4_commits_only_gdn_state_when_a_verified_request_returns_to_plain_decode(monkeypatch):
    monkeypatch.setattr(Ascend310PMambaHybridModelState, "preprocess_state", lambda *args: None)
    monkeypatch.setattr(Ascend310PMambaHybridModelState, "mamba_prefix_caching", property(lambda _: False))
    state = object.__new__(AscendQwen4Exp310ModelState)
    gdn = Mock(spec=AscendGatedDeltaNetAttention310)
    gdn.conv_kernel_size = 4
    conv = torch.arange(88).reshape(11, 4, 2)
    ssm = torch.arange(11).reshape(11, 1)
    gdn.kv_cache = (conv, ssm)
    state.vllm_config = SimpleNamespace(
        num_speculative_tokens=1,
        compilation_config=SimpleNamespace(static_forward_context={"gdn": gdn, "ple": object()}),
    )
    state._num_accepted_tokens_cpu = np.array([2, 1, 2, 2, 2])
    blocks = np.array([[4, 2], [5, 8], [6, 1], [3, 7], [9, 10]])
    batch = SimpleNamespace(
        idx_mapping_np=np.array([2, 0, 3, 1, 4]),
        num_scheduled_tokens=np.array([1, 2, 1, 1, 1]),
        is_prefilling_np=np.array([False, False, True, False, False]),
        block_tables_np=(blocks,),
    )
    config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["gdn", "ple"])])
    expected_conv = conv.clone()
    expected_conv[4, :3] = conv[4, 1:]
    expected_conv[9, :3] = conv[9, 1:]
    expected_ssm = ssm.clone()
    expected_ssm[4] = ssm[2]
    expected_ssm[9] = ssm[10]
    state.preprocess_state(batch, (), config, torch.empty(0))
    torch.testing.assert_close(conv, expected_conv)
    torch.testing.assert_close(ssm, expected_ssm)
    np.testing.assert_array_equal(state._num_accepted_tokens_cpu, [2, 1, 2, 2, 2])


def test_qwen4_ple_ngram_context_uses_accepted_host_tokens():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.ngram_context_len = 2
    state.ngram_eos_token_id = 99
    state.ngram_context = torch.full((4, 2), -1, dtype=torch.int32)
    batch = SimpleNamespace(
        pcp=None,
        num_reqs=3,
        idx_mapping_np=np.array([2, 0, 1], dtype=np.int32),
        num_computed_tokens_np=np.array([3, 1, 0], dtype=np.int32),
    )
    req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(
            cpu=torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]], dtype=torch.int32)
        )
    )

    context = state._prepare_ngram_context(batch, req_states)

    assert context is state.ngram_context
    assert context.tolist() == [[31, 32], [99, 10], [99, 99], [99, 99]]


def test_qwen4_qsa_shared_groups_reject_split_cache_roles():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state._graph_qsa_layers = tuple(
        SimpleNamespace(
            layer_name=f"main.{i}",
            indexer=SimpleNamespace(
                raw_key_cache=SimpleNamespace(prefix=f"raw.{i}"),
                compressed_key_cache=SimpleNamespace(prefix=f"compressed.{i}"),
            ),
        )
        for i in range(2)
    )
    roles = ("main", "raw", "compressed")
    groups = [SimpleNamespace(layer_names=[f"{role}.0", f"{role}.1"]) for role in roles]
    config = SimpleNamespace(kv_cache_groups=groups)
    state._validate_shared_qsa_cache_groups(config)
    for i, role in enumerate(roles):
        split = [groups[j] for j in range(len(groups)) if j != i]
        split.extend(SimpleNamespace(layer_names=[f"{role}.{layer}"]) for layer in range(2))
        with pytest.raises(ValueError, match=f"shared {role} QSA cache group"):
            state._validate_shared_qsa_cache_groups(SimpleNamespace(kv_cache_groups=split))


def test_native_replay_refreshes_qsa_tables(monkeypatch):
    monkeypatch.setattr("vllm_ascend.models.qwen4_exp.model_state.use_qwen4_compatibility_backend", lambda: True)
    state = object.__new__(AscendQwen4Exp310ModelState)
    state._use_native_qsa_decode = True
    state._align_mode = state.prefix_caching = False
    state._decode_graph = True
    state.vllm_config = SimpleNamespace(num_speculative_tokens=0)
    state._graph_query_len = 1
    state._qsa_compress_ratio = 4
    state._graph_qsa_capacity = 1
    state._visible_kv = None
    state._graph_qsa_storage = torch.zeros(18, dtype=torch.long)
    state._qsa_rows = (state._graph_qsa_storage.split((1, 1, 1, 12, 3)),)
    state._host_columns = np.arange(12, dtype=np.int64)
    state._graph_main_columns = torch.arange(12)
    state._graph_group_columns = torch.arange(3)
    state._graph_ple = (torch.zeros(1), torch.zeros(1), torch.zeros(1))
    indexer = SimpleNamespace(
        raw_key_cache=SimpleNamespace(prefix="raw"),
        compressed_key_cache=SimpleNamespace(prefix="compressed", kv_cache=torch.zeros(9, 1, 1, 2)),
    )
    layer = SimpleNamespace(layer_name="main", indexer=indexer, kv_cache=[torch.empty(9, 4, 1, 2)])
    state._graph_qsa_layers = (layer,)
    groups = [[SimpleNamespace(layer_names=[name])] for name in ("compressed", "main", "raw", "gdn")]
    batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=1,
        num_tokens_after_padding=1,
        num_reqs_after_padding=1,
        is_prefilling_np=np.array([False]),
        is_single_token_decode=True,
        pcp=None,
        seq_lens=torch.tensor([9]),
    )
    main = SimpleNamespace(block_table=torch.tensor([[4, 2, 6]]), slot_mapping=torch.tensor([24]))
    with patch.object(
        Ascend310PMambaHybridModelState, "prepare_attn", autospec=True, return_value={"main": main}
    ) as prepare:
        for page in [5, 3]:
            tables = (
                torch.tensor([[page, 7, 2]]),
                main.block_table,
                torch.tensor([[page]]),
                None,
            )
            batch.seq_lens_np = np.array([9])
            batch.block_tables_np = tuple(t.numpy() if t is not None else None for t in tables)
            state.prepare_attn(batch, CUDAGraphMode.FULL, tables, None, groups, None)
            assert prepare.call_args.args[5] == [[], groups[1], [], groups[3]]
            pos, raw, slot, kv, compressed = state._qsa_rows[0]
            assert (pos.item(), raw.item(), slot.item()) == (8, page, 24)
            assert kv.tolist() == [16, 17, 18, 19, 8, 9, 10, 11, 24, 24, 24, 24]
            assert compressed.tolist() == [page, 7, 7]
        batch.req_ids = ["r1"]
        batch.idx_mapping_np = np.array([0])
        state._refresh_capture_seq_lens = Mock()
        tables = (*tables[:3], torch.tensor([[1]]))
        batch.block_tables_np = tuple(t.numpy() for t in tables)

        def step(seq):
            batch.seq_lens_np[0] = seq
            batch.seq_lens[0] = seq
            state.prepare_attn(batch, CUDAGraphMode.FULL, tables, None, groups, None)
            assert pos.item() == seq - 1
            return prepare.call_count

        prepare.reset_mock()
        assert step(5) == 1
        prepared = main.qsa_310_decode_inputs
        _, schedule = prepared.native_inputs(0, 1)
        schedule["length_snapshot"] = pos.clone()
        with pytest.raises(AssertionError, match="DBO"):
            state.prepare_attn(batch, CUDAGraphMode.FULL, tables, None, groups, None, ubatch_idx=1)
        assert step(6) == 1
        assert main.qsa_310_decode_inputs is prepared
        assert not prepared.schedules
        refreshed, next_schedule = prepared.native_inputs(0, 1)
        assert refreshed.positions.item() == 5
        assert next_schedule is not schedule
        state._refresh_capture_seq_lens.assert_called_once_with(batch.seq_lens)
        assert slot.item() == 9
        batch.block_tables_np[3][0, 0] += 1
        assert step(7) == 2
        batch.req_ids[0] = "r2"
        assert step(8) == 3
        batch.idx_mapping_np[0] += 1
        assert step(9) == 4
        assert step(11) == 5
        state._align_mode = state.prefix_caching = True
        assert step(12) == 6
        assert state._native_decode_cache is None
        state._align_mode = state.prefix_caching = False
        assert step(5) == 7
        batch.is_dummy = True
        batch.is_single_token_decode = False
        assert step(6) == 8
        assert state._native_decode_cache is None
        # An uncaptured single-token batch uses native QSA without replaying
        # or dropping the indexer metadata needed by the eager forward.
        state._use_native_qsa_decode = True
        state._graph_qsa_capacity = 1
        batch.is_dummy = False
        batch.is_single_token_decode = True
        batch.block_table_generation = object()
        batch.seq_lens_np[0] = 7
        state.prepare_attn(batch, CUDAGraphMode.NONE, tables, None, groups, None)
        assert prepare.call_args.args[5] is groups
        assert state._native_decode_cache is None
        assert main.qsa_310_decode_inputs.rows[0].positions.item() == 6
        assert main.qsa_310_decode_inputs.use_native
        batch.is_single_token_decode = True
        count = prepare.call_count
        assert step(8) == count + 1
        assert step(9) == count + 1
        batch.block_table_generation = object()
        assert step(10) == count + 2
    assert state._native_replay_layout(groups[:-2]) is None
    assert state._native_replay_layout(groups + [groups[0]]) is None
    assert state._native_replay_layout([[SimpleNamespace(layer_names=["raw", "main"])], groups[0]]) is None


def test_native_qsa_stages_partial_pages_and_remapped_slots():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4163))
    state._graph_arange = torch.arange(2048)
    state._graph_qsa_capacity = 1
    state._visible_kv = None
    state._qsa_compress_ratio = 4
    state._init_qsa_graph_inputs()
    addresses = [t.data_ptr() for t in state._qsa_rows[0]]
    for width in [96, 128, 160]:
        compressed = SimpleNamespace(kv_cache=torch.empty(18, 1, width, 2))
        layer = SimpleNamespace(
            kv_cache=[torch.empty(18, 384, 1, 2)], indexer=SimpleNamespace(compressed_key_cache=compressed)
        )
        for n in [1, 3, 4, 383, 384, 385, 2048, 2049, 3072, 3075, 4096, 4163, 5]:
            main = np.roll(np.arange(15, dtype=np.int32), n)[None, :]
            groups = main[:, ::-1].copy()
            batch = SimpleNamespace(seq_lens_np=np.array([n]), block_tables_np=[main, np.array([[13]]), groups])
            state._stage_native_rows(batch, (0, 1, 2), layer)
            pos, raw, slot, kv, comp = state._qsa_rows[0]
            assert [t.data_ptr() for t in state._qsa_rows[0]] == addresses
            assert (pos.item(), raw.item(), slot.item()) == (
                n - 1,
                13,
                int(main[0, (n - 1) // 384]) * 384 + (n - 1) % 384,
            )
            for rows, table, page, last in [(kv, main, 384, n - 1), (comp, groups, width, max(n // 4 - 1, 0))]:
                cols = torch.arange(rows.numel()).clamp_max(last)
                expected = torch.from_numpy(table[0]).long()[cols // page] * page + cols % page
                torch.testing.assert_close(rows, expected, rtol=0, atol=0)


def test_native_qsa_stages_compact_main_pages_with_remaps():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=9473))
    state._graph_arange = torch.arange(2048)
    state._graph_qsa_capacity = 2
    state._qsa_compress_ratio = 4
    state._use_native_qsa_decode = True
    kv = torch.empty(4, 384, 1, 8)
    layer = SimpleNamespace(
        kv_cache=(kv, kv.clone()),
        indexer=SimpleNamespace(compressed_key_cache=SimpleNamespace(kv_cache=torch.empty(8, 1, 96, 8))),
    )
    state._graph_qsa_layers = (layer,)
    state._init_qsa_graph_inputs()
    assert state._compact_main_pages
    assert state._qsa_rows[0][3].numel() == 25
    address = state._qsa_rows[0][3].data_ptr()
    for first_page in (0, 2):
        tables = (np.array([[first_page, 3], [1, 0]]), np.array([[0], [1]]), np.array([[0, 1], [2, 3]]))
        batch = SimpleNamespace(num_reqs=2, seq_lens_np=np.array([385, 384]), block_tables_np=tables)
        state._stage_native_rows(batch, (0, 1, 2), layer)
        _, _, slot, main_pages, _ = state._qsa_rows[0]
        assert main_pages.data_ptr() == address
        assert main_pages.tolist() == [first_page] + [3] * 24
        assert slot.item() == 3 * 384
        assert state._qsa_rows[1][3].tolist() == [1] * 25


def test_decode_ids_match_ple_with_eos_and_overflow():
    from vllm_ascend._310p.models.qwen4_exp.ple import ple_decode_ngram_ids, ple_ngram_ids

    constants = ([2**62 + 3, 2**60 + 11, 2**61 + 13, 19], [17, 29, 37, 41, 47, 53], [0, 17, 46, 83, 124, 171])
    for history in ([1, 2, 3], [1, 99, 3], [2, 4, 99], [99, 99, 99]):
        expected = ple_ngram_ids(
            torch.tensor([123]),
            torch.tensor([0, 1]),
            torch.tensor([history]),
            *map(torch.tensor, constants),
            99,
            2,
            return_cpu=True,
        )
        actual = ple_decode_ngram_ids(
            torch.tensor([123]), torch.tensor([history]), *map(torch.tensor, constants), 99, 2
        )
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("native", [True, False])
def test_long_qsa_replay_isolates_four_requests_and_remaps_pages(monkeypatch, native):
    monkeypatch.setattr("vllm_ascend.models.qwen4_exp.model_state.use_qwen4_compatibility_backend", lambda: True)
    state = object.__new__(AscendQwen4Exp310ModelState)
    state._use_native_qsa_decode = native
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=13), num_speculative_tokens=0)
    state._decode_graph = True
    state.prefix_caching = False
    state._graph_query_len = 1
    state._graph_arange = torch.arange(4)
    state._qsa_compress_ratio = 4
    state._graph_qsa_capacity = 4
    state._visible_kv = None
    state._graph_ple = (torch.zeros(4), torch.zeros(4), torch.zeros(4))
    state._qsa_rows = None
    indexer = SimpleNamespace(
        raw_key_cache=SimpleNamespace(prefix="raw"),
        compressed_key_cache=SimpleNamespace(prefix="compressed", kv_cache=torch.empty(32, 1, 2, 2)),
    )
    layer = SimpleNamespace(
        layer_name="main", indexer=indexer, kv_cache=(torch.empty(32, 4, 1, 2), torch.empty(32, 4, 1, 2))
    )
    state._graph_qsa_layers = (layer,)
    main = SimpleNamespace(block_table=torch.arange(16).reshape(4, 4), slot_mapping=torch.zeros(4))
    raw = SimpleNamespace(block_table=torch.arange(4).view(4, 1), logical_positions=torch.tensor([2, 4, 7, 12]))
    comp = SimpleNamespace(block_table=torch.arange(8).reshape(4, 2))
    metadata = {"main": main, "raw": raw, "compressed": comp}
    with patch.object(Ascend310PMambaHybridModelState, "prepare_attn", return_value=metadata):
        for n in [4, 1, 3, 2, 4]:
            batch = SimpleNamespace(num_tokens=n, num_tokens_after_padding=n, num_reqs=n, num_reqs_after_padding=n)
            batch.is_single_token_decode = True
            main.block_table = main.block_table.roll(1, 0)
            comp.block_table = comp.block_table.roll(-1, 0)
            for i, p in enumerate(raw.logical_positions):
                main.slot_mapping[i] = main.block_table[i, p // 4] * 4 + p % 4
            state.prepare_attn(batch, CUDAGraphMode.FULL, (), None, [], None)
            inputs = main.qsa_310_decode_inputs
            assert state._native_decode_cache is None
            assert state._visible_kv is None
            assert inputs.use_native == native and not inputs.schedules
            assert len(inputs.rows) == n
            for i, row in enumerate(inputs.rows):
                pos, page, slot = row.positions, row.raw_pages, row.main_slots
                kv, groups = row.kv_rows, row.group_rows
                p = int(raw.logical_positions[i])
                assert (pos.item(), page.item(), slot.item()) == (p, i, int(main.slot_mapping[i]))
                col = torch.arange(13).clamp_max(p)
                assert torch.equal(kv, main.block_table[i, col // 4] * 4 + col % 4)
                col = torch.arange(3).clamp_max(max(0, (p + 1) // 4 - 1))
                if native:
                    from vllm_ascend._310p.models.qwen4_exp.qsa_native import expand_group_pages

                    assert row.group_page_size == 2
                    groups = expand_group_pages(groups[None], pos, 13, 2)[0]
                assert torch.equal(groups, comp.block_table[i, col // 2] * 2 + col % 2)
        batch.is_single_token_decode = False
        state.prepare_attn(batch, CUDAGraphMode.FULL, (), None, [], None)

        from vllm.v1.attention.backends.short_conv_attn import PleShortConvAttentionMetadata

        ple = Mock(spec=PleShortConvAttentionMetadata)
        ple.spec_state_indices_tensor = None
        ple.state_indices_tensor = torch.tensor([4, 7, -1, -1])
        ple.has_initial_states_d = torch.ones(4, dtype=torch.bool)
        metadata["ple"] = ple
        state._graph_ple = (
            torch.zeros(4, dtype=torch.long),
            torch.zeros(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.long),
        )
        state.configure_graph_padding([1, 4], 30)
        batch.num_reqs = batch.num_tokens = 2
        state.prepare_attn(batch, CUDAGraphMode.FULL, (), None, [], None)
        slots, initial, _ = ple.ple_310_graph_inputs
        assert slots.tolist() == [4, 7, 30, 31]
        assert initial.tolist() == [True, True, False, False]
        for page, row in enumerate(main.qsa_310_decode_inputs.rows[2:], start=30):
            assert row.raw_pages.item() == page and row.main_slots.item() == page * 4
            assert row.kv_rows.eq(page * 4).all() and row.group_rows.eq(page if native else page * 2).all()


def test_ple_commits_pending_ids_before_history_read():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.ngram_context_len = 2
    state.ngram_eos_token_id = 99
    state.ngram_context = torch.zeros((1, 2), dtype=torch.int32)
    states = SimpleNamespace(
        all_token_ids=SimpleNamespace(cpu=torch.tensor([[1, 0, 0]], dtype=torch.int32)),
        last_sampled_tokens_cpu=torch.zeros((1, 1), dtype=torch.int64),
    )
    batch = SimpleNamespace(pcp=None, num_reqs=1, idx_mapping_np=np.array([0]), num_computed_tokens_np=np.array([2]))
    event = Mock()
    host = torch.zeros((1, 1), dtype=torch.int32)
    event.synchronize.side_effect = lambda: host.fill_(42)
    state._pending_host_sample = (event, host, np.array([0]), np.array([0]), np.array([1]), np.array([1]))
    assert state._prepare_ngram_context(batch, states).tolist() == [[1, 42]]
    assert states.last_sampled_tokens_cpu.tolist() == [[42]]
    state.flush_sampled_history(states)
    event.synchronize.assert_called_once()


def test_decode_ple_stages_reordered_and_padded_rows():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.ngram_context_len = 2
    state.ngram_eos_token_id = 99
    states = SimpleNamespace(
        all_token_ids=SimpleNamespace(cpu=torch.arange(20).reshape(4, 5)),
        last_sampled_tokens_cpu=torch.arange(10, 14).view(4, 1),
    )
    batch = SimpleNamespace(
        idx_mapping_np=np.array([3, 0, 2]),
        num_computed_tokens_np=np.array([1, 3, 4]),
        num_reqs=3,
        num_reqs_after_padding=4,
        num_tokens_after_padding=4,
        is_single_token_decode=True,
    )
    assert state._can_stage_decode_ple(batch)
    tokens, history = state._decode_ple_inputs(batch, states, state._snapshot_history(batch, states))
    assert tokens.tolist() == [13, 10, 12, 0]
    assert history.tolist() == [[99, 15], [1, 2], [12, 13], [99, 99]]
    batch.num_tokens_after_padding = 8
    assert not state._can_stage_decode_ple(batch)


def test_long_qsa_refreshes_only_current_capture_size():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state._capture_seq_lens_by_ptr = {}
    state._uses_sparse_qsa_graph = True
    shared = torch.full((33,), -1, dtype=torch.int32)
    other = torch.full((8,), -1, dtype=torch.int32)
    for view in (shared[:4], shared, other):
        state._record_capture_seq_lens(view)
    state._refresh_capture_seq_lens(torch.arange(4, dtype=torch.int32))
    assert shared.tolist() == list(range(4)) + [-1] * 29
    assert other.tolist() == [-1] * 8
    state._refresh_capture_seq_lens(torch.arange(8, dtype=torch.int32))
    assert other.tolist() == list(range(8))
    assert shared.tolist() == list(range(4)) + [-1] * 29


@pytest.mark.parametrize("n", [1, 32, 33, 64])
def test_deferred_ple_without_qsa_cache(n):
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.uses_ngram_embedding = True
    state.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=64))
    slots = np.arange(n)[::-1].copy()
    batch = SimpleNamespace(num_reqs=n, idx_mapping_np=slots.copy(), req_ids=list(map(str, slots)))
    lengths = np.arange(n) % 4
    ends = lengths.copy()
    states = SimpleNamespace(
        total_len=SimpleNamespace(np=lengths, stage_write_elem=lengths.__setitem__),
        all_token_ids=SimpleNamespace(cpu=torch.full((n, 5), -1, dtype=torch.int32)),
        last_sampled_tokens_cpu=torch.zeros(n, 1, dtype=torch.int64),
    )
    ids = torch.arange(101, 101 + n, dtype=torch.int32).view(n, 1)
    valid = np.ones(n, dtype=bool)
    assert not state.defer_sampled_history(batch, ids, ~valid, states)
    if n > 1:
        valid[1] = False
    assert not state.defer_sampled_history(batch, ids, np.full(n, 2), states)
    staging = torch.empty((64, 1), dtype=ids.dtype)
    with patch.object(torch, "empty", return_value=staging) as alloc, patch.object(torch.npu, "Event") as event:
        assert state.defer_sampled_history(batch, ids, valid, states)
        alloc.assert_called_once_with((64, 1), dtype=ids.dtype, device="cpu", pin_memory=True)
    event.return_value.record.assert_called_once()
    assert np.array_equal(lengths[slots], ends[slots] + valid)
    assert (states.all_token_ids.cpu == -1).all()
    batch.idx_mapping_np.fill(0)
    scheduler = SimpleNamespace(
        num_scheduled_tokens={"other": 8},
        finished_req_ids=set(),
        scheduled_new_reqs=[],
        preempted_req_ids=set(),
    )
    state.finish_sampled_history(scheduler, states)
    event.return_value.synchronize.assert_not_called()
    scheduler.finished_req_ids.add(batch.req_ids[0])
    state.finish_sampled_history(scheduler, states)
    event.return_value.synchronize.assert_called_once()
    assert torch.equal(states.all_token_ids.cpu[slots[valid], ends[slots[valid]]], ids[valid, 0])
    assert torch.equal(states.last_sampled_tokens_cpu[slots[valid]], ids[valid])
    assert (states.all_token_ids.cpu[slots[~valid]] == -1).all()
    assert state._pending_host_sample is None


def test_deferred_ple_commits_only_valid_token_prefixes():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.uses_ngram_embedding = True
    state.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=3))
    lengths = np.array([1, 2, 3])
    batch = SimpleNamespace(num_reqs=3, idx_mapping_np=np.array([2, 0, 1]))
    states = SimpleNamespace(
        total_len=SimpleNamespace(np=lengths, stage_write_elem=lengths.__setitem__),
        all_token_ids=SimpleNamespace(cpu=torch.full((3, 6), -1, dtype=torch.int32)),
        last_sampled_tokens_cpu=torch.zeros(3, 1, dtype=torch.int64),
    )
    ids = torch.tensor([[101, 102], [999, 999], [201, 999]], dtype=torch.int32)
    staging = torch.empty_like(ids)
    counts = np.array([2, 0, 1])
    with patch.object(torch, "empty", return_value=staging), patch.object(torch.npu, "Event") as event:
        assert state.defer_sampled_history(batch, ids, counts, states)
        assert lengths.tolist() == [1, 3, 5]
        assert (states.all_token_ids.cpu == -1).all()
        counts.fill(0)
        state.flush_sampled_history(states)
    event.return_value.synchronize.assert_called_once()
    assert states.all_token_ids.cpu.tolist() == [
        [-1, -1, -1, -1, -1, -1],
        [-1, -1, 201, -1, -1, -1],
        [-1, -1, -1, 101, 102, -1],
    ]
    assert states.last_sampled_tokens_cpu[:, 0].tolist() == [0, 201, 102]


def test_deferred_ple_waits_before_publishing_reordered_history():
    state = object.__new__(AscendQwen4Exp310ModelState)
    states = SimpleNamespace(
        all_token_ids=SimpleNamespace(cpu=torch.full((4, 8), -1, dtype=torch.int32)),
        last_sampled_tokens_cpu=torch.zeros(4, 1, dtype=torch.int64),
    )
    host = torch.zeros((2, 1), dtype=torch.int32)
    event = Mock()
    event.synchronize.side_effect = lambda: host.copy_(torch.tensor([[101], [202]]))
    state._pending_host_sample = (
        event,
        host,
        np.arange(2),
        np.array([3, 1]),
        np.array([4, 6]),
        np.ones(2, dtype=np.int64),
    )
    event.synchronize.assert_not_called()
    state._flush_host_sample(states)
    event.synchronize.assert_called_once()
    assert state._pending_host_sample is None
    assert states.last_sampled_tokens_cpu[:, 0].tolist() == [0, 202, 0, 101]
    assert states.all_token_ids.cpu[3, 4] == 101
    assert states.all_token_ids.cpu[1, 6] == 202
    assert (states.all_token_ids.cpu != -1).sum() == 2


def test_decode_ple_hash_batch_matches_reference():
    from vllm_ascend._310p.models.qwen4_exp.ple import ple_ngram_ids

    state = object.__new__(AscendQwen4Exp310ModelState)
    state.ngram_context = torch.empty(1)
    layer = Mock(eos_token_id=9, heads_per_ngram=2)
    state._graph_ple_layers = [layer]
    constants = (torch.tensor([2**61 + 1, 17, 13]), torch.tensor([7, 11, 17, 23]), torch.tensor([0, 7, 18, 35]))
    layer.hash_constants_cpu = constants
    for n in (1, 2, 4, 5, 6, 8, 16, 32, 33, 64, 128):
        tokens = torch.arange(42, 42 + n)
        history = torch.arange(2 * n).reshape(n, 2) % 10
        expected = ple_ngram_ids(tokens, torch.arange(n + 1), history, *constants, 9, 2, return_cpu=True)
        batch = SimpleNamespace(
            num_reqs=n,
            num_reqs_after_padding=n,
            num_tokens_after_padding=n,
            idx_mapping_np=np.arange(n),
            is_single_token_decode=True,
        )
        state._stage_ple_rows(batch, SimpleNamespace(last_sampled_tokens_cpu=tokens[:, None]), history)
        assert torch.equal(layer.ngram_embedding.stage_310p_graph_rows.call_args.args[0], expected)


@pytest.mark.parametrize("width", [96, 128, 160])
def test_compact_group_tables_match_expanded_slots_with_remaps(width):
    from vllm_ascend._310p.models.qwen4_exp.native_qsa_prepare import native_slots
    from vllm_ascend._310p.models.qwen4_exp.qsa_inputs import QSADecodeBatch, QSADecodeRow

    state = object.__new__(AscendQwen4Exp310ModelState)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4097))
    state._graph_arange = torch.arange(2048)
    state._graph_qsa_capacity = 2
    state._qsa_compress_ratio = 4
    state._use_native_qsa_decode = True
    kv = torch.empty(8, 4 * width, 1, 8)
    layer = SimpleNamespace(
        kv_cache=(kv, kv),
        indexer=SimpleNamespace(compressed_key_cache=SimpleNamespace(kv_cache=torch.empty(8, 1, width, 8))),
    )
    state._graph_qsa_layers = (layer,)
    state._init_qsa_graph_inputs()
    assert state._group_page_size == width
    assert state._graph_group_columns.numel() == (1024 + width - 1) // width
    for n in (1, 4, 4 * width, 4 * width + 1, 4 * width + 3, 4 * width + 4):
        for next_page in (2, 5):
            table = np.array([[3, next_page], [4, 6]])
            batch = SimpleNamespace(
                num_reqs=2, seq_lens_np=np.array([n, n]), block_tables_np=(table, np.array([[0], [1]]), table)
            )
            state._stage_native_rows(batch, (0, 1, 2), layer)
            rows = tuple(QSADecodeRow(*row, main_page_table=True, group_page_size=width) for row in state._qsa_rows)
            inputs, schedule = QSADecodeBatch(rows, True).native_inputs(0, 2)
            last = max(0, n // 4 - 1)
            expected = table[:, last // width] * width + last % width
            assert native_slots(inputs, 4, 96, schedule)[3].tolist() == expected.tolist()
            assert rows[0].group_rows.tolist() == [3] + [next_page if last >= width else 3] * (
                state._graph_group_columns.numel() - 1
            )
    assert state._host_columns.size == 0


def test_enforced_eager_preserves_prefill_flags():
    from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState

    config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True), num_speculative_tokens=0)

    def init(state, *args):
        state.rope_state = SimpleNamespace()
        state.qsa_prepared_input_adapter = SimpleNamespace(
            _layers=(
                SimpleNamespace(
                    rotary_emb=SimpleNamespace(cos_sin_cache=torch.empty(32, 1)),
                    indexer=SimpleNamespace(rotary_emb=SimpleNamespace(cos_sin_cache=torch.empty(24, 1))),
                ),
            )
        )

    with patch.object(AscendQwen4ExpModelState, "__init__", init):
        state = AscendQwen4Exp310ModelState(config, None, None, torch.device("cpu"))
    state.vllm_config = config
    indexer = SimpleNamespace(raw_key_cache=SimpleNamespace(prefix="raw"))
    layer = SimpleNamespace(layer_name="main", indexer=indexer, is_mtp_qsa=False)
    state.qsa_prepared_input_adapter = SimpleNamespace(_layers=(layer,))
    assert state.rope_state.position_limit == 24
    assert not state.uses_sparse_qsa_graph
    batch = SimpleNamespace(is_prefilling_np=np.array([False, True]))
    raw = SimpleNamespace(qsa_310_host_layout="stale")
    with patch.object(AscendQwen4ExpModelState, "prepare_attn", return_value={"main": SimpleNamespace(), "raw": raw}):
        metadata = state.prepare_attn(batch, CUDAGraphMode.NONE, (), None, [], None)
    assert raw.qsa_310_host_layout is None
    assert metadata["main"].qsa_310_is_prefilling.tolist() == [False, True]


def test_ple_verify_uses_query_boundaries_and_real_tokens():
    from vllm_ascend._310p.models.qwen4_exp.ple import ple_ngram_ids

    state = object.__new__(AscendQwen4Exp310ModelState)
    layer = Mock(eos_token_id=99, heads_per_ngram=1)
    state._graph_ple_layers = [layer]
    constants = (torch.tensor([1, 2]), torch.tensor([17]), torch.tensor([0]))
    layer.hash_constants_cpu = constants
    batch = SimpleNamespace(
        input_ids=torch.tensor([1, 2, 3, 4]), query_start_loc=torch.tensor([0, 2, 4]), num_tokens_after_padding=4
    )
    history = torch.tensor([[5], [6]])
    state._stage_ple_rows(batch, None, history)
    expected = ple_ngram_ids(batch.input_ids, batch.query_start_loc, history, *constants, 99, 1)
    assert torch.equal(layer.ngram_embedding.stage_310p_graph_rows.call_args.args[0], expected)


@pytest.mark.parametrize("batch", [1, 4, 33])
@pytest.mark.parametrize("dilation", [1, 2])
def test_ple_four_taps_match_strided_decode(batch, dilation):
    from vllm_ascend._310p.models.qwen4_exp.ple import ple_graph_decode

    gen = torch.Generator().manual_seed(123)

    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float16)

    slots = torch.arange(batch).flip(0)
    initialized = slots % 3 != 0
    offsets = slots % 2
    state = rand(batch + 1, 3 * dilation + 1, 8)
    inputs, weights, residual, outer = rand(batch, 8), rand(8, 4), rand(batch, 8), rand(batch, 8)
    expected = state.clone()
    history = torch.stack([state[s, o : o + 3 * dilation] for s, o in zip(slots, offsets, strict=True)])
    history[~initialized] = 0
    seq = torch.cat((history, inputs[:, None]), dim=1)
    expected[slots, : 3 * dilation] = seq[:, 1:]
    conv = (seq[:, ::dilation].transpose(1, 2).float() * weights.float()).sum(-1).half()
    # The upstream kernel rounds the first addition before adding the outer residual in FP32.
    rounded = (residual + torch.nn.functional.silu(conv.float()).half()).half()
    result = (rounded.float() + outer.float()).half()
    ple_graph_decode(inputs, residual, outer, state, weights, dilation, (slots, initialized, offsets))
    torch.testing.assert_close(residual, result, rtol=0, atol=0)
    torch.testing.assert_close(state, expected, rtol=0, atol=0)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 33, 128])
def test_decode_hash_partial_heads_and_strided_history(n):
    from vllm_ascend._310p.models.qwen4_exp.ple import ple_decode_ngram_ids, ple_ngram_ids

    tokens = torch.arange(n, dtype=torch.int32) + 101
    history = torch.arange(n * 6, dtype=torch.int32).view(n, 6)[:, ::2]
    history[::2, 1] = 99
    constants = (torch.tensor([2**62 + 3, 7, 2**61 + 13, 19]), torch.arange(5) + 17, torch.arange(5) * 29)
    actual = ple_decode_ngram_ids(tokens, history, *constants, 99, 2)
    expected = ple_ngram_ids(tokens, torch.arange(n + 1), history, *constants, 99, 2, return_cpu=True)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("n", [32, 33, 64])
def test_decode_context_skip_requires_staged_local_rows(n):
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.ngram_context = torch.full((n, 2), -1, dtype=torch.int32)
    state.ngram_context_len = 2
    state.ngram_eos_token_id = 99
    state._native_decode_cache = None
    layer = Mock()
    layer.ngram_embedding.use_310p_graph_rows = True
    state._graph_ple_layers = [layer]
    batch = SimpleNamespace(pcp=None, num_reqs=n, idx_mapping_np=np.arange(n), num_computed_tokens_np=np.full(n, 2))
    states = SimpleNamespace(all_token_ids=SimpleNamespace(cpu=torch.arange(2 * n).view(n, 2)))
    state._stage_ple_rows = Mock()
    assert (state._prepare_ngram_context(batch, states) == -1).all()
    state._stage_ple_rows.assert_called_once()
    state._remote_ple_layers = [Mock()]
    assert torch.equal(state._prepare_ngram_context(batch, states), states.all_token_ids.cpu)


@pytest.mark.parametrize(("reduce_results", "sequence_parallel"), [(True, False), (True, True), (False, True)])
def test_310p_ple_graph_skips_host_hash_and_preserves_reduction(reduce_results, sequence_parallel):
    from vllm_ascend._310p.models.qwen4_exp.ple import Ascend310PNGramEmbedding, Qwen4ExpNGramEmbedding

    layer = Ascend310PNGramEmbedding.__new__(Ascend310PNGramEmbedding)
    torch.nn.Module.__init__(layer)
    rows = torch.arange(24).reshape(4, 2, 3)
    layer.ngram_embedding = SimpleNamespace(
        use_310p_graph_rows=True,
        graph_rows_310p=rows,
        etp_data_parallel_size=1,
        reduce_results=reduce_results,
        _reduce_etp_embeddings=Mock(side_effect=lambda x: x + 1),
    )
    layer.use_sequence_parallel = sequence_parallel
    layer._sp_shard_embeddings = Mock(side_effect=lambda x: x[::2])
    args = (torch.tensor([[7, 8]]), torch.tensor([0, 2]), torch.tensor([[5, 6]]))
    with patch.object(Qwen4ExpNGramEmbedding, "forward") as eager:
        for _ in range(2):
            expected = rows[:2].flatten(-2) + int(reduce_results)
            torch.testing.assert_close(layer(*args), expected[::2] if sequence_parallel else expected)
            rows.add_(100)
        eager.assert_not_called()
        assert layer.ngram_embedding._reduce_etp_embeddings.call_count == 2 * reduce_results
        assert layer._sp_shard_embeddings.call_count == 2 * sequence_parallel
        layer.ngram_embedding.use_310p_graph_rows = False
        assert layer(*args) is eager.return_value
        eager.assert_called_once_with(*args)


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("live,bucket", [(1, 8), (2, 4), (3, 4), (5, 8), (31, 40), (32, 40), (33, 40)])
def test_qsa_padding_is_private_and_replaces_stale_rows(compact, live, bucket):
    state = object.__new__(AscendQwen4Exp310ModelState)
    state._graph_qsa_capacity = bucket
    state.configure_graph_padding([bucket], 50)
    state._graph_arange = torch.arange(4)
    state._qsa_compress_ratio = 4
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=512))
    kv = torch.empty(50 + bucket, 128, 1, 8)
    layer = SimpleNamespace(
        kv_cache=(kv, kv.clone()),
        indexer=SimpleNamespace(compressed_key_cache=SimpleNamespace(kv_cache=torch.empty(50 + bucket, 1, 128, 8))),
    )
    state._graph_qsa_layers = (layer,)
    state._use_native_qsa_decode = compact
    state._init_qsa_graph_inputs()
    assert state._compact_main_pages == compact
    assert (state._group_page_size is not None) == compact
    pointer = state._graph_qsa_storage.data_ptr()
    table = np.arange(1, bucket + 1)[:, None]
    for n in (bucket, live, bucket):
        batch = SimpleNamespace(
            num_reqs=n, num_tokens_after_padding=bucket, seq_lens_np=np.full(n, 8), block_tables_np=(table[:n],) * 3
        )
        state._stage_native_rows(batch, (0, 1, 2), layer)
        assert state._graph_qsa_storage.data_ptr() == pointer
        for i, (pos, raw, slot, main, groups) in enumerate(state._qsa_rows):
            if i < n:
                assert (pos.item(), raw.item(), slot.item()) == (7, i + 1, (i + 1) * 128 + 7)
            else:
                page = 50 + i - n
                assert (pos.item(), raw.item(), slot.item()) == (0, page, page * 128)
                assert main.eq(page if compact else page * 128).all()
                assert groups.eq(page if compact else page * 128).all()


def test_qsa_padding_reservation_uses_largest_reachable_gap():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state._graph_qsa_capacity = 10
    state.configure_graph_padding([16, 1, 2, 4, 4, 8], 100)
    assert state.graph_padding_capacity == 3
    with pytest.raises(ValueError, match="reserved cache pages"):
        state._fill_padding_rows(np.empty((4, 5)), 128, 128)
    state.configure_graph_padding([1, 2, 3, 4], 100)
    assert state.graph_padding_capacity == 0


def test_ple_graph_transfer_uses_host_lookup_and_preserves_unused_rows():
    from unittest.mock import Mock

    from vllm_ascend._310p.models.qwen4_exp.ple_embedding import Ascend310PPLEHostEmbedding

    layer = Ascend310PPLEHostEmbedding.__new__(Ascend310PPLEHostEmbedding)
    torch.nn.Module.__init__(layer)
    layer.graph_rows_310p = torch.full((3, 2, 4), -1.0)
    rows = torch.ones(2, 2, 4)
    layer.lookup_host_rows = Mock(return_value=rows)
    ids = torch.arange(4).view(2, 2)
    layer.stage_310p_graph_rows(ids, non_blocking=True)
    layer.lookup_host_rows.assert_called_once_with(ids)
    torch.testing.assert_close(layer.graph_rows_310p[:2], rows)
    assert (layer.graph_rows_310p[2] == -1).all()


@pytest.mark.parametrize("width", [384, 640])
def test_manager_pages_exclude_padding_and_recheck_remaps(width):
    state = object.__new__(AscendQwen4Exp310ModelState)
    indexer = SimpleNamespace(
        compress_ratio=4,
        raw_key_cache=SimpleNamespace(prefix="raw", key_cache=torch.empty(7, 1, 4, 2)),
        compressed_key_cache=SimpleNamespace(prefix="groups", kv_cache=torch.empty(7, 1, width // 4, 2)),
    )
    layer = SimpleNamespace(
        layer_name="main", indexer=indexer, kv_cache=(torch.empty(7, width, 1, 2),), _needs_indexer_cache=True
    )
    state.qsa_prepared_input_adapter = SimpleNamespace(_layers=(layer,))
    config = SimpleNamespace(
        num_blocks=7, kv_cache_groups=[SimpleNamespace(layer_names=[x]) for x in ("main", "raw", "groups")]
    )
    tables = [np.array([[1, 2, -1], [0, 0, 0], [0, 0, 0]]) for _ in range(3)]
    batch = SimpleNamespace(block_tables_np=tables, num_reqs=2, num_scheduled_tokens=[1, 0], seq_lens_np=[width + 4, 0])
    state._validate_qsa_pages(batch, config)
    for i, col in enumerate([1, 0, 1]):
        for bad in (0, -1, 7):
            tables[i][0, col] = bad
            with pytest.raises(ValueError, match="manager page"):
                state._validate_qsa_pages(batch, config)
        tables[i][0, col] = 3
    state._validate_qsa_pages(batch, config)

    # A valid manager ID may still exceed the actual bound tensor.
    config.num_blocks = 9
    tables[2][0, 1] = 7
    with pytest.raises(ValueError, match="manager page"):
        state._validate_qsa_pages(batch, config)
    batch.block_tables_np[2] = tables[2][:, :1]
    with pytest.raises(ValueError, match="manager page"):
        state._validate_qsa_pages(batch, config)


def test_ple_rejects_mixed_verify_before_buffer_mutation():
    from vllm_ascend._310p.models.qwen4_exp.ple import commit_decode_history, prepare_ple_graph_inputs

    batch = SimpleNamespace(
        num_tokens_after_padding=3, num_reqs_after_padding=3, num_reqs=3, num_scheduled_tokens=np.array([2, 1, 0])
    )
    buffers = tuple(torch.full((3,), 77) for _ in range(3))
    with pytest.raises(ValueError, match="uniform"):
        prepare_ple_graph_inputs({}, batch, buffers, 2, False, None)
    assert all((buf == 77).all() for buf in buffers)
    state = torch.arange(12).reshape(3, 4, 1)
    commit_decode_history(state, torch.tensor([2, 1, 0]), [1, 0, 1], 3)
    assert state.flatten().tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 11]


def test_short_qsa_padding_uses_private_pages():
    state = object.__new__(AscendQwen4Exp310ModelState)
    state.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4))
    state._graph_arange = torch.arange(4)
    state._graph_qsa_capacity = 4
    state._graph_query_len = 1
    state._graph_qsa_layers = [
        SimpleNamespace(
            layer_name="main",
            kv_cache=(torch.zeros(6, 4, 1, 1),),
            indexer=SimpleNamespace(raw_key_cache=SimpleNamespace(prefix="raw")),
        )
    ]
    state.configure_graph_padding([1, 4], 4)
    state._init_qsa_graph_inputs()
    batch = SimpleNamespace(num_reqs=2, seq_lens_np=np.array([2, 1]))
    metadata = dict(
        main=SimpleNamespace(slot_mapping=torch.tensor([5, 8]), block_table=torch.tensor([[1], [2]])),
        raw=SimpleNamespace(logical_positions=torch.tensor([1, 0]), token_to_req=torch.tensor([0, 1])),
    )
    selection = state._stage_visible_kv(batch, metadata, 4, 2)
    assert selection.slots.tolist() == [5, 8, 16, 20]
    assert selection.indices[2:].tolist() == [[16] * 4, [20] * 4]
    assert selection.visible[2:].sum().item() == 2


@pytest.mark.parametrize("accepted", [1, 2])
def test_ple_mixed_eager_verify_preserves_empty_row(accepted):
    from vllm_ascend._310p.models.qwen4_exp.ple import ple_conv

    state = torch.arange(16, dtype=torch.float32).reshape(4, 4, 1)
    original = state.clone()
    inputs = torch.tensor([[50.0], [51.0], [52.0]])
    residual = torch.zeros_like(inputs)
    ple_conv(
        inputs=inputs,
        residual=residual,
        conv_state=state,
        conv_weights=torch.ones(1, 4),
        state_indices=torch.tensor([2, 1, -1]),
        outer_residual=None,
        mode="spec",
        dilation=1,
        query_start_loc=torch.tensor([0, 2, 3, 3]),
        num_accepted_tokens=torch.tensor([accepted, 1, 0]),
        spec_query_len=2,
    )
    assert state[2, :, 0].tolist() == [8 + accepted, 9 + accepted, 50, 51]
    assert state[1, :, 0].tolist() == [5, 6, 52, 7]
    torch.testing.assert_close(state[[0, 3]], original[[0, 3]])
