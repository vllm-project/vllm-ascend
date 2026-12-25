# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from unittest import mock

import torch

from vllm_ascend.ops import direct_meta_aiv as mod


def test_env_flag_default_off(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_DIRECT_META_AIV", raising=False)
    assert mod.is_direct_meta_aiv_enabled() is False
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    assert mod.is_direct_meta_aiv_enabled() is True
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "invalid")
    try:
        mod.is_direct_meta_aiv_enabled()
        raise AssertionError("Expected ValueError for invalid binary env value")
    except ValueError:
        pass


def test_is_direct_prepare_inputs_fused_available_rejects_non_npu():
    assert mod.is_direct_prepare_inputs_fused_available(torch.device("cpu")) is False
    assert mod.is_direct_prepare_inputs_fused_available(None) is False


def test_is_capturing_honors_inplace_npu_monkeypatch_when_ready(monkeypatch):
    # Preserve the imported torch.npu module object identity when present and patch methods in-place.
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None:
        npu_mod = SimpleNamespace(
            is_initialized=lambda: True,
            current_device=lambda: 0,
            is_current_stream_capturing=lambda: False,
        )
        monkeypatch.setattr(torch, "npu", npu_mod, raising=False)
    cur_dev_calls: list[int] = []
    cap_state = [False]

    def _cur_dev() -> int:
        cur_dev_calls.append(1)
        return 0

    monkeypatch.setattr(npu_mod, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(npu_mod, "current_device", _cur_dev, raising=False)
    monkeypatch.setattr(npu_mod, "is_current_stream_capturing", lambda: cap_state[0], raising=False)
    with (
        mock.patch.object(mod, "_READY_DEVICES", {0}),
        mock.patch.object(mod, "is_forward_context_available", return_value=False),
    ):
        assert mod._is_capturing(torch.device("npu:0")) is False
        cap_state[0] = True
        assert mod._is_capturing(torch.device("npu:0")) is True
        monkeypatch.setattr(npu_mod, "is_current_stream_capturing", lambda: False, raising=False)
        assert mod._is_capturing(torch.device("npu:0")) is False
    assert len(cur_dev_calls) == 3


def test_is_capturing_fail_closed():
    fake_npu = SimpleNamespace(
        is_initialized=lambda: True,
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with mock.patch.object(torch, "npu", fake_npu, create=True):
        assert mod._is_capturing(torch.device("npu:0")) is True


def test_slot_mapping_delegates_validation_to_native_op(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    t = torch.zeros(4, dtype=torch.int32)
    t64 = torch.zeros(4, dtype=torch.int64)
    ovf = torch.zeros(16, dtype=torch.float32)
    dispatched = []

    def _fake_native_op(*args):
        dispatched.append(args)
        # Native C++ binding owns scalar bounds (e.g. max_num_tokens <= _MAX_FUSED_SLOT_MAPPING_TOKENS).
        return args[9] <= mod._MAX_FUSED_SLOT_MAPPING_TOKENS

    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
        mock.patch.object(mod, "_get_native_op", return_value=_fake_native_op),
    ):
        assert (
            mod.try_direct_slot_mapping_groups(
                1,
                2,
                mod._MAX_FUSED_SLOT_MAPPING_TOKENS,
                t,
                t64,
                (t.reshape(1, -1),),
                (t,),
                (16,),
                (0,),
                pad_id=-1,
            )
            is True
        )
        assert len(dispatched) == 1
        assert dispatched[0][2][0].shape == (1, 4)
        assert dispatched[0][3][0] is t
        assert dispatched[0][4:6] == ((16,), (0,))
        assert (
            mod.try_direct_slot_mapping_groups(
                1,
                2,
                mod._MAX_FUSED_SLOT_MAPPING_TOKENS + 1,
                t,
                t64,
                (t.reshape(1, -1),),
                (t,),
                (16,),
                (0,),
                pad_id=-1,
            )
            is False
        )
        assert len(dispatched) == 2


def test_is_a3_device_uses_community_hardware_mapping():
    fake_a2 = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 220))
    fake_a3 = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 250))
    fake_unknown = SimpleNamespace(npu=SimpleNamespace(get_soc_version=lambda: 999))
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.object(mod, "get_ascend_device_type", return_value=mod.AscendDeviceType.A3),
        mock.patch.object(mod, "torch_npu", fake_a2),
    ):
        assert mod._is_a3_device(0, capturing=False) is False
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.object(mod, "get_ascend_device_type", return_value=mod.AscendDeviceType.A3),
        mock.patch.object(mod, "torch_npu", fake_a3),
    ):
        assert mod._is_a3_device(0, capturing=False) is True
    with (
        mock.patch.dict(mod._IS_A3_CACHE, {}, clear=True),
        mock.patch.object(mod, "get_ascend_device_type", return_value=mod.AscendDeviceType.A3),
        mock.patch.object(mod, "torch_npu", fake_unknown),
    ):
        assert mod._is_a3_device(0, capturing=False) is False


def test_cold_capture_never_calls_enable_custom_op(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    t = torch.zeros(4, dtype=torch.int32)
    t64 = torch.zeros(4, dtype=torch.int64)
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=True),
        mock.patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
        mock.patch.object(mod, "enable_custom_op", side_effect=AssertionError("enable_custom_op in capture")),
    ):
        assert (
            mod.try_direct_slot_mapping_groups(
                1,
                2,
                4,
                t,
                t64,
                (t.reshape(1, -1),),
                (t,),
                (16,),
                (0,),
                pad_id=-1,
            )
            is False
        )


def test_refresh_direct_meta_aiv_state_respects_disable_padded_drafter_batch():
    from vllm_ascend.attention.sfa_v1 import AscendSFABackend
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    class _DummyRunner:
        use_compress = False
        dcp_size = 1
        sparse_kv_offload_enabled = False
        vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
        model_config = SimpleNamespace()
        attn_groups = [[SimpleNamespace(backend=AscendSFABackend, get_metadata_builder=lambda _: None)]]
        drafter = SimpleNamespace(draft_attn_groups=(), draft_window_size=None, sliding_window=None)
        speculative_config = SimpleNamespace(disable_padded_drafter_batch=True)
        device = torch.device("cpu")

    runner = _DummyRunner()
    # When disabled, _refresh_direct_meta_aiv_state returns early without walking attention groups.
    with (
        mock.patch(
            "vllm_ascend.worker.model_runner_v1.model_uses_kpool_indexer",
            side_effect=AssertionError("should not inspect model when disabled"),
        ),
        mock.patch("vllm_ascend.worker.model_runner_v1.is_direct_meta_aiv_enabled", return_value=False),
    ):
        NPUModelRunner._refresh_direct_meta_aiv_state(runner)
        assert runner._all_attn_groups_no_seq_lens_cpu_sync is False
        assert runner._gdn_fused_spec_groups is None

    with (
        mock.patch("vllm_ascend.worker.model_runner_v1.model_uses_kpool_indexer", return_value=True),
        mock.patch("vllm_ascend.worker.model_runner_v1.is_direct_meta_aiv_enabled", return_value=True),
        mock.patch("vllm_ascend.worker.model_runner_v1.prepare_direct_meta_aiv_ready"),
    ):
        NPUModelRunner._refresh_direct_meta_aiv_state(runner)
        assert runner._all_attn_groups_no_seq_lens_cpu_sync is False

        runner.speculative_config.disable_padded_drafter_batch = False
        runner.drafter.draft_window_size = 8
        NPUModelRunner._refresh_direct_meta_aiv_state(runner)
        assert runner._all_attn_groups_no_seq_lens_cpu_sync is True

        runner.drafter.sliding_window = object()
        NPUModelRunner._refresh_direct_meta_aiv_state(runner)
        assert runner._all_attn_groups_no_seq_lens_cpu_sync is False


def test_is_capturing_skips_forward_context_exception_when_unavailable():
    fake_npu = SimpleNamespace(
        is_initialized=lambda: True,
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: False,
    )
    called = []

    def _forbidden_getter():
        called.append(True)
        raise AssertionError("get_forward_context should not be called when unavailable")

    with (
        mock.patch.object(torch, "npu", fake_npu, create=True),
        mock.patch.object(mod, "get_forward_context", _forbidden_getter),
        mock.patch.object(mod, "_DEFAULT_GET_FORWARD_CONTEXT", _forbidden_getter),
        mock.patch.object(mod, "is_forward_context_available", return_value=False),
    ):
        assert mod._is_capturing(torch.device("npu:0")) is False
    assert called == []


def test_keypool_meta_dispatches_without_python_format_query(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    rq = torch.tensor([0, 4], dtype=torch.int32)
    rl = torch.tensor([16], dtype=torch.int32)
    rp = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    rs = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    pos_out = torch.empty((4,), dtype=torch.int64)
    slot_out = torch.empty((4,), dtype=torch.int64)
    seq_out = torch.empty((1,), dtype=torch.int64)
    raw_out = torch.empty((1,), dtype=torch.int32)
    query_out = torch.empty((2,), dtype=torch.int32)
    ends_out = torch.empty((1,), dtype=torch.int64)
    starts_out = torch.empty((1,), dtype=torch.int32)
    tails_out = torch.empty((1,), dtype=torch.int64)
    offsets_out = torch.empty((1,), dtype=torch.int32)
    compact_out = torch.empty((3,), dtype=torch.int64)
    ovf = torch.zeros(16, dtype=torch.float32)

    dispatched = []
    fake_torch_npu = SimpleNamespace(
        get_npu_format=mock.MagicMock(side_effect=AssertionError("format query should not run in Python bridge"))
    )

    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: dispatched.append(args) or True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
        mock.patch.object(mod, "torch_npu", fake_torch_npu),
    ):
        assert (
            mod.try_direct_keypool_meta(
                rq,
                rl,
                rp,
                rs,
                pos_out,
                slot_out,
                seq_out,
                raw_out,
                query_out,
                ends_out,
                starts_out,
                tails_out,
                offsets_out,
                compact_out,
                n=1,
                tokens=4,
                source=4,
                actual=4,
                pooled_rows=2,
                logical=128,
                ratio=4,
            )
            is True
        )
        assert len(dispatched) == 1
        assert fake_torch_npu.get_npu_format.call_count == 0


def test_gdn_spec_meta_rejects_narrow_block_table(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    seq = torch.tensor([16], dtype=torch.int32)
    nat = torch.tensor([1], dtype=torch.int32)
    out_qsl = torch.empty((2,), dtype=torch.int32)
    out_asl = torch.empty((2,), dtype=torch.int32)
    out_nat = torch.empty((1,), dtype=torch.int32)
    out_mask = torch.empty((1,), dtype=torch.bool)
    out_tok = torch.empty((4,), dtype=torch.int32)
    out_state = [torch.empty((1, 4), dtype=torch.int32)]
    ovf = torch.zeros(16, dtype=torch.float32)

    dispatched = []
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: dispatched.append(args) or True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
    ):
        # max_seq_len=16, block_size=16 -> start_col=0, state_width=4 -> needs 4 cols when not broadcast.
        bt_ok = torch.zeros((1, 4), dtype=torch.int32)
        assert (
            mod.try_direct_gdn_spec_meta(
                qsl,
                seq,
                nat,
                [bt_ok],
                out_qsl,
                out_asl,
                out_nat,
                out_mask,
                out_tok,
                out_state,
                actual_reqs=1,
                graph_reqs=1,
                spec_token_size=4,
                state_width=4,
                block_size=16,
                broadcast_single_col=False,
                pad_slot_id=-1,
                dummy_accepted=1,
                max_seq_len=16,
            )
            is True
        )
        assert len(dispatched) == 1

        bt_narrow = torch.zeros((1, 3), dtype=torch.int32)
        assert (
            mod.try_direct_gdn_spec_meta(
                qsl,
                seq,
                nat,
                [bt_narrow],
                out_qsl,
                out_asl,
                out_nat,
                out_mask,
                out_tok,
                out_state,
                actual_reqs=1,
                graph_reqs=1,
                spec_token_size=4,
                state_width=4,
                block_size=16,
                broadcast_single_col=False,
                pad_slot_id=-1,
                dummy_accepted=1,
                max_seq_len=16,
            )
            is False
        )
        assert len(dispatched) == 1


def test_tail_and_prepare_substitute_scratch_and_accept_int64_indices(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")
    fake_dev = torch.device("npu:0")
    ovf = torch.zeros(16, dtype=torch.float32)
    unused_buf = torch.ones(8, dtype=torch.int64)

    # 1) try_direct_keypool_tail: inactive state_out (speculative=True) and retained_out (speculative=False)
    rq = torch.tensor([0, 4], dtype=torch.int32)
    rl = torch.tensor([16], dtype=torch.int32)
    rp = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    rs = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    pages = torch.tensor([0], dtype=torch.int32)
    hist_out = torch.empty((1, 4), dtype=torch.int64)
    wr_out = torch.empty((1, 4), dtype=torch.int64)
    st_out = torch.empty((1, 4), dtype=torch.int64)
    ret_out = torch.empty((1, 4), dtype=torch.int64)

    tail_calls = []
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: tail_calls.append(args) or True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
    ):
        assert (
            mod.try_direct_keypool_tail(
                rq,
                rl,
                rp,
                rs,
                pages,
                hist_out,
                wr_out,
                unused_buf,
                ret_out,
                n=1,
                actual=4,
                pool=4,
                capacity=64,
                page_rows=8,
                width=4,
                speculative=True,
            )
            is True
        )
        assert tail_calls[-1][7] is ovf and tail_calls[-1][8] is ret_out

        assert (
            mod.try_direct_keypool_tail(
                rq,
                rl,
                rp,
                rs,
                pages,
                hist_out,
                wr_out,
                st_out,
                unused_buf,
                n=1,
                actual=4,
                pool=4,
                capacity=64,
                page_rows=8,
                width=4,
                speculative=False,
            )
            is True
        )
        assert tail_calls[-1][7] is st_out and tail_calls[-1][8] is ovf

    # 2) try_direct_prepare_inputs_fused: inactive slot-mapping tensors when group_count=0
    #    AND direct int64 prev_positions / req_indices support (no host i32 staging).
    nct = torch.zeros(4, dtype=torch.int32)
    nat = torch.zeros(4, dtype=torch.int32)
    ppos = torch.zeros(4, dtype=torch.int64)
    vstc = torch.zeros(4, dtype=torch.int64)
    pndt = torch.zeros(4, dtype=torch.int32)
    cnct = torch.zeros(4, dtype=torch.int32)
    ridx = torch.zeros(4, dtype=torch.int64)
    qpos = torch.zeros(4, dtype=torch.int32)
    nst = torch.ones(4, dtype=torch.int32)
    pos_out = torch.zeros(4, dtype=torch.int64)
    seq_out = torch.zeros(4, dtype=torch.int32)

    prep_calls = []
    with (
        mock.patch.object(torch.Tensor, "device", new_callable=lambda: property(lambda self: fake_dev)),
        mock.patch.object(mod, "_is_capturing", return_value=False),
        mock.patch.object(mod, "_get_native_op", return_value=lambda *args: prep_calls.append(args) or True),
        mock.patch.object(mod, "_ensure_ready", return_value=ovf),
    ):
        assert (
            mod.try_direct_prepare_inputs_fused(
                nct,
                nat,
                ppos,
                vstc,
                pndt,
                cnct,
                ridx,
                qpos,
                nst,
                pos_out,
                seq_out,
                num_reqs=1,
                num_tokens=4,
                max_num_tokens=4,
                pad_id=-1,
                query_start_loc=unused_buf,
            )
            is True
        )
        assert prep_calls[-1][2] is ppos and prep_calls[-1][7] is ridx
        assert prep_calls[-1][12] is ovf
        assert prep_calls[-1][13:17] == ((), (), (), ())
        assert prep_calls[-1][17] is ovf
        assert prep_calls[-1][-1] is False


def test_fused_gdn_spec_decode_preserves_per_group_state_indices(monkeypatch):
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

    from vllm_ascend.ops import gdn_attn_builder as gdn_mod

    monkeypatch.setenv("VLLM_ASCEND_DIRECT_META_AIV", "1")

    def _make_builder(state_rows: list[list[int]]):
        builder = object.__new__(gdn_mod.AscendGDNAttentionMetadataBuilder)
        builder.use_full_cuda_graph = True
        builder.use_spec_decode = True
        builder._USE_COMMON_KERNEL_METADATA = True
        builder._SPEC_GRAPH_PAD_SLOT_ID = NULL_BLOCK_ID
        builder.num_spec = 3
        builder.decode_cudagraph_max_bs = 16
        builder.vllm_config = SimpleNamespace(cache_config=SimpleNamespace(mamba_cache_mode="align"))
        builder.kv_cache_spec = SimpleNamespace(block_size=16, num_speculative_blocks=0)
        builder.spec_sequence_masks = torch.zeros(16, dtype=torch.bool)
        builder.spec_token_indx = torch.zeros(32, dtype=torch.int32)
        builder.non_spec_token_indx = torch.zeros(32, dtype=torch.int32)
        builder.spec_query_start_loc = torch.zeros(17, dtype=torch.int32)
        builder.num_accepted_tokens = torch.zeros(16, dtype=torch.int32)
        builder.spec_actual_seq_lengths = torch.zeros(17, dtype=torch.int32)
        builder.spec_state_indices_tensor = torch.zeros((16, 4), dtype=torch.int32)
        builder.spec_state_indices_tensor[: len(state_rows)] = torch.tensor(state_rows, dtype=torch.int32)
        return builder

    b0 = _make_builder(
        state_rows=[[5, 5, 5, 5], [9, 9, 9, 9], [PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID, PAD_SLOT_ID]],
    )
    b1 = _make_builder(
        state_rows=[[7, 7, 7, 7], [11, 11, 11, 11], [NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID, NULL_BLOCK_ID]],
    )
    assert gdn_mod.share_gdn_spec_graph_buffers([b0, b1]) is True

    common = SimpleNamespace(
        num_reqs=3,
        num_actual_tokens=6,
        max_seq_len=32,
        query_start_loc=torch.tensor([0, 2, 6, 6], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 6, 6], dtype=torch.int32),
        seq_lens=torch.tensor([16, 32, 0], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([16, 32, 0], dtype=torch.int32),
    )
    bts = [torch.zeros((3, 4), dtype=torch.int32), torch.zeros((3, 4), dtype=torch.int32)]
    nat = torch.tensor([1, 2, 1], dtype=torch.int32)
    drafts_cpu = torch.tensor([1, 3, -1], dtype=torch.int32)

    with mock.patch.object(gdn_mod, "try_direct_gdn_spec_meta", return_value=True):
        metas = gdn_mod.try_build_fused_gdn_spec_decode_metadata(
            builders=[b0, b1],
            block_tables=bts,
            common_attn_metadata=common,
            num_accepted_tokens=nat,
            num_decode_draft_tokens_cpu=drafts_cpu,
            num_actual_reqs=2,
        )

    assert metas is not None and len(metas) == 2
    for meta, builder in zip(metas, (b0, b1)):
        conv_indices = meta.spec_decode_metadata.spec_causal_conv1d.cache_indices
        assert conv_indices.shape == (3, 4)
        assert conv_indices.data_ptr() == builder.spec_state_indices_tensor.data_ptr()
