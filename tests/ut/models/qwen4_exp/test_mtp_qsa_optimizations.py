# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for Qwen4Exp MTP QSA fusion, async metadata overlap, Step 0 early slice, and entry fusion."""

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import lightning_indexer, mtp, qsa
from vllm_ascend.models.qwen4_exp.c8_formats import QSAIndexerFormat, QSAKVCacheFormat
from vllm_ascend.ops.triton.qwen4_exp import hc
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class _KernelRecorder:
    def __init__(self) -> None:
        self.launches: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []
        self._grid: tuple[int, ...] = ()

    def __getitem__(self, grid: tuple[int, ...]) -> "_KernelRecorder":
        self._grid = grid
        return self

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.launches.append((self._grid, args, kwargs))


def test_mtp_process_weights_prematerializes_rotary_caches(monkeypatch) -> None:
    model = mtp.AscendQwen4ExpMTP.__new__(mtp.AscendQwen4ExpMTP)
    torch.nn.Module.__init__(model)
    attn_rotary = SimpleNamespace(cos_sin_cache=torch.randn(16, 64, dtype=torch.float32))
    idx_rotary = SimpleNamespace(cos_sin_cache=torch.randn(16, 64, dtype=torch.float32))
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            q_norm=SimpleNamespace(weight=torch.ones(256, dtype=torch.bfloat16)),
            rotary_emb=attn_rotary,
            indexer=SimpleNamespace(rotary_emb=idx_rotary),
        )
    )
    model.model = SimpleNamespace(layers=[layer])
    monkeypatch.setattr("vllm_ascend.models.qwen4_exp.hc_fused.prepare_model_textgr_weights", lambda _: None)
    monkeypatch.setattr(mtp, "prepare_qwen4_exp_lm_head_nz", lambda _: None)

    model.process_weights_after_loading()

    assert attn_rotary.cos_sin_cache.dtype == torch.bfloat16
    assert attn_rotary.cos_sin_cache.is_contiguous()
    assert idx_rotary.cos_sin_cache.dtype == torch.bfloat16
    assert idx_rotary.cos_sin_cache.is_contiguous()

    # Re-running is a no-op that preserves the persistent tensor address.
    attn_ptr = attn_rotary.cos_sin_cache.data_ptr()
    idx_ptr = idx_rotary.cos_sin_cache.data_ptr()
    model.process_weights_after_loading()
    assert attn_rotary.cos_sin_cache.data_ptr() == attn_ptr
    assert idx_rotary.cos_sin_cache.data_ptr() == idx_ptr


@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16])
def test_mtp_fused_qkv_indexer_requires_matching_rotary_cache(monkeypatch, cache_dtype) -> None:
    hidden = torch.zeros(2, 8, dtype=torch.bfloat16)
    positions = torch.arange(2)
    output, gate = torch.zeros(2, 2, 4, dtype=torch.bfloat16), torch.ones(2, 2, 4, dtype=torch.bfloat16)
    projection = torch.zeros(2, 24, dtype=torch.bfloat16)
    layer = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(layer)
    layer.is_mtp_qsa = True
    layer.fuse_indexer_projection = True
    layer.layer_name = "mtp.layers.48.self_attn"
    layer.main_qkv_size = 16
    layer.index_qk_size = 8
    layer.rotary_emb = SimpleNamespace(cos_sin_cache=torch.zeros(8, 64, dtype=cache_dtype))
    layer.qkv_proj = Mock(return_value=(projection, None))
    layer.indexer = SimpleNamespace(
        prepare_projected_qk=Mock(return_value=(torch.zeros(2, 4, 128), torch.zeros(2, 1, 128)))
    )
    layer._run_qsa = Mock()
    layer._fused_prepare_rope_eligible = Mock(return_value=True)

    monkeypatch.setattr(
        qsa,
        "get_forward_context",
        lambda: SimpleNamespace(no_compile_layers={layer.layer_name: layer}),
    )
    monkeypatch.setattr(qsa, "_resolve_layer_name", lambda name: name)
    monkeypatch.setattr(qsa, "can_share_qsa_quant_input", lambda *_: True)

    qsa._qsa_shared_dynamic_quant_with_output(hidden, positions, output, gate, layer.layer_name)

    layer._run_qsa.assert_called_once()
    kwargs = layer._run_qsa.call_args.kwargs
    if cache_dtype == torch.bfloat16:
        assert kwargs["fused_projection"] is projection
        layer.indexer.prepare_projected_qk.assert_not_called()
    else:
        assert "fused_projection" not in kwargs
        assert kwargs["qkv"].shape == (2, 16)
        layer.indexer.prepare_projected_qk.assert_called_once()


def test_async_qsa_metadata_consumed_by_lightning_indexer_and_gbsa(monkeypatch) -> None:
    waited_events: list[object] = []

    class _FakeStream:
        def wait_event(self, evt: object) -> None:
            waited_events.append(evt)

    monkeypatch.setattr(torch.npu, "current_stream", lambda: _FakeStream(), raising=False)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", ModuleType("cann_ops_transformer"))

    # 1) Lightning indexer consumes _async_li_meta and skips metadata_op.
    li_meta_obj = torch.empty(64, dtype=torch.int32)
    li_evt = object()
    meta_op = Mock(side_effect=AssertionError("should reuse async LI metadata"))
    idx_op = Mock(return_value=(torch.zeros(2, 1, 512, dtype=torch.int32), torch.empty(0)))
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "lightning_indexer_metadata", meta_op, raising=False)
    monkeypatch.setattr(torch.ops.cann_ops_transformer, "lightning_indexer", idx_op, raising=False)
    monkeypatch.setattr(lightning_indexer, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(lightning_indexer, "pack_qsa_group_indices_npu", Mock())
    monkeypatch.setattr(lightning_indexer, "canonicalize_singleton_dim_strides", lambda t: t)

    comp_meta = SimpleNamespace(
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        logical_positions=torch.tensor([5, 7], dtype=torch.int32),
        seq_lens=torch.tensor([6, 8], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_actual_tokens=2,
        qsa_num_live_tokens=2,
        qsa_compressed_lengths=torch.tensor([1, 2], dtype=torch.int32),
        qsa_residual_lengths=torch.tensor([2, 0], dtype=torch.int32),
        qsa_cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32),
        qsa_score_weights=torch.ones((2, 4), dtype=torch.float32),
        _async_li_meta=(li_meta_obj, li_evt),
    )
    out = torch.empty((2, 515), dtype=torch.int32)
    lightning_indexer.qsa_select_paged_tokens_lightning_v2(
        torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        torch.zeros((4, 16, 1, 128), dtype=torch.bfloat16),
        comp_meta,
        2048,
        4,
        out,
    )
    assert comp_meta._async_li_meta is None
    assert waited_events == [li_evt]
    assert idx_op.call_args.kwargs["metadata"] is li_meta_obj

    # 2) AscendQSAImpl._dispatch_qsa consumes _async_gbsa_meta and passes prepared_metadata.
    gbsa_meta_obj = torch.empty(64, dtype=torch.int32)
    gbsa_evt = object()
    gbsa_call = Mock(side_effect=lambda *args, **kwargs: args[8])
    monkeypatch.setattr(qsa, "qsa_gbsa_attention", gbsa_call)
    layer = SimpleNamespace(
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4, skip_topk=False),
        topk_indices_buffer=torch.zeros((2, 515), dtype=torch.int32),
        qsa_kv_format=QSAKVCacheFormat.BF16,
    )
    main_meta = SimpleNamespace(
        num_actual_tokens=2,
        block_table=torch.zeros((2, 4), dtype=torch.int32),
        max_query_len=1,
        _async_gbsa_meta=(gbsa_meta_obj, gbsa_evt),
    )
    kv = (torch.zeros((2, 128, 1, 128), dtype=torch.bfloat16), torch.zeros((2, 128, 1, 128), dtype=torch.bfloat16))
    impl = qsa.AscendQSAImpl(2, 128, 128**-0.5, 1, "auto")
    impl._dispatch_qsa(
        layer,
        torch.zeros((2, 2, 128), dtype=torch.bfloat16),
        kv,
        main_meta,
        torch.zeros((2, 2, 128), dtype=torch.bfloat16),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([5, 7], dtype=torch.int32),
        torch.tensor([6, 8], dtype=torch.int32),
    )
    assert main_meta._async_gbsa_meta is None
    assert waited_events == [li_evt, gbsa_evt]
    assert gbsa_call.call_args.kwargs["prepared_metadata"] is gbsa_meta_obj


def test_launch_async_qsa_metadata_guards_non_bf16_and_skip_topk() -> None:
    model = mtp.AscendQwen4ExpMTP.__new__(mtp.AscendQwen4ExpMTP)
    torch.nn.Module.__init__(model)
    attn = SimpleNamespace(
        layer_name="mtp.layers.48.self_attn",
        qsa_kv_format=QSAKVCacheFormat.BF16,
        kv_cache=(torch.ones(1, 128, 1, 128), torch.ones(1, 128, 1, 128)),
        indexer=SimpleNamespace(
            skip_topk=True,
            qsa_indexer_format=QSAIndexerFormat.BF16,
            raw_key_cache=SimpleNamespace(prefix="raw"),
            compressed_key_cache=SimpleNamespace(prefix="comp"),
        ),
    )
    model.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)], num_mtp_layers=1)
    assert model.launch_async_qsa_metadata(None) is None
    assert model.launch_async_qsa_metadata({}) is None
    assert model.launch_async_qsa_metadata({"mtp.layers.48.self_attn": SimpleNamespace()}) is None
    attn.indexer.skip_topk = False
    attn.qsa_kv_format = QSAKVCacheFormat.INT8_C8
    assert model.launch_async_qsa_metadata({"mtp.layers.48.self_attn": SimpleNamespace()}) is None


def test_speculator_decode_unwraps_model_and_drains_unconsumed_async_events(monkeypatch) -> None:
    waited: list[object] = []

    class _FakeStream:
        def wait_event(self, evt: object) -> None:
            waited.append(evt)

    monkeypatch.setattr(torch.npu, "current_stream", lambda: _FakeStream(), raising=False)
    comp_meta = SimpleNamespace(_async_li_meta=("li", "li_evt"))
    main_meta = SimpleNamespace(_async_gbsa_meta=("gbsa", "gbsa_evt"))
    raw_model = SimpleNamespace(
        launch_async_qsa_metadata=Mock(return_value=(comp_meta, main_meta, "li_evt", "gbsa_evt"))
    )
    wrapped_model = SimpleNamespace(get_original_model=lambda: raw_model)

    spec = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    spec.model = wrapped_model
    spec.current_draft_step = 2

    @contextmanager
    def _noop_ctx(**_kwargs):
        yield

    spec._lmhead_pad_size_context = _noop_ctx
    spec._update_decode_attn_metadata = Mock()
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator.TargetDependentARSpeculator._decode",
        Mock(side_effect=RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        spec._decode(4, 4, {"k": main_meta}, None, None)

    raw_model.launch_async_qsa_metadata.assert_called_once_with({"k": main_meta}, spec_step_idx=2)
    assert comp_meta._async_li_meta is None
    assert main_meta._async_gbsa_meta is None
    assert waited == ["li_evt", "gbsa_evt"]


@pytest.mark.parametrize(
    ("override", "expected_enabled"),
    [
        ({}, True),
        ({"skip_sample": True}, False),
        ({"num_tokens": 4}, False),
        ({"pcp_manager": object()}, False),
        ({"use_dcp": True}, False),
        ({"dp_size": 2}, False),
        ({"enable_eplb": True}, False),
        ({"num_mtp_layers": 2}, False),
        ({"use_hc_sequence_parallel": True}, False),
        ({"tp_size": 4, "num_reqs": 6}, False),
        ({"is_last_rank": False}, False),
    ],
)
def test_speculator_early_slice_guards_and_model_unwrap(monkeypatch, override, expected_enabled) -> None:
    raw_model = SimpleNamespace(
        supports_step0_early_slice=True,
        model=SimpleNamespace(
            num_mtp_layers=override.get("num_mtp_layers", 1),
            use_hc_sequence_parallel=override.get("use_hc_sequence_parallel", False),
        ),
    )
    spec = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    spec.pcp_manager = override.get("pcp_manager", None)
    spec.use_dcp = override.get("use_dcp", False)
    spec.dp_size = override.get("dp_size", 1)
    spec._eplb_dummy_run = False
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=override.get("enable_eplb", False)))
    spec.model = SimpleNamespace(get_original_model=lambda: raw_model)

    monkeypatch.setattr(
        "vllm.distributed.get_tp_group",
        lambda: SimpleNamespace(world_size=override.get("tp_size", 2)),
    )
    monkeypatch.setattr(
        "vllm.distributed.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=override.get("is_last_rank", True)),
    )

    result = spec._get_early_slice_qwen4_mtp_model(
        num_reqs=override.get("num_reqs", 4),
        num_tokens=override.get("num_tokens", 16),
        skip_sample=override.get("skip_sample", False),
    )
    assert (result is raw_model) is expected_enabled


def test_speculator_prefill_early_slice_restores_compile_flags_and_skips_tail_index(monkeypatch) -> None:
    raw_model = SimpleNamespace(
        supports_step0_early_slice=True,
        do_not_compile=False,
        model=SimpleNamespace(num_mtp_layers=1, use_hc_sequence_parallel=False, do_not_compile=False),
    )
    spec = AscendTargetDependentARSpeculator.__new__(AscendTargetDependentARSpeculator)
    spec.draft_attn_layer_names = None
    spec._eplb_dummy_run = False
    spec.pcp_manager = None
    spec.use_dcp = False
    spec.dp_size = 1
    spec.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=False))
    spec.model = SimpleNamespace(get_original_model=lambda: raw_model)
    spec.last_token_indices = torch.tensor([3, 7, 11, 15], dtype=torch.int64)
    spec.input_buffers = SimpleNamespace(positions=torch.arange(16, dtype=torch.int32))
    spec.idx_mapping = torch.arange(4, dtype=torch.int32)
    spec.draft_tokens = torch.zeros((4, 3), dtype=torch.int32)
    spec.hidden_states = torch.zeros((4, 8), dtype=torch.bfloat16)
    spec.sample_src_positions = torch.zeros(4, dtype=torch.int32)
    spec.temperature = None
    spec.seeds = None
    spec.current_draft_step = 0
    spec.draft_logits = None

    @contextmanager
    def _noop_ctx(**_kwargs):
        yield

    spec._lmhead_pad_size_context = _noop_ctx
    observed_during_run: dict[str, object] = {}
    sliced_last = torch.randn((4, 8), dtype=torch.bfloat16)
    sliced_multi = torch.randn((4, 8), dtype=torch.bfloat16)

    def _fake_run_model(*args, **kwargs):
        observed_during_run["outer"] = raw_model.do_not_compile
        observed_during_run["inner"] = raw_model.model.do_not_compile
        observed_during_run["indices"] = raw_model.model._step0_early_slice_indices
        return sliced_last, sliced_multi

    spec._run_model = _fake_run_model
    sampled = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
    spec.sample_draft = Mock(return_value=sampled)
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr("vllm.distributed.get_pp_group", lambda: SimpleNamespace(is_last_rank=True))

    spec._prefill(num_reqs=4, num_tokens=16, attn_metadata=None, slot_mappings=None, num_tokens_across_dp=None)

    assert observed_during_run["outer"] is True
    assert observed_during_run["inner"] is True
    torch.testing.assert_close(observed_during_run["indices"], spec.last_token_indices)
    assert raw_model.do_not_compile is False
    assert raw_model.model.do_not_compile is False
    assert raw_model.model._step0_early_slice_indices is None
    assert spec.sample_draft.call_args.args[0] is sliced_last
    torch.testing.assert_close(spec.hidden_states, sliced_multi)
    torch.testing.assert_close(spec.draft_tokens[:, 0], sampled)
    torch.testing.assert_close(spec.input_buffers.positions[:4], torch.tensor([3, 7, 11, 15], dtype=torch.int32))
    torch.testing.assert_close(spec.sample_src_positions, torch.tensor([4, 8, 12, 16], dtype=torch.int32))


@pytest.mark.parametrize("weight_shared", [True, False])
def test_tp_gather_transpose_grouped_gemma_rmsnorm_cpu_and_dispatch(monkeypatch, weight_shared) -> None:
    torch.manual_seed(42)
    tp_size, rows, hc_count, local_dim = 2, 5, 4, 16
    group_dim = local_dim * tp_size
    hidden_dim = hc_count * group_dim
    gathered_tp = torch.randn((tp_size * rows, hc_count, local_dim), dtype=torch.bfloat16)
    weight = torch.randn(group_dim if weight_shared else hidden_dim, dtype=torch.float32)

    got_hidden, got_norm = hc.tp_gather_transpose_grouped_gemma_rmsnorm(gathered_tp, weight, 1e-6, hc_count, tp_size)
    ref_hidden = gathered_tp.view(tp_size, rows, hc_count, local_dim).permute(1, 2, 0, 3).reshape(rows, hidden_dim)
    ref_norm = hc._fallback_grouped_gemma_rmsnorm(ref_hidden, weight, 1e-6, hc_count)
    torch.testing.assert_close(got_hidden, ref_hidden, rtol=0, atol=0)
    torch.testing.assert_close(got_norm, ref_norm, rtol=0, atol=0)

    fake_hidden, fake_norm = hc._tp_gather_transpose_grouped_gemma_rmsnorm_fake(
        gathered_tp, weight, 1e-6, hc_count, tp_size
    )
    assert fake_hidden.shape == (rows, hidden_dim)
    assert fake_norm.shape == (rows, hidden_dim)
    assert fake_hidden.dtype == gathered_tp.dtype

    kernel = _KernelRecorder()
    monkeypatch.setattr(hc, "_tp_gather_transpose_grouped_gemma_rmsnorm_kernel", kernel)
    hc._tp_gather_transpose_grouped_gemma_rmsnorm(gathered_tp, weight, 1e-6, hc_count, tp_size)
    assert len(kernel.launches) == 1
    grid, _, kwargs = kernel.launches[0]
    assert grid == (rows * hc_count,)
    assert kwargs["LOCAL_DIM"] == local_dim
    assert kwargs["GROUP_DIM"] == group_dim
    assert kwargs["TP_SIZE"] == tp_size
    assert kwargs["NUM_GROUPS"] == hc_count
    assert kwargs["WEIGHT_SHARED"] is weight_shared


@pytest.mark.parametrize("with_injection", [True, False])
def test_gather_mtp_step0_rows_cpu_fallback(with_injection) -> None:
    hidden = torch.arange(80, dtype=torch.bfloat16).reshape(10, 8)
    attn_out = torch.arange(40, dtype=torch.bfloat16).reshape(10, 4)
    injection = torch.arange(40, dtype=torch.bfloat16).reshape(10, 4) if with_injection else None
    indices = torch.tensor([1, 4, 9], dtype=torch.int64)

    got_h, got_a, got_i = hc.gather_mtp_step0_rows(hidden, attn_out, injection, indices)
    torch.testing.assert_close(got_h, hidden[indices], rtol=0, atol=0)
    torch.testing.assert_close(got_a, attn_out[indices], rtol=0, atol=0)
    if with_injection:
        assert got_i is not None
        torch.testing.assert_close(got_i, injection[indices], rtol=0, atol=0)
    else:
        assert got_i is None


def test_mtp_entry_transpose_norm_eligibility() -> None:
    predictor = mtp.AscendQwen4ExpMultiTokenPredictor.__new__(mtp.AscendQwen4ExpMultiTokenPredictor)
    torch.nn.Module.__init__(predictor)
    predictor._fuse_mtp_entry = True
    predictor.hc_count = 4
    predictor.hidden_size = 2048
    predictor.use_hc_sequence_parallel = False
    predictor.fc_embedding = SimpleNamespace(
        tp_size=2, gather_output=True, bias=None, custom_op=None, quant_method=object()
    )
    predictor.fc_hidden = SimpleNamespace(
        tp_size=2, gather_output=True, bias=None, custom_op=None, quant_method=object()
    )
    assert predictor._can_fuse_entry_all_gather() is True

    attn_hc_basic = SimpleNamespace(_textgr_enabled=True, _textgr_gamma=torch.ones(2048))
    hidden = torch.empty((4, 8192), dtype=torch.bfloat16)
    assert predictor._can_fuse_entry_transpose_norm(attn_hc_basic, hidden) is False

    attn_hc_decomposed = SimpleNamespace(
        mix_textgr_decomposed=lambda *a, **kw: None,
        _textgr_enabled=True,
        _textgr_nz_down=object(),
        _textgr_nz_up=object(),
        _textgr_gamma=torch.ones(2048),
    )
    assert predictor._can_fuse_entry_transpose_norm(attn_hc_decomposed, hidden) is True
    assert predictor._can_fuse_entry_transpose_norm(attn_hc_decomposed, hidden.float()) is False
    predictor.use_hc_sequence_parallel = True
    assert predictor._can_fuse_entry_transpose_norm(attn_hc_decomposed, hidden) is False


def test_launch_async_qsa_metadata_avoids_tensor_step_index_sync() -> None:
    class _NoSyncStepTensor:
        def __index__(self) -> int:
            raise AssertionError("spec_step_idx must not be converted to Python int during capture")

        def __mod__(self, _other: int):
            return self

    layer = SimpleNamespace(self_attn=None)
    outer = mtp.AscendQwen4ExpMTP.__new__(mtp.AscendQwen4ExpMTP)
    torch.nn.Module.__init__(outer)
    outer.model = SimpleNamespace(layers=[layer], num_mtp_layers=1)
    # Single MTP layer selects layers[0] without touching spec_step_idx.
    assert outer.launch_async_qsa_metadata({}, spec_step_idx=_NoSyncStepTensor()) is None

    outer.model = SimpleNamespace(layers=[layer, layer], num_mtp_layers=2)
    # Multi-layer MTP skips async launch safely when spec_step_idx is non-int.
    assert outer.launch_async_qsa_metadata({}, spec_step_idx=_NoSyncStepTensor()) is None


@pytest.mark.parametrize("with_gate", [True, False])
def test_shared_expert_gate_add_shard_cpu_parity(with_gate: bool) -> None:
    from vllm_ascend.ops.triton.shared_expert_gate_add import shared_expert_gate_add_shard

    torch.manual_seed(7)
    routed = torch.randn((5, 64), dtype=torch.bfloat16)
    shared = torch.randn((5, 64), dtype=torch.bfloat16)
    gate = torch.randn((5, 1), dtype=torch.bfloat16) if with_gate else None

    got = shared_expert_gate_add_shard(routed, shared, gate)
    if with_gate:
        assert gate is not None
        expected = (routed.float() + torch.sigmoid(gate.float()) * shared.float()).to(torch.bfloat16)
    else:
        expected = routed + shared
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_shared_expert_apply_output_gate_deferred() -> None:
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts

    se = AscendSharedExperts.__new__(AscendSharedExperts)
    gate_val = torch.tensor([[0.5], [-0.5]], dtype=torch.bfloat16)
    se.layer = SimpleNamespace(expert_gate=lambda _x: (gate_val, None))
    x = torch.randn((2, 8), dtype=torch.bfloat16)
    shared = torch.randn((2, 8), dtype=torch.bfloat16)

    se._defer_output_gate = True
    se._deferred_gate_logits = None
    out = se._apply_output_gate(x, shared)
    assert out is shared
    assert se._deferred_gate_logits is gate_val

    se._defer_output_gate = False
    gated = se._apply_output_gate(x, shared)
    torch.testing.assert_close(gated, torch.sigmoid(gate_val) * shared)


def test_target_model_can_fuse_vocab_embedding(monkeypatch) -> None:
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

    from vllm_ascend.models.qwen4_exp import model as qwen4_model
    from vllm_ascend.ops.vocab_parallel_embedding import VocabParallelMode

    monkeypatch.setattr(qwen4_model, "use_fused_mtp_entry", lambda: True)
    m = qwen4_model.AscendQwen4ExpModel.__new__(qwen4_model.AscendQwen4ExpModel)
    torch.nn.Module.__init__(m)
    m.embed_tokens = SimpleNamespace(
        parallel_mode=VocabParallelMode.STANDARD,
        token_exchange_group=None,
        tp_size=4,
        shard_indices=SimpleNamespace(
            org_vocab_start_index=0,
            org_vocab_end_index=62080,
            added_vocab_start_index=62080,
            added_vocab_end_index=62080,
        ),
        quant_method=UnquantizedEmbeddingMethod(),
        output_reduce_group=SimpleNamespace(world_size=4, unique_name="tp:0"),
        weight=torch.empty((62080, 16), dtype=torch.bfloat16),
    )
    assert m._can_fuse_vocab_embedding() is True
    m.embed_tokens.tp_size = 1
    assert m._can_fuse_vocab_embedding() is False
