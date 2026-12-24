# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.attention import dsa_v41, dsa_v41_flashmla
from vllm_ascend.attention.context_parallel import dsa_v41_cp
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import (
    A5_EAGER_MULTISTREAM_OVERLAP_MAX_DISABLED_TOKENS,
    get_hardware_profile,
)
from vllm_ascend.ops.fused_moe import fused_moe, moe_mlp, shared_experts
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.worker.v2 import aclgraph_utils


class _DummyModel(nn.Module):
    def __init__(self, states: list[bool]):
        super().__init__()
        self.states = states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.states.append(afc._IN_ACLGRAPH_CAPTURE.get())
        return x


def test_hardware_profile_eager_multistream_threshold():
    assert A5_EAGER_MULTISTREAM_OVERLAP_MAX_DISABLED_TOKENS == 512
    assert get_hardware_profile(AscendDeviceType.A5).eager_multistream_overlap_max_disabled_tokens == 512
    for device_type in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType._310P):
        assert get_hardware_profile(device_type).eager_multistream_overlap_max_disabled_tokens == 0


@pytest.mark.parametrize(
    ("device_type", "in_capture", "has_ctx", "cg_mode", "extra", "gpu_capturing", "expected"),
    [
        (AscendDeviceType.A2, False, True, CUDAGraphMode.NONE, {"num_tokens": 16}, False, True),
        (AscendDeviceType.A3, False, True, CUDAGraphMode.NONE, {"num_tokens": 16}, False, True),
        (AscendDeviceType._310P, False, True, CUDAGraphMode.NONE, {"num_tokens": 16}, False, True),
        (AscendDeviceType.A5, True, True, CUDAGraphMode.NONE, {"num_tokens": 16}, False, True),
        (AscendDeviceType.A5, False, False, CUDAGraphMode.NONE, {"num_tokens": 16}, False, True),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.PIECEWISE, {"num_tokens": 16}, False, True),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.FULL, {"num_tokens": 16}, False, True),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.NONE, None, False, True),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.NONE, {"in_profile_run": True, "num_tokens": 16}, False, True),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.NONE, {"capturing": True, "num_tokens": 16}, False, True),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.NONE, {"num_tokens": 16}, True, False),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.NONE, {}, False, True),
        (
            AscendDeviceType.A5,
            False,
            True,
            CUDAGraphMode.NONE,
            {"max_tokens_across_dp": 512, "num_tokens": 512},
            False,
            False,
        ),
        (
            AscendDeviceType.A5,
            False,
            True,
            CUDAGraphMode.NONE,
            {"max_tokens_across_dp": 513, "num_tokens": 513},
            False,
            True,
        ),
        (
            AscendDeviceType.A5,
            False,
            True,
            CUDAGraphMode.NONE,
            {"max_tokens_across_dp": 513, "num_tokens": 16},
            False,
            True,
        ),
        (
            AscendDeviceType.A5,
            False,
            True,
            CUDAGraphMode.NONE,
            {"max_tokens_across_dp": 512, "num_tokens": 1024},
            False,
            False,
        ),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.NONE, {"num_tokens": 512}, False, False),
        (AscendDeviceType.A5, False, True, CUDAGraphMode.NONE, {"num_tokens": 513}, False, True),
    ],
)
def test_should_use_multistream_overlap_matrix(
    monkeypatch, device_type, in_capture, has_ctx, cg_mode, extra, gpu_capturing, expected
):
    profile = get_hardware_profile(device_type)
    ctx = SimpleNamespace(cudagraph_runtime_mode=cg_mode, additional_kwargs=extra, capturing=gpu_capturing)
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(afc, "is_forward_context_available", lambda: has_ctx)
    monkeypatch.setattr(afc, "get_forward_context", lambda: ctx)

    cm = afc.aclgraph_capture_scope() if in_capture else nullcontext()
    with cm:
        assert afc.should_use_multistream_overlap() is expected
    assert afc._IN_ACLGRAPH_CAPTURE.get() is False


def test_aclgraph_capture_scope_nesting_and_exception_recovery():
    assert afc._IN_ACLGRAPH_CAPTURE.get() is False
    with afc.aclgraph_capture_scope():
        assert afc._IN_ACLGRAPH_CAPTURE.get() is True
        with pytest.raises(RuntimeError, match="boom"), afc.aclgraph_capture_scope():
            assert afc._IN_ACLGRAPH_CAPTURE.get() is True
            raise RuntimeError("boom")
        assert afc._IN_ACLGRAPH_CAPTURE.get() is True
    assert afc._IN_ACLGRAPH_CAPTURE.get() is False


def test_aclgraph_utils_capture_paths_enable_capture_scope(monkeypatch):
    forward_states: list[bool] = []
    meta_states: list[bool] = []
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, additional_kwargs={})
    metadata = SimpleNamespace(
        begin_forward=lambda: meta_states.append(afc._IN_ACLGRAPH_CAPTURE.get()),
        finish=Mock(),
    )
    monkeypatch.setattr(aclgraph_utils, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(afc, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)

    wrapped = aclgraph_utils.ModelWithContext(_DummyModel(forward_states), device_metadata=metadata)
    out = wrapped(torch.zeros(2))
    assert out.shape == (2,)
    assert forward_states == [True]
    assert meta_states == [True]
    metadata.finish.assert_called_once()
    assert afc._IN_ACLGRAPH_CAPTURE.get() is False

    super_states: list[bool] = []

    def fake_super_capture(self, model, *args, **kwargs):
        assert isinstance(model, aclgraph_utils.ModelWithContext)
        super_states.append(afc._IN_ACLGRAPH_CAPTURE.get())

    monkeypatch.setattr(aclgraph_utils, "communicator_switch", nullcontext)
    monkeypatch.setattr(aclgraph_utils.ModelCudaGraphManager, "capture", fake_super_capture)
    manager = aclgraph_utils.ModelAclGraphManager.__new__(aclgraph_utils.ModelAclGraphManager)
    manager.capture(_DummyModel(forward_states), SimpleNamespace(device_metadata=metadata), None, None, None, [], None)
    assert super_states == [True]
    assert metadata.finish.call_count == 2
    assert afc._IN_ACLGRAPH_CAPTURE.get() is False

    base_model = _DummyModel(forward_states)
    speculator = SimpleNamespace(model=base_model)
    with aclgraph_utils.model_capture_wrapper(speculator, is_draft_model_prefill=True):
        assert isinstance(speculator.model, aclgraph_utils.ModelWithContext)
        assert afc._IN_ACLGRAPH_CAPTURE.get() is True
    assert speculator.model is base_model
    assert afc._IN_ACLGRAPH_CAPTURE.get() is False


def test_shared_experts_dynamic_multistream_gating(monkeypatch):
    switches: list[bool] = []
    allow_overlap = False

    @contextmanager
    def record_switch(_stream, enabled: bool = True):
        switches.append(enabled)
        yield

    monkeypatch.setattr(shared_experts, "should_use_multistream_overlap", lambda: allow_overlap)
    monkeypatch.setattr(shared_experts, "npu_stream_switch", record_switch)
    monkeypatch.setattr(shared_experts, "shared_experts_calculation_stream", lambda: "aux_stream")
    monkeypatch.setattr(torch.npu, "current_stream", lambda: Mock())

    shared = shared_experts.AscendSharedExperts.__new__(shared_experts.AscendSharedExperts)
    shared.multistream_overlap = True
    shared.layer = SimpleNamespace(gate_up_proj=SimpleNamespace(), down_proj=SimpleNamespace())
    shared.quant_type = QuantType.NONE
    shared.lora_context = None
    shared.situ_activation = None
    shared.swiglu_limit = 0.0
    shared.parallel_mode = Mock(return_value=shared_experts.SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY)
    shared._prepare_execution_input = Mock(side_effect=lambda inp, _m, _mode: (inp.hidden_states, None))
    shared._prepare_gate_up_input = Mock(side_effect=lambda h: h)
    shared.part1 = Mock(side_effect=lambda h: h)
    shared._finish_shared_mlp = Mock(side_effect=lambda sub, _m: sub.gate_up)
    shared._pad_and_reduce_scatter = Mock(side_effect=lambda out: out)
    shared.wait_for_output = Mock()

    x = torch.zeros(4, 8)
    assert shared.multistream_overlap is True
    assert shared.use_multistream_overlap() is False
    assert shared.prepare_input_async(x) == PreparedSharedExpertInput(hidden_states=x)
    assert shared.prepare_input_before_routed(x) == PreparedSharedExpertInput(hidden_states=x)
    shared._wait_for_milestone(None, "router_output_ready")
    assert shared.prepare_for_router_overlap(PreparedSharedExpertInput(hidden_states=x), None) is None
    assert shared._prepare_linear_input_for_overlap(shared.layer.gate_up_proj, x) is x

    out = shared.forward(PreparedSharedExpertInput(hidden_states=x), RoutedMoEMilestones())
    assert out is x
    assert switches == [False, False, False]
    shared.wait_for_output.assert_not_called()
    shared._pad_and_reduce_scatter.assert_called_once_with(x)

    switches.clear()
    allow_overlap = True
    assert shared.use_multistream_overlap() is True
    milestones = RoutedMoEMilestones(router_output_ready=Mock(), routed_finalize_done=Mock())
    shared.forward(PreparedSharedExpertInput(hidden_states=x), milestones)
    assert switches == [True, True, True]
    shared.wait_for_output.assert_called_once()
    assert shared._pad_and_reduce_scatter.call_count == 2


def test_fused_moe_and_moe_mlp_respect_dynamic_multistream(monkeypatch):
    assert fused_moe._shared_multistream_enabled(None) is False
    assert fused_moe._shared_multistream_enabled(SimpleNamespace(multistream_overlap=True)) is True

    active = False
    shared_stub = SimpleNamespace(
        multistream_overlap=True,
        use_multistream_overlap=lambda: active,
        parallel_mode=lambda: shared_experts.SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY,
        prepare_for_router_overlap=Mock(return_value="prepared"),
    )
    runner = fused_moe.AscendMoERunner.__new__(fused_moe.AscendMoERunner)
    runner.ascend_shared_experts = shared_stub
    assert runner._can_overlap_sp_shared_with(object()) is False
    assert runner._prepare_shared_for_router_overlap(Mock(), Mock()) is None
    shared_stub.prepare_for_router_overlap.assert_not_called()

    active = True
    assert runner._can_overlap_sp_shared_with(object()) is True
    assert runner._prepare_shared_for_router_overlap("inp", "evt") == "prepared"
    shared_stub.prepare_for_router_overlap.assert_called_once_with("inp", "evt")

    stream = Mock()
    stream.record_event.return_value = "evt"
    monkeypatch.setattr(moe_mlp.torch.npu, "current_stream", lambda: stream)

    monkeypatch.setattr(moe_mlp, "get_ascend_config", Mock(side_effect=RuntimeError("uninitialized")))
    assert moe_mlp.maybe_record_event() == "evt"

    monkeypatch.setattr(moe_mlp, "get_ascend_config", lambda: SimpleNamespace(multistream_overlap_shared_expert=True))
    monkeypatch.setattr(moe_mlp, "should_use_multistream_overlap", lambda: False)
    assert moe_mlp.maybe_record_event() is None
    assert stream.record_event.call_count == 1

    monkeypatch.setattr(moe_mlp, "should_use_multistream_overlap", lambda: True)
    assert moe_mlp.maybe_record_event() == "evt"
    assert stream.record_event.call_count == 2

    monkeypatch.setattr(moe_mlp, "get_ascend_config", lambda: SimpleNamespace(multistream_overlap_shared_expert=False))
    assert moe_mlp.maybe_record_event() is None
    assert stream.record_event.call_count == 2


def test_dsa_v41_preprocess_and_indexer_respect_dynamic_overlap(monkeypatch):
    allow_overlap = False
    monkeypatch.setattr(dsa_v41, "should_use_multistream_overlap", lambda: allow_overlap)
    monkeypatch.setattr(dsa_v41, "npu_stream_switch", Mock(side_effect=AssertionError("unexpected stream switch")))

    query = torch.ones(2, 4)
    weights = torch.full((2, 1), 2.0)
    indexer = SimpleNamespace(
        fused_prologue_qw=None,
        project_query=Mock(return_value=query),
        apply_query_rope=Mock(),
        project_weights=Mock(return_value=weights),
        quantize_query=Mock(return_value=(query, weights)),
    )
    attn = SimpleNamespace(
        rotary_emb=SimpleNamespace(layername="rope"),
        head_dim=2,
        wq_a=lambda x: x,
        q_norm=lambda x: x,
        wq_b=lambda _x: torch.ones(2, 4),
        indexer=indexer,
    )
    metadata = SimpleNamespace(
        swa=SimpleNamespace(num_actual_tokens=2),
        rope=lambda _name, _n: (None, None),
        indexer=SimpleNamespace(cache=SimpleNamespace(max_cache_seq_len=8)),
    )

    impl = dsa_v41.AscendDSAV41Impl.__new__(dsa_v41.AscendDSAV41Impl)
    impl.multistream_dsv4_dsa_overlap = True
    impl.role = SimpleNamespace(has_long_context=True, is_index_source=True, is_kv_source=False)
    impl._multistream_qkv = Mock(side_effect=AssertionError("unexpected multistream qkv"))
    impl._project_kv = Mock(return_value=torch.zeros(2, 2))
    impl._write_swa_cache = Mock()
    impl._apply_rotary = Mock()
    impl._prepare_compressed_cache = Mock()

    assert impl._use_multistream_overlap() is False
    out_q, prepared = impl._preprocess(attn, torch.zeros(2, 4), metadata, metadata)
    assert out_q is not None and prepared is not None
    impl._multistream_qkv.assert_not_called()
    impl._project_kv.assert_called_once()
    impl._write_swa_cache.assert_called_once()

    impl._quantize_indexer_query(attn, prepared, metadata)
    assert prepared.quantized_query is query
    assert prepared.quantize_done is None

    allow_overlap = True
    assert impl._use_multistream_overlap() is True


def test_dsa_v41_pcp_and_flashmla_respect_dynamic_overlap(monkeypatch):
    allow_overlap = False
    monkeypatch.setattr(dsa_v41, "should_use_multistream_overlap", lambda: allow_overlap)

    swa_meta = dsa_v41_cp.AscendDSAV41PCPMetadata.__new__(dsa_v41_cp.AscendDSAV41PCPMetadata)
    swa_meta.num_prefills = 1
    metadata = SimpleNamespace(swa=swa_meta)
    o_proj = SimpleNamespace(all_gather_weights=Mock())
    attn_pcp = SimpleNamespace(
        dsa_attn=SimpleNamespace(dsa_attn=SimpleNamespace(impl=SimpleNamespace(_parallel_o_proj=o_proj)))
    )

    pcp_impl = dsa_v41_cp.AscendDSAV41PCPImpl.__new__(dsa_v41_cp.AscendDSAV41PCPImpl)
    pcp_impl.multistream_dsv4_dsa_overlap = True
    pcp_impl._global_layer_metadata = Mock(return_value=metadata)
    pcp_impl._preprocess = Mock(return_value=("q", None))

    pcp_impl._prepare_inputs_and_caches(attn_pcp, torch.zeros(2, 4), metadata, {})
    assert pcp_impl._preprocess.call_args.kwargs["start_swa_cache_write"] is None

    allow_overlap = True
    pcp_impl._prepare_inputs_and_caches(attn_pcp, torch.zeros(2, 4), metadata, {})
    assert callable(pcp_impl._preprocess.call_args.kwargs["start_swa_cache_write"])

    allow_overlap = False
    flash_attn = SimpleNamespace(
        rotary_emb=SimpleNamespace(layername="rope"),
        head_dim=2,
        wq_a=lambda x: x,
        q_norm=lambda x: x,
        wq_b=lambda _x: torch.ones(2, 4),
        indexer=SimpleNamespace(fused_prologue_qw=None),
    )
    flash_meta = SimpleNamespace(
        swa=SimpleNamespace(num_actual_tokens=2),
        rope=lambda _name, _n: (None, None),
        indexer=None,
    )
    flash_impl = dsa_v41_flashmla.AscendDSAV41FlashMLAImpl.__new__(dsa_v41_flashmla.AscendDSAV41FlashMLAImpl)
    flash_impl.multistream_dsv4_dsa_overlap = True
    flash_impl.role = SimpleNamespace(has_long_context=False, is_index_source=False, is_kv_source=False)
    flash_impl._fused_qkv = Mock(return_value=None)
    flash_impl._project_prefill_qkv = Mock(return_value=None)
    flash_impl._multistream_qkv = Mock(side_effect=AssertionError("unexpected flashmla multistream qkv"))
    flash_impl._project_kv = Mock(return_value=torch.zeros(2, 2))
    flash_impl._write_swa_cache = Mock()

    out_q, prepared = flash_impl._preprocess(flash_attn, torch.zeros(2, 4), flash_meta, flash_meta)
    assert out_q is not None and prepared is None
    flash_impl._multistream_qkv.assert_not_called()
    flash_impl._project_kv.assert_called_once()
    flash_impl._write_swa_cache.assert_called_once()
