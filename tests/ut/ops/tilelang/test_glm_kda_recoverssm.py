# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.worker import workspace

from tests.ut.ops.test_kimi_kda_recoverssm import make_layer
from vllm_ascend.models.glm5next import kda
from vllm_ascend.ops import tilelang
from vllm_ascend.ops.tilelang.kda import verify


@pytest.fixture
def glm_case(monkeypatch, request):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    window = getattr(request, "param", 6)
    tokens = window + 1
    layer = make_layer(pages=5, rows=3, heads=16, dim=128, capacity=window, verify_dtype=torch.float32)
    layer.kda_lower_bound = layer.gate_lower_bound
    layer._merged_conv_weight = None
    records = layer.recoverssm_records
    h, d = layer.local_num_heads, layer.head_dim
    packed = torch.empty(1, tokens, 3 * h * d + h + 2 * d, dtype=torch.bfloat16)
    qkv, beta, _, _ = packed.split([3 * h * d, h, d, d], dim=-1)
    q, k, v = qkv.view(1, tokens, 3 * h, d).chunk(3, dim=2)
    values = dict(
        q=q,
        k=k,
        v=v,
        raw_g=torch.empty_like(q),
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        lower_bound=layer.gate_lower_bound,
        checkpoint_state=layer.kv_cache[1],
        out=torch.empty_like(v),
        query_start_loc=torch.tensor([0, window, tokens], dtype=torch.int32),
        raw_beta=beta,
        spec_query_len=window,
        state_indices=torch.ones(2, window, dtype=torch.int32)[:, 0],
        correction_cache=records.correction,
        kg_cache=records.key_gate,
        decay_cache=records.decay_cache,
        normalized_key_cache=records.normalized_key_cache,
    )
    monkeypatch.setattr(tilelang, "HAS_TILELANG", True)
    monkeypatch.setattr(tilelang, "find_spec", lambda _: True)
    profile = Mock(supports=Mock(return_value=True))
    monkeypatch.setattr(tilelang, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(
        torch.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=32, vector_core_num=64)
    )
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    yield layer, values
    workspace.reset_workspace_manager()


def _warm_verify(layer, monkeypatch, *keys):
    kda.prepare_kda_verify([layer])
    register = Mock()
    monkeypatch.setattr(verify.VerifyKernel, "register_warmup", register)
    monkeypatch.setattr(verify.CommitKernel, "register_warmup", Mock())
    kda.register_kda_verify({"glm": layer})
    register.assert_called_once_with(keys)
    owner = layer.kda_verify.owner
    execute = Mock()
    owner.kernel._compiled_cache[keys[-1]] = execute
    return owner, execute


@pytest.fixture
def bound_verify(glm_case):
    layer, values = glm_case
    kda.prepare_kda_verify([layer])
    kda.register_kda_verify({"glm": layer}, warmup=False)
    return layer, values, layer.kda_verify.owner


def test_glm_verify_shares_warmed_executor_across_beta_layouts(glm_case, monkeypatch):
    layer, values = glm_case
    key = verify.VerifyCompileKey(bounded=True)
    owner, execute = _warm_verify(layer, monkeypatch, key)
    projection = values["raw_beta"]
    dense = projection.contiguous()
    gate = values["raw_g"]
    for beta, stride in ((projection, values["spec_query_len"]), (dense, 1)):
        if stride == 1:
            for name in ("q", "k", "v"):
                values[name] = values[name].contiguous()
        values.update(raw_beta=beta, raw_g=gate, state_indices=torch.ones(2, stride, dtype=torch.int32)[:, 0])
        assert verify.kda_recoverssm_verify(**values) is values["out"]
        for i, name in enumerate(("q", "k", "v")):
            assert execute.call_args.args[i] is values[name]
        assert execute.call_args.args[4] is beta
        assert execute.call_args.args[11].dtype == execute.call_args.args[12].dtype == torch.float32
    assert execute.call_count == 2
    assert list(owner.kernel._compiled_cache) == [key]


def test_glm_declines_before_preparing_on_unsupported_hardware(glm_case, monkeypatch):
    layer, values = glm_case
    profile = tilelang.get_current_hardware_profile()
    profile.supports.return_value = False
    monkeypatch.setattr(tilelang, "find_spec", Mock(side_effect=AssertionError("unexpected TileLang lookup")))
    kda.prepare_kda_verify([layer])
    profile.supports.assert_called_once_with(tilelang.HardwareCapability.SUPPORT_TILELANG)
    assert not hasattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE)


def test_glm_verify_capture_miss_falls_back_once_before_write(bound_verify, monkeypatch):
    _, values, owner = bound_verify
    monkeypatch.setattr(owner.kernel, "compile", Mock(side_effect=AssertionError("compile during capture")))
    values["out"] = None
    tensors = [v for v in values.values() if isinstance(v, torch.Tensor)]
    before = [v.clone() for v in tensors]
    fallback = Mock(return_value=values["v"])
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    assert verify.kda_recoverssm_verify(**values) is values["v"]
    fallback.assert_called_once()
    assert fallback.call_args.args[3] is values["raw_g"]
    assert fallback.call_args.args[4] is values["raw_beta"]
    assert fallback.call_args.kwargs["out"] is None
    for actual, original in zip(tensors, before):
        torch.testing.assert_close(actual, original, rtol=0, atol=0, equal_nan=True)


def test_glm_verify_propagates_launch_errors_without_repeating_writes(bound_verify, monkeypatch):
    _, values, owner = bound_verify
    launch = Mock(side_effect=RuntimeError("launch failed"))
    monkeypatch.setattr(owner.kernel, "executor", Mock(return_value=launch))
    fallback = Mock()
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    with pytest.raises(RuntimeError, match="launch failed"):
        verify.kda_recoverssm_verify(**values)
    launch.assert_called_once()
    fallback.assert_not_called()


def test_commit_index_views_reuse_one_executor_during_capture(bound_verify):
    layer, values, _ = bound_verify
    kernel = layer.kda_verify.commit
    window = kernel.layout.window
    context = Mock(final_state_indices=torch.arange(8, dtype=torch.int32))
    lengths = torch.ones(8, dtype=torch.int32)
    assert not kernel(context, values["state_indices"], lengths)
    execute = Mock()
    kernel._compiled_cache[kernel.layout] = execute
    for stride, accepted in ((1, window), (window, window - 1)):
        lengths[0] = accepted
        indices = torch.ones(2, stride, dtype=torch.int32)[:, 0]
        assert kernel(context, indices, lengths)
        assert execute.call_args.args[5] is indices
        torch.testing.assert_close(execute.call_args.args[6], lengths[:2])
    assert execute.call_count == 2


@pytest.fixture
def conv_case(glm_case, monkeypatch):
    layer, values = glm_case
    h, d = layer.local_num_heads, layer.head_dim
    channels = 3 * h * d
    window = values["spec_query_len"]
    tokens = values["q"].shape[1]
    layer.num_spec = window - 1
    layer._merged_conv_weight = torch.zeros(4, channels, dtype=torch.bfloat16)
    layer.o_norm = SimpleNamespace(
        activation="sigmoid", eps=1e-5, weight=torch.ones(d, dtype=torch.bfloat16), bias=None
    )
    history = torch.zeros(5, window + 3, channels, dtype=torch.bfloat16)[:, : window + 2]
    layer.kv_cache = (history, layer.kv_cache[1])
    key = verify.VerifyCompileKey(bounded=True, norm_eps=layer.o_norm.eps)
    _, execute = _warm_verify(layer, monkeypatch, verify.VerifyCompileKey(bounded=True), key)
    inputs = dict(
        binding=layer.kda_verify,
        qkv=torch.empty(tokens, channels + h + 2 * d, dtype=torch.bfloat16)[:, :channels],
        raw_g=values["raw_g"],
        beta=values["raw_beta"],
        history=history,
        state=layer.kv_cache[1],
        output_gate=torch.empty(tokens, h, d, dtype=torch.bfloat16),
        starts=values["query_start_loc"],
        indices=values["state_indices"],
        out=values["out"],
    )
    return inputs, execute


def test_glm_conv_verify_capture_miss_preserves_history(conv_case):
    inputs, execute = conv_case
    owner = inputs["binding"].owner
    owner.kernel._compiled_cache.clear()
    history = inputs["history"].clone()
    inputs["out"].fill_(-1)
    assert not verify.try_glm_conv_verify(**inputs)
    execute.assert_not_called()
    assert torch.equal(inputs["history"], history)
    assert (inputs["out"] == -1).all()


def test_glm_refit_refreshes_fused_parameters_without_replacing_commit(glm_case, conv_case):
    layer, values = glm_case
    inputs, fused = conv_case
    commit = layer.kda_verify.commit
    old_state = weakref.ref(values.pop("checkpoint_state"))
    layer.kv_cache = ()
    inputs["state"] = torch.empty_like(inputs["state"])
    assert old_state() is None
    layer.conv1d = SimpleNamespace(weight=layer._merged_conv_weight.T.unsqueeze(1).clone())
    layer.dt_bias = layer.dt_bias.clone()
    layer.o_norm.weight = layer.o_norm.weight.clone()
    kda.Glm5NextLinearAttention.process_weights_after_loading(layer, torch.bfloat16)
    layer.kv_cache = (inputs["history"], inputs["state"])
    inputs["binding"] = layer.kda_verify
    assert verify.try_glm_conv_verify(**inputs)
    assert fused.call_args.args[7].data_ptr() == layer.kv_cache[1].data_ptr()
    assert fused.call_args.args[6].data_ptr() == layer.dt_bias.data_ptr()
    assert fused.call_args.args[16] is layer.o_norm.weight
    assert layer.kda_verify.commit is commit


@pytest.mark.parametrize("glm_case", [3, 6], indirect=True)
def test_glm_verify_and_commit_use_record_window(glm_case, conv_case):
    layer, values = glm_case
    inputs, fused = conv_case
    correction = values["correction_cache"]
    window = values["spec_query_len"]
    owner = layer.kda_verify.owner
    commit = layer.kda_verify.commit
    assert owner.kernel.layout.window == commit.layout.window == window
    assert commit.supports([values["checkpoint_state"]], [correction], torch.float32)

    split = Mock()
    owner.kernel._compiled_cache[verify.VerifyCompileKey(bounded=True)] = split
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    split.assert_called_once()
    for stride in (1, window):
        inputs["indices"] = torch.ones(2, stride, dtype=torch.int32)[:, 0]
        if stride == window:
            inputs["indices"][1] = verify.NULL_BLOCK_ID
            inputs["starts"][1:] = 1
        layer._merged_conv_weight.fill_(stride)
        assert verify.try_glm_conv_verify(**inputs)
        args = fused.call_args.args
        assert args[0] is inputs["qkv"] and args[1] is layer._merged_conv_weight
        assert args[2] is inputs["history"] and args[10] is inputs["out"]
        assert args[14].stride(0) == stride and args[15] is inputs["output_gate"]
        inputs["qkv"] = inputs["qkv"].contiguous()
    assert fused.call_count == 2
