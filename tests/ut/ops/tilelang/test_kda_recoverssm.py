# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts that do not require compiling the Verify operator."""

from types import SimpleNamespace
from unittest.mock import Mock, call, create_autospec

import pytest
import torch
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang.kda import verify


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _device: SimpleNamespace(cube_core_num=4))
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    owner = verify.KDAParallelVerify(3, 3, 4, torch.device("cpu"))
    q, k, v = torch.empty(1, 7, 9, 128, dtype=torch.bfloat16).split(3, dim=2)
    shape = (3, 3, 4, 128)
    values = dict(
        q=q,
        k=k,
        v=v,
        raw_g=torch.empty_like(q),
        raw_beta=torch.empty(1, 7, 3, dtype=q.dtype),
        A_log=torch.zeros(3),
        dt_bias=torch.zeros(384),
        lower_bound=-5.0,
        checkpoint_state=torch.empty(5, 3, 128, 128),
        correction_cache=torch.empty(shape),
        kg_cache=torch.empty(3, 3, 4, 256, dtype=q.dtype),
        query_start_loc=torch.tensor([0, 4, 7], dtype=torch.int32),
        state_indices=torch.ones(2, 4, dtype=torch.int32)[:, 0],
        spec_query_len=4,
        out=torch.empty_like(v),
        decay_cache=torch.empty(shape, dtype=q.dtype),
        normalized_key_cache=torch.empty(shape, dtype=q.dtype),
    )
    owner.bind(values["checkpoint_state"], {})
    setattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE, owner)
    yield owner, values
    workspace.reset_workspace_manager()


def test_mixed_projection_strided_beta_uses_fallback(case, monkeypatch):
    owner, values = case
    bfg = torch.empty(1, 7, owner.heads * (1 + 2 * 128), dtype=torch.bfloat16)
    values["raw_beta"] = bfg[..., : owner.heads]
    assert not values["raw_beta"].is_contiguous()
    monkeypatch.setattr(verify.VerifyKernel, "executor", Mock(side_effect=AssertionError("Must not launch")))
    fallback = create_autospec(verify._fallback_verify, return_value=values["out"])
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    fallback.assert_called_once()


def test_verify_reuses_warmup_key_across_batches(case):
    owner, values = case
    owner.kernel = Mock(layout=owner.layout(values["checkpoint_state"]))
    owner.register_warmup(bounded=False)
    key = verify.VerifyCompileKey(bounded=False)
    owner.kernel.register_warmup.assert_called_once_with((key,))

    # Split the same seven tokens into two and three requests.
    values["lower_bound"] = None
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    values["query_start_loc"] = torch.tensor([0, 4, 6, 7], dtype=torch.int32)
    values["state_indices"] = torch.ones(3, owner.window, dtype=torch.int32)[:, 0]
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    assert owner.kernel.executor.call_args_list == [call(key)] * 2


@pytest.mark.parametrize("batch", [0, 4])
def test_dynamic_batch_outside_capacity_skips_executor(case, batch):
    owner, values = case
    values["state_indices"] = torch.ones(batch, dtype=torch.int32)
    values["query_start_loc"] = torch.arange(batch + 1, dtype=torch.int32)
    assert verify._launch_kda_recoverssm_verify(**values, owner=owner) is None


@pytest.fixture
def glm_case(case, monkeypatch):
    _, values = case
    shape = (3, 3, 6, 128)
    beta_stride = 3 * 3 * 128 + 3 + 2 * 128
    beta = torch.empty(1, 7, beta_stride, dtype=torch.bfloat16)
    values.update(
        raw_beta=beta[..., 3 * 3 * 128 : 3 * 3 * 128 + 3],
        spec_query_len=6,
        state_indices=torch.ones(2, 6, dtype=torch.int32)[:, 0],
        correction_cache=torch.empty(shape),
        kg_cache=torch.empty(3, 3, 6, 256, dtype=torch.bfloat16),
        decay_cache=torch.empty(shape),
        normalized_key_cache=torch.empty(shape),
    )
    correction = values["correction_cache"]
    layer = SimpleNamespace(
        recoverssm_records=SimpleNamespace(
            correction=correction,
            key_gate=values["kg_cache"],
            decay_cache=values["decay_cache"],
            normalized_key_cache=values["normalized_key_cache"],
        ),
        gate_lower_bound=-5.0,
        kv_cache=(None, values["checkpoint_state"]),
    )
    monkeypatch.setattr(verify, "HAS_TILELANG", True)
    monkeypatch.setattr(verify, "find_spec", lambda _: True)
    profile = Mock()
    profile.supports.return_value = True
    monkeypatch.setattr(verify, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(
        torch.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=4, vector_core_num=8)
    )
    return layer, values


def test_glm_verify_shares_warmed_executor_across_beta_layouts(glm_case, monkeypatch):
    layer, values = glm_case
    verify.prepare_kda_verify([layer])
    register = Mock()
    monkeypatch.setattr(verify.VerifyKernel, "register_warmup", register)
    monkeypatch.setattr(verify.CommitKernel, "register_warmup", Mock())
    verify.register_kda_verify({"glm": layer})
    correction = values["correction_cache"]
    owner = getattr(correction, verify.VERIFY_OWNER_ATTRIBUTE)
    assert owner.kernel.layout.record_dtype == torch.float32
    key = verify.VerifyCompileKey(bounded=True)
    register.assert_called_once_with((key,))
    execute = Mock()
    owner.kernel._compiled_cache[key] = execute
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(owner.kernel, "compile", Mock(side_effect=AssertionError("unexpected compilation")))
    monkeypatch.setattr(verify, "_fallback_verify", Mock(side_effect=AssertionError("unexpected fallback")))
    projection = values["raw_beta"]
    dense = projection.index_select(1, torch.arange(projection.shape[1]))
    gate = values["raw_g"]
    padded = torch.empty(1, gate.shape[1], owner.heads + 1, verify.HEAD_DIM, dtype=gate.dtype)
    for beta, raw_gate, stride in ((projection, gate, 6), (dense, gate, 1), (dense, padded[:, :, :-1], 3)):
        if stride == 1:
            for name in ("q", "k", "v"):
                values[name] = values[name].contiguous()
        values.update(raw_beta=beta, raw_g=raw_gate, state_indices=torch.ones(2, stride, dtype=torch.int32)[:, 0])
        assert verify.kda_recoverssm_verify(**values) is values["out"]
        for i, name in enumerate(("q", "k", "v")):
            assert execute.call_args.args[i] is values[name]
        assert execute.call_args.args[4] is beta
        assert execute.call_args.args[11].dtype == execute.call_args.args[12].dtype == torch.float32
    assert execute.call_count == 3
    assert list(owner.kernel._compiled_cache) == [key]


def test_glm_cache_rebind_invalidates_commit_and_verify(glm_case):
    layer, values = glm_case
    verify.prepare_kda_verify([layer])
    verify.register_kda_verify({"glm": layer}, warmup=False)
    correction = values["correction_cache"]
    owner = getattr(correction, verify.VERIFY_OWNER_ATTRIBUTE)
    commit = correction._ascend_tilelang_kda_commit
    assert commit.supports([values["checkpoint_state"]], [correction], torch.float32)
    assert not commit.supports([values["checkpoint_state"]], [correction], torch.bfloat16)
    assert not commit.supports([values["checkpoint_state"]], [correction.transpose(0, 1)], torch.float32)
    layer.kv_cache = (None, values["checkpoint_state"].bfloat16())
    verify.register_kda_verify({"glm": layer}, warmup=False)
    assert owner.kernel is None
    assert not hasattr(correction, verify.TILELANG_COMMIT_ATTRIBUTE)


def test_glm_declines_before_preparing_on_unsupported_hardware(glm_case, monkeypatch):
    layer, values = glm_case
    profile = verify.get_current_hardware_profile()
    profile.supports.return_value = False
    monkeypatch.setattr(verify, "find_spec", Mock(side_effect=AssertionError("unexpected TileLang lookup")))
    verify.prepare_kda_verify([layer])
    profile.supports.assert_called_once_with(verify.HardwareCapability.SUPPORT_TILELANG)
    assert not hasattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE)


def test_glm_unsupported_records_do_not_register(glm_case, monkeypatch):
    layer, values = glm_case
    layer.recoverssm_records.decay_cache = values["decay_cache"].bfloat16()
    register = Mock()
    monkeypatch.setattr(verify.VerifyKernel, "register_warmup", register)
    verify.prepare_kda_verify([layer])
    verify.register_kda_verify({"glm": layer})
    assert not hasattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE)
    register.assert_not_called()


@pytest.mark.parametrize("reason", ["broadcast_beta", "broadcast_gate", "capture_miss"])
def test_glm_verify_declines_before_write_and_falls_back_once(glm_case, monkeypatch, reason):
    layer, values = glm_case
    verify.prepare_kda_verify([layer])
    verify.register_kda_verify({"glm": layer}, warmup=False)
    owner = getattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE)
    if reason in ("broadcast_beta", "broadcast_gate"):
        name = "raw_beta" if reason == "broadcast_beta" else "raw_g"
        values[name] = values[name][:, :1].expand_as(values[name])
        monkeypatch.setattr(owner.kernel, "executor", Mock(side_effect=AssertionError("unsupported layout")))
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(owner.kernel, "compile", Mock(side_effect=AssertionError("compile during capture")))
    monkeypatch.setattr(owner, "output", Mock(side_effect=AssertionError("borrowed output on decline")))
    values["out"] = None
    tensors = [v for v in values.values() if isinstance(v, torch.Tensor)]
    before = [v.clone() for v in tensors]
    fallback = create_autospec(verify._fallback_verify, return_value=values["v"])
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    assert verify.kda_recoverssm_verify(**values) is values["v"]
    fallback.assert_called_once()
    assert fallback.call_args.args[3] is values["raw_g"]
    assert fallback.call_args.args[4] is values["raw_beta"]
    assert fallback.call_args.kwargs["out"] is None
    for actual, original in zip(tensors, before):
        torch.testing.assert_close(actual, original, rtol=0, atol=0, equal_nan=True)


def test_glm_verify_propagates_launch_errors_without_repeating_writes(glm_case, monkeypatch):
    layer, values = glm_case
    verify.prepare_kda_verify([layer])
    verify.register_kda_verify({"glm": layer}, warmup=False)
    owner = getattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE)
    launch = Mock(side_effect=RuntimeError("launch failed"))
    monkeypatch.setattr(owner.kernel, "executor", Mock(return_value=launch))
    fallback = Mock()
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    with pytest.raises(RuntimeError, match="launch failed"):
        verify.kda_recoverssm_verify(**values)
    launch.assert_called_once()
    fallback.assert_not_called()


def test_commit_capture_miss_does_not_compile(monkeypatch):
    kernel = verify.CommitKernel(verify.CommitLayout(64, 64, 8, 20))
    monkeypatch.setattr(kernel, "_check_device", lambda: None)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(kernel, "compile", Mock(side_effect=AssertionError("compile in capture")))
    ids = torch.arange(3, dtype=torch.int32)
    assert not kernel(None, ids, ids)
    kernel.compile.assert_not_called()


def test_commit_index_views_reuse_one_executor_during_capture(monkeypatch):
    layout = verify.CommitLayout(64, 64, 8, 20)
    kernel = verify.CommitKernel(layout)
    execute = Mock()
    kernel._compiled_cache[layout] = execute
    monkeypatch.setattr(kernel, "_check_device", lambda: None)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    context = Mock(final_state_indices=torch.arange(8, dtype=torch.int32))
    lengths = torch.ones(8, dtype=torch.int32)
    for stride in (1, 3, 6):
        indices = torch.ones(2, stride, dtype=torch.int32)[:, 0]
        assert kernel(context, indices, lengths)
        assert execute.call_args.args[5] is indices
    assert not kernel(context, lengths[:1].expand(2), lengths)
    assert execute.call_count == 3
    assert list(kernel._compiled_cache) == [layout]
