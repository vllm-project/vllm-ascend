# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts that do not require compiling the Verify operator."""

from types import SimpleNamespace
from unittest.mock import Mock, call, create_autospec

import pytest
import torch
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as verify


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
    keys = tuple(
        verify.VerifyCompileKey(True, stride, owner.heads * verify.HEAD_DIM, False) for stride in (1, owner.window)
    )
    owner.kernel.register_warmup.assert_called_once_with(keys)

    # Split the same seven tokens into two and three requests.
    values["lower_bound"] = None
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    values["query_start_loc"] = torch.tensor([0, 4, 6, 7], dtype=torch.int32)
    values["state_indices"] = torch.ones(3, owner.window, dtype=torch.int32)[:, 0]
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    assert owner.kernel.executor.call_args_list == [call(keys[1])] * 2


@pytest.mark.parametrize("batch", [0, 4])
def test_dynamic_batch_outside_capacity_skips_executor(case, batch):
    owner, values = case
    values["state_indices"] = torch.ones(batch, dtype=torch.int32)
    values["query_start_loc"] = torch.arange(batch + 1, dtype=torch.int32)
    assert verify._launch_kda_recoverssm_verify(**values, owner=owner) is None


def test_glm_verify_preserves_projection_stride_and_fp32_records(case, monkeypatch):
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
        recoverssm_records=SimpleNamespace(correction=correction, key_gate=values["kg_cache"]),
        recoverssm_beta_stride=beta_stride,
        gate_lower_bound=-5.0,
        kv_cache=(None, values["checkpoint_state"]),
    )
    monkeypatch.setattr(verify, "HAS_TILELANG", True)
    monkeypatch.setattr(verify, "find_spec", lambda _: True)
    monkeypatch.setattr(verify, "is_950", lambda: True)
    monkeypatch.setattr(
        torch.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=4, vector_core_num=8)
    )
    verify.prepare_kda_verify([layer])
    verify.register_kda_verify({"glm": layer}, warmup=False)
    owner = getattr(correction, verify.VERIFY_OWNER_ATTRIBUTE)
    assert owner.kernel.layout.beta_stride == beta_stride
    assert owner.kernel.layout.record_dtype == torch.float32
    execute = Mock()
    monkeypatch.setattr(owner.kernel, "executor", Mock(return_value=execute))
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    assert execute.call_args.args[4] is values["raw_beta"]
    assert execute.call_args.args[11].dtype == execute.call_args.args[12].dtype == torch.float32
    commit = correction._ascend_tilelang_kda_commit
    assert commit.supports([values["checkpoint_state"]], [correction], torch.float32)
    assert not commit.supports([values["checkpoint_state"]], [correction], torch.bfloat16)
    assert not commit.supports([values["checkpoint_state"]], [correction.transpose(0, 1)], torch.float32)
    values["decay_cache"] = values["decay_cache"].bfloat16()
    assert verify._launch_kda_recoverssm_verify(**values, owner=owner) is None
    execute.assert_called_once()


def test_commit_capture_miss_does_not_compile(monkeypatch):
    kernel = verify.CommitKernel(verify.CommitLayout(64, 64, 8, 20))
    monkeypatch.setattr(kernel, "_check_device", lambda: None)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(kernel, "compile", Mock(side_effect=AssertionError("compile in capture")))
    ids = torch.arange(3, dtype=torch.int32)
    assert not kernel(None, ids, ids)
    kernel.compile.assert_not_called()
