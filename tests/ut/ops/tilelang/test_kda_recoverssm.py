# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts that do not require compiling the Verify operator."""

from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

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


@pytest.mark.parametrize("bounded", [False, True])
def test_verify_warmup_keys_are_shared_across_batches(case, monkeypatch, bounded):
    owner, values = case
    owner.bind(values["checkpoint_state"], {})
    register = Mock()
    monkeypatch.setattr(owner.kernel, "register_warmup", register)
    owner.register_warmup(bounded)
    keys = tuple(verify.VerifyCompileKey(True, stride, owner.heads * verify.HEAD_DIM, bounded) for stride in (1, 4))
    register.assert_called_once_with(keys)

    # Exercise both index layouts at the minimum and maximum active batch.
    launch = Mock()
    executor = Mock(return_value=launch)
    monkeypatch.setattr(owner.kernel, "executor", executor)
    values["lower_bound"] = -5.0 if bounded else None
    for batch, starts in [(1, [0, 4]), (3, [0, 4, 6, 7])]:
        inputs = values.copy()
        for name in ("q", "k", "v", "raw_g", "raw_beta", "out"):
            inputs[name] = values[name][:, : starts[-1]]
        inputs["query_start_loc"] = torch.tensor(starts, dtype=torch.int32)
        for key in keys:
            inputs["state_indices"] = torch.ones(batch, key.index_stride, dtype=torch.int32)[:, 0]
            assert verify.kda_recoverssm_verify(**inputs) is inputs["out"]
            executor.assert_called_once_with(key)
            assert launch.call_args.args[8].shape[0] == batch
            executor.reset_mock()


@pytest.mark.parametrize("batch", [0, 4])
def test_dynamic_batch_outside_capacity_skips_executor(case, monkeypatch, batch):
    owner, values = case
    values["state_indices"] = torch.ones(batch, dtype=torch.int32)
    values["query_start_loc"] = torch.arange(batch + 1, dtype=torch.int32)
    monkeypatch.setattr(verify.VerifyKernel, "executor", Mock(side_effect=AssertionError("Must not launch")))
    assert verify._launch_kda_recoverssm_verify(**values, owner=owner) is None
