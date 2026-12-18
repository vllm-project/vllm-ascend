# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts that do not require compiling the Verify operator."""

from types import SimpleNamespace
from unittest.mock import Mock, call, create_autospec

import pytest
import torch
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as verify


@pytest.mark.parametrize("window", range(1, 10))
def test_prepare_verify_window_bounds(window, monkeypatch):
    monkeypatch.setattr(verify, "HAS_TILELANG", True)
    monkeypatch.setattr(verify, "is_950", lambda: True)
    monkeypatch.setattr(verify, "find_spec", lambda name: object())
    factory = Mock()
    monkeypatch.setattr(verify, "KDAParallelVerify", factory)
    shape = (1, 12, window, verify.HEAD_DIM)
    records = SimpleNamespace(
        correction=torch.empty(shape, dtype=torch.float32),
        key_gate=torch.empty((*shape[:-1], 2 * verify.HEAD_DIM), dtype=torch.bfloat16),
        decay_cache=torch.empty(shape, dtype=torch.float32),
        normalized_key_cache=torch.empty(shape, dtype=torch.float32),
    )
    verify.prepare_kda_verify([SimpleNamespace(recoverssm_records=records)])
    owner = getattr(records.correction, verify.VERIFY_OWNER_ATTRIBUTE, None)
    if 2 <= window <= 8:
        factory.assert_called_once_with(1, 12, window, records.correction.device)
        assert owner is factory.return_value
    else:
        factory.assert_not_called()
        assert owner is None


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


@pytest.fixture
def strided_beta(case):
    owner, values = case
    bfg = torch.randn(1, 7, owner.heads * (1 + 2 * verify.HEAD_DIM), dtype=torch.bfloat16)
    beta = bfg[..., : owner.heads]
    assert not beta.is_contiguous()
    values["raw_beta"] = beta
    return beta


@pytest.mark.parametrize("record_dtype", [torch.bfloat16, torch.float32])
def test_tilelang_reads_beta_without_copy(case, strided_beta, record_dtype, monkeypatch):
    owner, values = case
    for name in ("decay_cache", "normalized_key_cache"):
        values[name] = torch.empty_like(values[name], dtype=record_dtype)
    owner.bind(values["checkpoint_state"], {})
    launch = Mock()
    monkeypatch.setattr(owner.kernel, "executor", Mock(return_value=launch))
    monkeypatch.setattr(verify, "_fallback_verify", Mock(side_effect=AssertionError("Unexpected fallback")))

    assert verify.kda_recoverssm_verify(**values) is values["out"]
    assert launch.call_args.args[4] is strided_beta
    dense = strided_beta.contiguous()
    values["raw_beta"] = dense
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    assert launch.call_args.args[4] is dense
    assert launch.call_count == 2


def test_overlapping_beta_rows_skip_tilelang(case):
    owner, values = case
    beta = values["raw_beta"]
    values["raw_beta"] = beta[:, :1].expand_as(beta)
    assert verify._launch_kda_recoverssm_verify(**values, owner=owner) is None


@pytest.mark.parametrize("reason", ["unprepared", "unsupported_layout", "capture_miss"])
def test_fallback_keeps_strided_beta(case, strided_beta, reason, monkeypatch):
    owner, values = case
    if reason == "unprepared":
        delattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE)
    elif reason == "unsupported_layout":
        values["q"] = values["q"].contiguous()  # K and V still have packed token strides.
    else:
        owner.bind(values["checkpoint_state"], {})
        monkeypatch.setattr(owner.kernel, "_check_device", lambda: None)
        monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(strided_beta, "contiguous", Mock(side_effect=AssertionError("Unexpected beta copy")))
    fallback = create_autospec(verify._fallback_verify, return_value=values["out"])
    monkeypatch.setattr(verify, "_fallback_verify", fallback)
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    fallback.assert_called_once()
    assert fallback.call_args.args[4] is strided_beta


@pytest.mark.parametrize("record_dtype", [torch.bfloat16, torch.float32])
def test_verify_reuses_warmup_key_across_batches(case, record_dtype, monkeypatch):
    owner, values = case
    for name in ("decay_cache", "normalized_key_cache"):
        values[name] = torch.empty_like(values[name], dtype=record_dtype)
    records = SimpleNamespace(
        correction=values["correction_cache"],
        decay_cache=values["decay_cache"],
        normalized_key_cache=values["normalized_key_cache"],
    )
    state = values["checkpoint_state"]
    layer = SimpleNamespace(recoverssm_records=records, kv_cache=(None, state), gate_lower_bound=None)
    kernel = Mock(layout=owner.layout(state))
    monkeypatch.setattr(verify, "VerifyKernel", lambda layout: kernel)
    verify.register_kda_verify({"kda": layer})
    keys = tuple(
        verify.VerifyCompileKey(True, stride, owner.heads * verify.HEAD_DIM, False, record_dtype)
        for stride in (1, owner.window)
    )
    kernel.register_warmup.assert_called_once_with(keys)

    # Split the same seven tokens into two and three requests.
    values["lower_bound"] = None
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    values["query_start_loc"] = torch.tensor([0, 4, 6, 7], dtype=torch.int32)
    values["state_indices"] = torch.ones(3, owner.window, dtype=torch.int32)[:, 0]
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    assert kernel.executor.call_args_list == [call(keys[1])] * 2


@pytest.mark.parametrize("decay_dtype,key_dtype", [(torch.float32, torch.bfloat16), (torch.float16, torch.float16)])
def test_invalid_record_dtypes_skip_tilelang(case, decay_dtype, key_dtype):
    owner, values = case
    values["decay_cache"] = torch.empty_like(values["decay_cache"], dtype=decay_dtype)
    values["normalized_key_cache"] = torch.empty_like(values["normalized_key_cache"], dtype=key_dtype)
    assert verify._launch_kda_recoverssm_verify(**values, owner=owner) is None


@pytest.mark.parametrize("batch", [0, 4])
def test_dynamic_batch_outside_capacity_skips_executor(case, batch):
    owner, values = case
    values["state_indices"] = torch.ones(batch, dtype=torch.int32)
    values["query_start_loc"] = torch.arange(batch + 1, dtype=torch.int32)
    assert verify._launch_kda_recoverssm_verify(**values, owner=owner) is None
