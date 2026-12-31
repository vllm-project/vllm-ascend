# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch tests for KDA Verify and Commit."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from vllm.v1.worker import workspace

from tests.ut.ops.test_kimi_kda_recoverssm import make_layer
from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder
from vllm_ascend.ops.tilelang import kda
from vllm_ascend.ops.tilelang.kda import verify as glm_verify
from vllm_ascend.ops.tilelang.kda.commit import CommitKernels
from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as verify
from vllm_ascend.ops.triton.kda import recoverssm


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.npu, "get_device_properties", lambda _device: SimpleNamespace(cube_core_num=4, vector_core_num=8)
    )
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
    owner.kernel = Mock(layout=owner.layout(values["checkpoint_state"]))
    yield owner, values
    workspace.reset_workspace_manager()


def test_mixed_projection_strided_beta_launches_without_copy(case):
    owner, values = case
    bfg = torch.empty(1, 7, owner.heads * (1 + 2 * verify.HEAD_DIM), dtype=torch.bfloat16)
    beta = bfg[..., : owner.heads]
    assert not beta.is_contiguous()
    values["raw_beta"] = beta

    assert verify.kda_recoverssm_verify(**values) is values["out"]
    launch = owner.kernel.executor.return_value
    launch.assert_called_once()
    assert launch.call_args.args[4] is beta


@pytest.mark.parametrize("record_dtype", [torch.bfloat16, torch.float32])
def test_verify_reuses_warmup_key_across_batches(case, record_dtype):
    owner, values = case
    for name in ("decay_cache", "normalized_key_cache"):
        values[name] = torch.empty_like(values[name], dtype=record_dtype)
    owner.register_warmup(bounded=False, record_dtype=record_dtype)
    keys = tuple(
        verify.VerifyCompileKey(True, stride, owner.heads * verify.HEAD_DIM, False, record_dtype)
        for stride in (1, owner.window)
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


def test_glm_verify_capture_miss_skips_writes(case, monkeypatch):
    _, data = case
    owner = glm_verify.GlmVerify(3, 3, 4, torch.device("cpu"))
    records = make_layer(rows=3, heads=3, dim=128, verify_dtype=torch.float32).recoverssm_records
    owner.bind(data["checkpoint_state"], None, records, data["A_log"], data["dt_bias"], -5.0)
    out = data["out"].fill_(-1)
    args = tuple(data[k] for k in ("q", "k", "v", "raw_g", "raw_beta", "checkpoint_state"))
    args += (records, data["query_start_loc"], data["state_indices"])
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    assert owner.try_verify(*args, out) is None
    assert (out == -1).all() and not records.correction.count_nonzero()
    launch = Mock()
    monkeypatch.setattr(owner.kernel, "executor", lambda key: launch)
    assert owner.try_verify(*args, out) is out
    launch.assert_called_once()


def test_glm_fusion_checks_page_stride_not_total_history_span(case, monkeypatch):
    pages, heads, window = 1024, 64, 6
    rows, channels = window + 2, 3 * heads * 128
    with torch.device("meta"):
        layer = make_layer(heads=heads, dim=128, capacity=window, verify_dtype=torch.float32)
        state = torch.empty(pages, heads, 128, 128)
        history = torch.empty_strided((pages, rows, channels), (4_595_712 // 2, channels, 1), dtype=torch.bfloat16)
    owner = glm_verify.GlmVerify(4, heads, window, state.device)
    weights = dict(
        conv_weight=history[0, :4], norm_weight=history[0, 0, :128], norm_eps=1e-5, norm_activation="sigmoid"
    )
    register = Mock()
    monkeypatch.setattr(glm_verify.VerifyKernel, "register_warmup", register)
    args = (layer.recoverssm_records, layer.A_log, layer.dt_bias, -5.0)
    owner.bind(state, history, *args, **weights)
    standalone = glm_verify.VerifyCompileKey()
    register.assert_called_once_with((standalone, glm_verify.VerifyCompileKey(weights["norm_eps"])))
    strided = history.transpose(1, 2).contiguous().transpose(1, 2)
    for view, options in ((strided, weights), (history, weights | {"norm_activation": "silu"})):
        owner.bind(state, view, *args, **options)
        assert register.call_args == call((standalone,)) and owner.fusion is None


def test_glm_commit_rebinds_all_pages_independently_of_verify(case, monkeypatch):
    monkeypatch.setattr(recoverssm, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(recoverssm, "is_conv_state_dim_first", lambda: True)
    layers = [make_layer(heads=1, dim=128, verify_dtype=torch.float32) for _ in range(2)]
    conv, state = layers[0].kv_cache
    layers[0].kv_cache = conv, torch.empty_strided(state.shape, (state.stride(0) + 64, *state.stride()[1:]))
    builder = Glm5NextRecoverSSMMetadataBuilder.__new__(Glm5NextRecoverSSMMetadataBuilder)
    builder.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=4), num_speculative_tokens=3)
    builder._commit_layers = layers
    device = SimpleNamespace(type="npu")
    options = dict(
        device=device, heads=1, layers=2, capacity=4, window=4, conv_dtype=conv.dtype, state_dtype=state.dtype
    )
    monkeypatch.setattr(kda, "is_ascend_tilelang_available", lambda: False)
    assert CommitKernels.prepare(**options, block_size=4) is None
    monkeypatch.setattr(kda, "is_ascend_tilelang_available", lambda: True)
    assert CommitKernels.prepare(**options, block_size=3) is None
    builder._commit_kernels = CommitKernels.prepare(**options, block_size=None)
    builder.recoverssm_context = None
    original = builder._get_recoverssm_context()
    assert original.tilelang is not None and builder._get_recoverssm_context() is original
    fallback = Mock()
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(recoverssm.KDARecoverSSMCommitContext, "commit", fallback)
    ids = torch.ones(1, dtype=torch.int32)
    original.commit(ids, ids, torch.arange(2, dtype=torch.int32))
    fallback.assert_called_once()
    layers[0].kv_cache = conv, state
    rebound = builder._get_recoverssm_context()
    assert rebound is not original and rebound.tilelang is not None
    assert rebound.tilelang.addresses[0][0] == state.data_ptr()
    layers[0].recoverssm_records.correction = torch.empty_strided((4, 1, 4, 128), (640, 512, 128, 1))
    assert builder._get_recoverssm_context().tilelang is None
