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
from vllm_ascend.ops import kda_recoverssm
from vllm_ascend.ops.tilelang import kda
from vllm_ascend.ops.tilelang.kda import verify as glm_verify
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
    records.chunked_workspace = None
    verifier = kda_recoverssm.Verify(owner)
    inputs = tuple(data[k] for k in ("q", "k", "v", "raw_g", "raw_beta", "A_log", "dt_bias"))
    state, starts, indices = (data[k] for k in ("checkpoint_state", "query_start_loc", "state_indices"))
    args = (*inputs, -5.0, state, records, starts, indices)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    fallback = Mock()
    monkeypatch.setattr(recoverssm, "kda_recoverssm_verify", fallback)
    assert verifier.verify(*args, out=out) is fallback.return_value
    fallback.assert_called_once()
    assert fallback.call_args.args[9] is records.correction and fallback.call_args.kwargs["out"] is out
    assert (out == -1).all() and not records.correction.count_nonzero()
    launch = Mock()
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(owner.kernel, "_make_kernel", lambda: Mock(return_value=launch))
    assert verifier.verify(*args, out=out) is out
    launch.assert_called_once()
    assert launch.call_args.args[7] is state
    fallback.assert_called_once()


def test_glm_fusion_accepts_padded_pages_and_large_offsets(case, monkeypatch):
    pages, heads, window = 1024, 64, 6
    rows, channels = window + 2, 3 * heads * 128
    with torch.device("meta"):
        layer = make_layer(heads=heads, dim=128, capacity=window, verify_dtype=torch.float32)
        state = torch.empty_strided((pages, heads, 128, 128), (2**31 + 64, 128**2, 128, 1))
        history = torch.empty_strided((pages, rows, channels), (2**32 + 128, channels, 1), dtype=torch.bfloat16)
    owner = glm_verify.GlmVerify(4, heads, window, state.device)
    verifier = kda_recoverssm.Verify(owner)
    layer.o_norm = SimpleNamespace(weight=history[0, 0, :128], eps=1e-5, activation="sigmoid", bias=None)
    layer.kda_lower_bound = -5.0
    weight = history[0, :4]
    register = Mock()
    monkeypatch.setattr(glm_verify.VerifyKernel, "register_warmup", register)
    verifier.bind(layer, None, weight, refit=True)
    register.assert_not_called()
    verifier.bind(layer, (history, state), weight)
    standalone = glm_verify.VerifyCompileKey()
    register.assert_called_once_with((standalone, glm_verify.VerifyCompileKey(layer.o_norm.eps)))
    refit = weight.clone()
    verifier.bind(layer, (history, state), refit, refit=True)
    register.assert_called_once()
    assert owner.fusion is not None and owner.fusion.conv_weight is refit
    strided = history.transpose(1, 2).contiguous().transpose(1, 2)
    verifier.bind(layer, (strided, state), weight)
    assert register.call_args == call((standalone,)) and owner.fusion is None
    layer.o_norm.activation = "silu"
    verifier.bind(layer, (history, state), weight)
    assert register.call_args == call((standalone,)) and owner.fusion is None


def test_glm_commit_rebinds_all_pages_independently_of_verify(case, monkeypatch):
    monkeypatch.setattr(recoverssm, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(recoverssm, "is_conv_state_dim_first", lambda: True)
    layers = [make_layer(heads=1, dim=128, verify_dtype=torch.float32) for _ in range(2)]
    conv, state = layers[0].kv_cache
    layers[0].kv_cache = conv, torch.empty_strided(state.shape, (state.stride(0) + 64, *state.stride()[1:]))
    builder = Glm5NextRecoverSSMMetadataBuilder.__new__(Glm5NextRecoverSSMMetadataBuilder)
    layers[0].get_state_dtype = lambda: (conv.dtype, state.dtype)
    group = dict(zip(("first", "second"), layers))
    builder.layer_names = list(group)
    builder.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        num_speculative_tokens=3,
        compilation_config=SimpleNamespace(static_forward_context=group),
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
    )
    builder._commit_layers = None
    device = SimpleNamespace(type="npu")
    monkeypatch.setattr(kda, "is_ascend_tilelang_available", lambda: False)
    assert isinstance(
        kda_recoverssm.Commit(builder.vllm_config, builder.layer_names, device, 4).bind(layers),
        recoverssm.KDARecoverSSMCommitContext,
    )
    monkeypatch.setattr(kda, "is_ascend_tilelang_available", lambda: True)
    builder._commit = kda_recoverssm.Commit(builder.vllm_config, builder.layer_names, device, 4)
    builder.recoverssm_context = None
    original = builder._get_recoverssm_context()
    assert builder._get_recoverssm_context() is original
    fallback = Mock()
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(recoverssm.KDARecoverSSMCommitContext, "commit", fallback)
    ids = torch.ones(1, dtype=torch.int32)
    starts = torch.arange(2, dtype=torch.int32)
    original.commit(ids, ids, starts, request_indices=None)
    fallback.assert_called_once_with(ids, ids, starts, request_indices=None)
    layers[0].kv_cache = conv, state
    rebound = builder._get_recoverssm_context()
    assert rebound is not original
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    kernels = builder._commit._kernels
    plan, compact, launch = Mock(), Mock(), Mock()
    monkeypatch.setattr(kernels.plan, "kernel", lambda: plan)
    monkeypatch.setattr(kernels.compact, "kernel", lambda: compact)
    monkeypatch.setattr(kernels.state, "_make_kernel", lambda: Mock(return_value=launch))
    pages = ids.long()
    rebound.commit(ids, pages, starts, request_indices=pages)
    assert plan.call_args.kwargs["key"].dtypes == ("int32", "int64", "int32", "int64", "int64", "int64")
    assert compact.call_args.kwargs["key"].index_dtype == "int64"
    assert launch.call_args.args[0][0] == state.data_ptr() and launch.call_args.args[5] is pages
    fallback.assert_called_once()
    layers[0].recoverssm_records.correction = torch.empty_strided((4, 1, 4, 128), (640, 512, 128, 1))
    assert isinstance(builder._get_recoverssm_context(), recoverssm.KDARecoverSSMCommitContext)
