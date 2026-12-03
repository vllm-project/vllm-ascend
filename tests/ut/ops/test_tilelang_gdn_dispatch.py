# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tensor contracts; only the NPU launch boundary is mocked."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.tilelang_recoverssm.verify import _use_mixed_verify, prepare


def inputs(hk, hv, dtype, window=4, padded=False):
    batch, pages = 3, 7
    tokens = batch * window
    state = torch.empty(pages, hv, 128, 128, dtype=dtype)
    if padded:
        state = torch.empty(pages, hv, 128, 130, dtype=dtype)[..., :128]
    q = torch.empty(1, tokens, hk, 128, dtype=torch.bfloat16)
    args = (
        torch.zeros(hv),
        torch.zeros(tokens, hv, dtype=torch.bfloat16),
        torch.zeros(tokens, hv, dtype=torch.bfloat16),
        torch.zeros(hv),
        q,
        q.clone(),
        torch.empty(1, tokens, hv, 128, dtype=torch.bfloat16),
    )
    kwargs = dict(
        checkpoint_state=state,
        replay_cache=torch.empty(pages, hv, window, 257, dtype=torch.float32),
        query_start_loc=torch.tensor([0, window, window * 2, tokens], dtype=torch.int32),
        state_indices=torch.tensor([1, 4, 0], dtype=torch.int32),
        spec_query_len=window,
    )
    return args, kwargs


@pytest.mark.parametrize("ratio", [2, 3, 4])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_models_preserve_precision_and_storage(ratio, tp, dtype):
    args, kwargs = inputs(16 // tp, 16 * ratio // tp, dtype)
    out, config, flat = prepare(*args, **kwargs)
    assert out.shape == args[6].shape
    assert config[2:4] == (16 // tp, 16 * ratio // tp)
    assert flat[7].dtype == dtype
    assert flat[7].data_ptr() == kwargs["checkpoint_state"].data_ptr()
    assert flat[8].data_ptr() == kwargs["replay_cache"].data_ptr()
    assert _use_mixed_verify(args[4], args[5], kwargs["checkpoint_state"], 4) == (dtype == torch.bfloat16)


@pytest.mark.parametrize("window", [1, 4, 6])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_strided_cache_stays_on_simt(window, dtype):
    args, kwargs = inputs(2, 8, dtype, window=window, padded=True)
    _, config, flat = prepare(*args, **kwargs)
    assert config[0][7][1][-2:] == (130, 1)
    assert flat[7].data_ptr() == kwargs["checkpoint_state"].data_ptr()
    assert not _use_mixed_verify(args[4], args[5], kwargs["checkpoint_state"], window)


@pytest.mark.parametrize("ratio", [2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_public_verify_dispatch_preserves_fp32_without_triton_fallback(monkeypatch, ratio, dtype):
    from vllm_ascend.ops.tilelang_recoverssm import verify as wrapper

    args, kwargs = inputs(2, 2 * ratio, dtype)
    out, config, tensors = prepare(*args, **kwargs, shaped_qk=True)
    # Only device execution is mocked; descriptors and pointer views are real CPU tensors.
    result = SimpleNamespace(device=SimpleNamespace(type="npu"), numel=out.numel)
    monkeypatch.setattr(wrapper, "prepare", lambda *a, **kw: (result, config, tensors))
    calls = []
    mixed = Mock(return_value=lambda *values: calls.append(("mixed", values)))
    simt = Mock(return_value=lambda *values: calls.append(("simt", values)))
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.tilelang_recoverssm.verify_bf16", SimpleNamespace(compile_fused=mixed)
    )
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang_recoverssm.verify_simt", SimpleNamespace(compiled=simt))
    assert wrapper.gdn_recoverssm_verify(*args, **kwargs) is result
    assert len(calls) == 1
    assert calls[0][0] == ("simt" if dtype == torch.float32 else "mixed")
    assert calls[0][1][7].dtype == dtype
    assert calls[0][1][7].data_ptr() == kwargs["checkpoint_state"].data_ptr()


@pytest.mark.parametrize("align", [False, True])
def test_tensor_commit_api_needs_no_model_context(monkeypatch, align):
    from vllm_ascend.ops.tilelang_recoverssm.commit import commit

    plan, kernel = Mock(), Mock()
    factory = SimpleNamespace(compiled_plan=Mock(return_value=plan), compiled_commit=Mock(return_value=kernel))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang_recoverssm.commit_kernel", factory)
    counts = torch.tensor([2, 4], dtype=torch.int32)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    offsets = torch.tensor([0, 4, 8], dtype=torch.int32)
    storage = torch.empty(6 * 8, dtype=torch.int32)
    pointers = torch.zeros(4, dtype=torch.int64)
    commit(
        counts,
        indices,
        offsets,
        plan=storage,
        state_table=pointers,
        conv_table=pointers,
        capacity=8,
        pages=4,
        hv=6,
        num_layers=1,
        spec_query_len=4,
        channels=1280,
        history_len=3,
        state_layout=("float32", "bfloat16", (16384, 128, 1), (1028, 257, 1)),
        conv_dim_stride=6,
        table=torch.zeros(2, 2, dtype=torch.int32) if align else None,
        computed=counts if align else None,
        block_size=1024 if align else None,
    )
    plan.assert_called_once()
    kernel.assert_called_once()
    assert plan.call_args.args[-1] is storage
    assert kernel.call_args.args[-1] is storage
    assert factory.compiled_plan.call_args.args[-1] is align


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_bind_commit_reuses_plan_and_pooled_descriptors(monkeypatch, dtype):
    from vllm_ascend.ops.tilelang_recoverssm import commit as module

    run = Mock()
    monkeypatch.setattr(module, "commit", run)
    plan = torch.empty(6, 8, dtype=torch.int32)
    state_table = torch.empty(2, 2, 3, dtype=torch.int64)
    conv_table = torch.empty(4, 3, dtype=torch.int64)
    checkpoint = torch.empty(4, 6 * 16384 + 64, dtype=dtype)[:, : 6 * 16384].view(4, 6, 128, 128)
    replay = torch.empty(4, 6 * 1028 + 32)[:, : 6 * 1028].view(4, 6, 4, 257)
    conv = torch.empty(4, 6, 1280, dtype=torch.bfloat16).transpose(1, 2)
    bound = module.bind_commit(
        plan=plan,
        state_table=state_table,
        conv_table=conv_table,
        checkpoint=checkpoint,
        replay=replay,
        conv=conv,
        window=4,
        history=3,
    )
    counts = torch.tensor([2, 4], dtype=torch.int32)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    offsets = torch.tensor([0, 4, 8], dtype=torch.int32)
    bound(counts, indices, offsets)
    bound(counts, indices, offsets)
    first, second = run.call_args_list
    for name, storage in (("plan", plan), ("state_table", state_table), ("conv_table", conv_table)):
        assert first.kwargs[name] is second.kwargs[name]
        assert first.kwargs[name].data_ptr() == storage.data_ptr()
    assert first.kwargs["state_layout"][0] == str(dtype).removeprefix("torch.")
    assert first.kwargs["conv_dim_stride"] == 1
    assert first.kwargs["num_layers"] == 3
