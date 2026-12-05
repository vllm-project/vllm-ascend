# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Test packaged operator dispatcher contracts without the DSL compiler."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from vllm_ascend.ops import packaged_attention as ops


def test_candidate_qli_uses_cann_compute_and_metadata(monkeypatch, request):
    cann_ops = Mock()
    load_module = Mock(return_value=cann_ops)
    monkeypatch.setattr(ops, "import_module", load_module)
    monkeypatch.setattr(ops, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    ops._get_cann_candidate_qli_ops.cache_clear()
    request.addfinalizer(ops._get_cann_candidate_qli_ops.cache_clear)

    cu = torch.tensor([0, 1], dtype=torch.int32)
    used = torch.tensor([32768], dtype=torch.int32)
    config = dict(topk=512, layout_k="PA_BBND", candidate_topk_blocks=2048, candidate_block_size=8)
    metadata = torch.empty(1024, dtype=torch.int32)
    cann_ops.quant_lightning_indexer_metadata.return_value = metadata

    assert (
        ops.quant_lightning_indexer_metadata(cu, seqused_k=used, num_heads_q=32, num_heads_k=1, head_dim=128, **config)
        is metadata
    )
    metadata_kwargs = cann_ops.quant_lightning_indexer_metadata.call_args.kwargs
    assert metadata_kwargs["quant_mode"] == 5
    assert metadata_kwargs["cu_seqlens_q"] is cu
    assert metadata_kwargs["seqused_k"] is used
    assert metadata_kwargs["candidate_topk_blocks"] == 2048
    assert metadata_kwargs["candidate_block_size"] == 8

    q = torch.empty(1, 32, 64, dtype=torch.uint8)
    k = torch.empty(256, 128, 1, 64, dtype=torch.uint8)
    w = torch.empty(1, 32, dtype=torch.float32)
    descale_q = torch.full((1, 32, 2, 2), 127, dtype=torch.uint8)
    descale_k = torch.full((256, 128, 1, 2, 2), 127, dtype=torch.uint8)
    compute, _ = ops._get_qli_ops(candidate_topk_blocks=2048, candidate_block_size=8)
    assert (
        compute(q, k, w, descale_q, descale_k, quant_mode=1, metadata=metadata, **config)
        is cann_ops.quant_lightning_indexer.return_value
    )
    args, kwargs = cann_ops.quant_lightning_indexer.call_args
    assert kwargs["quant_mode"] == 5
    assert kwargs["metadata"] is metadata
    assert kwargs["candidate_topk_blocks"] == 2048
    assert kwargs["candidate_block_size"] == 8
    for new_scale, old_scale in zip(args[3:5], (descale_q, descale_k)):
        assert new_scale.dtype == torch.float8_e8m0fnu
        assert new_scale.data_ptr() == old_scale.data_ptr()
    load_module.assert_called_once_with("cann_ops_transformer.ops")


@pytest.mark.parametrize(
    "candidate_topk_blocks,candidate_block_size,missing_module",
    [(-1, -1, None), (2048, 16, None), (2048, 8, "cann_ops_transformer"), (2048, 8, "cann_ops_transformer.ops")],
)
def test_qli_preserves_arena_fallback(
    monkeypatch, request, candidate_topk_blocks, candidate_block_size, missing_module
):
    load_module = Mock(side_effect=ModuleNotFoundError(name=missing_module))
    load_arena_ops = Mock()
    monkeypatch.setattr(ops, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda _: True))
    monkeypatch.setattr(ops, "import_module", load_module)
    monkeypatch.setattr(ops, "_get_dsl_ops", load_arena_ops)
    ops._get_cann_candidate_qli_ops.cache_clear()
    request.addfinalizer(ops._get_cann_candidate_qli_ops.cache_clear)

    assert ops._get_qli_ops(candidate_topk_blocks, candidate_block_size) is load_arena_ops.return_value
    if missing_module is None:
        load_module.assert_not_called()
    else:
        load_module.assert_called_once_with("cann_ops_transformer.ops")
    load_arena_ops.assert_called_once_with("quant_lightning_indexer")


def test_candidate_qli_propagates_missing_cann_dependency(monkeypatch, request):
    error = ModuleNotFoundError(name="missing_cann_dependency")
    monkeypatch.setattr(ops, "import_module", Mock(side_effect=error))
    ops._get_cann_candidate_qli_ops.cache_clear()
    request.addfinalizer(ops._get_cann_candidate_qli_ops.cache_clear)

    with pytest.raises(ModuleNotFoundError) as exc_info:
        ops._get_cann_candidate_qli_ops()
    assert exc_info.value is error


@pytest.mark.parametrize("return_value,candidate_blocks", [(False, -1), (True, 2048)])
def test_indexer_meta_pipeline(return_value, candidate_blocks):
    q = torch.empty((7, 32, 64), dtype=torch.uint8, device="meta")
    k = torch.empty((3, 128, 1, 72), dtype=torch.uint8, device="meta")
    w = torch.empty((7, 32), dtype=torch.float32, device="meta")
    scale = torch.empty((7, 32, 1), dtype=torch.float32, device="meta")
    k_scale = torch.empty((3, 128, 1), dtype=torch.float32, device="meta")
    indices, values, candidates, lengths = ops.quant_lightning_indexer(
        q,
        k,
        w,
        scale,
        k_scale,
        512,
        0,
        layout_k="PA_BBND",
        return_value=return_value,
        candidate_topk_blocks=candidate_blocks,
        candidate_block_size=8,
    )
    assert indices.shape == (7, 1, 512)
    assert indices.dtype == torch.int32
    assert values.shape == ((7, 1, 512) if return_value else (0,))
    assert values.dtype == torch.bfloat16
    assert all(t.device.type == "meta" for t in (indices, values, candidates, lengths))
    assert candidates.dtype == lengths.dtype == torch.int32
    if candidate_blocks < 0:
        assert candidates.shape == lengths.shape == (0,)
        return

    assert candidates.shape == (7, 1, 2048)
    assert lengths.shape == (7, 1)
    sparse_indices, sparse_values = ops.quant_sparse_lightning_indexer(
        q,
        k,
        w,
        scale,
        candidates,
        lengths,
        512,
        0,
        8,
        descale_k=k_scale,
        layout_k="PA_BBND",
        return_value=return_value,
    )
    assert sparse_indices.shape == indices.shape
    assert sparse_indices.dtype == indices.dtype
    assert sparse_values.shape == values.shape
    assert sparse_values.dtype == values.dtype
    assert sparse_indices.device.type == sparse_values.device.type == "meta"


@pytest.mark.parametrize(
    "name",
    [
        "quant_lightning_indexer_metadata",
        "quant_sparse_lightning_indexer_metadata",
        "mixed_quant_sparse_flash_mla_metadata",
    ],
)
def test_metadata_meta_abi(name):
    lengths = torch.empty((7, 1), dtype=torch.int32, device="meta")
    cu = torch.empty((3,), dtype=torch.int32, device="meta")
    if name == "mixed_quant_sparse_flash_mla_metadata":
        metadata = getattr(ops, name)(
            lengths,
            lengths,
            cu_seqlens_q=cu,
            num_heads_q=64,
            num_heads_kv=1,
            head_dim=512,
            quant_mode=0,
        )
    else:
        kwargs = dict(cu_seqlens_q=cu, num_heads_q=32, num_heads_k=1, head_dim=128, topk=512)
        if name == "quant_sparse_lightning_indexer_metadata":
            kwargs.update(candidate_block_length=lengths, quant_mode=0, candidate_block_size=8)
        metadata = getattr(ops, name)(**kwargs)
    assert metadata.shape == (1024,)
    assert metadata.dtype == torch.int32
    assert metadata.device.type == "meta"


@pytest.mark.parametrize("return_lse", [False, True])
def test_attention_meta_outputs(return_lse):
    q = torch.empty((7, 64, 512), dtype=torch.bfloat16, device="meta")
    kv = torch.empty((3, 128, 1, 584), dtype=torch.uint8, device="meta")
    output, lse = ops.mixed_quant_sparse_flash_mla(
        q,
        ori_kv=kv,
        quant_mode=0,
        return_softmax_lse=return_lse,
    )
    assert output.shape == (7, 64, 512)
    assert output.dtype == torch.bfloat16
    assert lse.shape == ((1, 7, 64) if return_lse else (0,))
    assert lse.dtype == torch.float32
    assert output.device.type == lse.device.type == "meta"


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_attention_retires_eager_dsl_stream_uses(monkeypatch, capturing, return_lse):
    calls = Mock()
    calls.is_capturing.return_value = capturing
    stream = calls.current_stream.return_value
    npu_utils = ModuleType("torch_npu.npu.utils")
    monkeypatch.setattr(npu_utils, "_erase_stream", calls.erase_stream, raising=False)
    monkeypatch.setitem(sys.modules, npu_utils.__name__, npu_utils)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", calls.is_capturing)
    monkeypatch.setattr(torch.npu, "current_stream", calls.current_stream)
    monkeypatch.setattr(ops, "_get_dsl_ops", lambda _: (calls.attention, None))
    q = torch.empty((7, 64, 512), dtype=torch.bfloat16)
    kv = torch.empty((3, 128, 1, 584), dtype=torch.uint8)

    out, lse = ops._mixed_quant_sparse_flash_mla_impl(q, ori_kv=kv, quant_mode=0, return_softmax_lse=return_lse)

    assert calls.attention.call_args.args[0] is q
    assert calls.attention.call_args.kwargs["out"] is out
    assert calls.attention.call_args.kwargs["lse"] is lse
    assert lse.shape == ((1, 7, 64) if return_lse else (0,))
    submitted = calls.attention.call_args
    expected = [call.attention(*submitted.args, **submitted.kwargs), call.is_capturing()]
    if not capturing:
        expected.extend(
            [
                call.current_stream(q.device),
                call.current_stream().record_event(),
                call.current_stream().wait_event(stream.record_event.return_value),
                call.erase_stream(q, stream),
                call.erase_stream(out, stream),
            ]
        )
    assert calls.mock_calls == expected
