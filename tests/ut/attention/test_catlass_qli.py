# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.attention import catlass_qli, indexer
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.device.device_op import A5DeviceAdaptor


def test_config_is_opt_in_and_typed():
    assert not AscendFusionConfig().fusion_ops_catlass_qli
    assert AscendFusionConfig(fusion_ops_catlass_qli=True).fusion_ops_catlass_qli
    with pytest.raises(ValidationError):
        AscendFusionConfig(fusion_ops_catlass_qli="invalid")


@pytest.mark.parametrize("installed", [None, "2.2.1", "2.3.0", "2.3.1"])
def test_requires_new_compiler_api(monkeypatch, installed):
    def version(name):
        assert name == "ascend-catlass"
        if installed is None:
            raise catlass_qli.PackageNotFoundError
        return installed

    monkeypatch.setattr(catlass_qli, "version", version)
    if installed == "2.3.0":
        catlass_qli.check_catlass_qli_version()
    else:
        with pytest.raises(RuntimeError, match="ascend-catlass==2.3.0"):
            catlass_qli.check_catlass_qli_version()


@pytest.mark.parametrize(
    "tp,dcp,heads,dim,topk,hardware,expected",
    [
        (1, 1, 32, 128, 2048, True, True),
        (2, 1, 32, 128, 2048, True, False),
        (1, 2, 32, 128, 2048, True, False),
        (1, 1, 64, 128, 2048, True, False),
        (1, 1, 32, 64, 2048, True, False),
        (1, 1, 32, 128, 1024, True, False),
        (1, 1, 32, 128, 2048, False, False),
    ],
)
def test_eligibility(monkeypatch, tp, dcp, heads, dim, topk, hardware, expected):
    monkeypatch.setattr(catlass_qli, "is_950", lambda: hardware)
    config = SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=tp, decode_context_parallel_size=dcp))
    assert catlass_qli.supports_catlass_qli(config, heads, dim, topk) == expected


def _inputs():
    q = torch.empty(2 * 32, 128, dtype=torch.float8_e4m3fn)
    sq = torch.empty(2, 32, 2, 2, dtype=torch.float8_e8m0fnu)
    key = torch.empty_strided((4, 128, 1, 128), (32768, 128, 128, 1), dtype=q.dtype)
    scale = torch.empty_strided((4, 128, 1, 2, 2), (32768, 4, 4, 2, 1), dtype=sq.dtype)
    weights = torch.ones(2, 32, dtype=torch.bfloat16)
    meta = SimpleNamespace(
        block_table=torch.ones(2, 4, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor([257, 512], dtype=torch.int32),
    )
    return q, sq, (2, 32, 128), weights, (key, scale), meta


def test_dispatch_preserves_page_strides_and_live_lengths(monkeypatch):
    inputs = _inputs()
    module = ModuleType("vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single")
    result = torch.empty(2, 1, 2048, dtype=torch.int32)
    kernel = Mock(return_value=(result, None))
    module.quant_lightning_indexer_v2_single = kernel
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(catlass_qli, "_is_npu", lambda _: True)
    monkeypatch.setattr(catlass_qli.torch_npu.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=28))
    assert catlass_qli.try_catlass_qli(*inputs) is result
    args, kwargs = kernel.call_args
    assert args[1] is inputs[4][0] and args[4] is inputs[4][1]
    assert args[0].data_ptr() == inputs[0].data_ptr()
    assert args[2].dtype == torch.float32
    assert kwargs["cu_seqlens_q"] is inputs[-1].query_start_loc
    assert kwargs["seqused_k"] is inputs[-1].actual_seq_lengths_key
    assert kwargs["workers"] == 28 and kwargs["quant_mode"] == 3


@pytest.mark.parametrize("change", ["old_scale", "bad_start", "bad_key", "cpu"])
def test_unsupported_contract_falls_back(monkeypatch, change):
    inputs = list(_inputs())
    monkeypatch.setattr(catlass_qli, "_is_npu", lambda _: change != "cpu")
    if change == "old_scale":
        inputs[1] = torch.ones(2, 32, dtype=torch.float32)
    elif change == "bad_start":
        inputs[-1].query_start_loc = torch.tensor([0, 2], dtype=torch.int32)
    elif change == "bad_key":
        inputs[4] = (torch.empty(4, 128, 1, 64, dtype=torch.float8_e4m3fn), inputs[4][1])
    assert catlass_qli.try_catlass_qli(*inputs) is None


def test_native_fallback_retains_mxfp8_contract(monkeypatch):
    q, sq, shape, weights, cache, meta = _inputs()
    metadata_op = Mock(return_value=torch.empty(1024, dtype=torch.int32))
    expected = torch.empty(2, 1, 2048, dtype=torch.int32)
    native_op = Mock(return_value=(expected, None))
    monkeypatch.setattr(A5DeviceAdaptor, "_load_cann_quant_lightning_indexer_ops", lambda: (metadata_op, native_op))
    result = A5DeviceAdaptor.indexer_select_post_process(
        q,
        sq,
        shape,
        weights,
        cache,
        0,
        1,
        meta,
        meta.query_start_loc[1:],
        meta.actual_seq_lengths_key,
        True,
        False,
        True,
    )
    assert result is expected
    for call in (metadata_op.call_args, native_op.call_args):
        assert call.kwargs["quant_mode"] == 3
    assert native_op.call_args.kwargs["query_dequant_scale"] is sq
    assert native_op.call_args.kwargs["key_dequant_scale"] is cache[1]


def test_mxfp8_cache_spec_and_quantization(monkeypatch):
    backend = indexer.AscendSFAIndexerBackend.__new__(indexer.AscendSFAIndexerBackend)
    backend.enable_sparse_li_c4 = False
    backend.enable_sparse_li_c8 = backend.enable_catlass_qli = True
    backend.head_dim = 128
    backend.c8_k_cache_dtype = torch.float8_e4m3fn
    backend.c8_k_scale_cache_dtype = torch.float8_e8m0fnu
    source = AscendSFAIndexerCacheSpec(block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1), cache_config=SimpleNamespace(cache_dtype="fp8")
    )
    monkeypatch.setattr(indexer, "enable_sfa_dcp_replicated_indexer", lambda _: False)
    spec = backend._build_cache_spec(source, config)
    assert spec.scale_dim == 4 and spec.scale_dtype == torch.float8_e8m0fnu
    assert spec.page_size_bytes == 128 * (128 + 4)
    config = A5DeviceAdaptor.get_indexer_metadata_config(spec, SimpleNamespace(index_n_heads=32, index_head_dim=128))
    assert config.quant_mode == 3
    op = Mock(return_value=(torch.empty(64, 128, dtype=torch.float8_e4m3fn), torch.empty(64, 2, 2, dtype=torch.uint8)))
    monkeypatch.setattr(indexer.torch_npu, "npu_dynamic_mx_quant", op, raising=False)
    query, scales = backend._quantize_transformed_li_tensor(torch.zeros(2, 32, 128, dtype=torch.bfloat16))
    assert query.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.float8_e8m0fnu and scales.shape == (2, 32, 2, 2)
    assert op.call_args.kwargs["dst_type"] == torch.float8_e4m3fn
