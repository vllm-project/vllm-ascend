# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError
from vllm.config import CUDAGraphMode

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


@pytest.mark.parametrize("rows,physical_rows", [(1, 64), (63, 64), (64, 64), (65, 128), (129, 256), (2048, 2048)])
def test_pcp_query_buckets_preserve_bytes_lengths_and_output_extent(monkeypatch, rows, physical_rows):
    _, _, _, _, cache, _ = _inputs()
    q_bytes = torch.randint(0, 256, (rows, 32, 128), dtype=torch.uint8)
    s_bytes = torch.randint(0, 256, (rows, 32, 2, 2), dtype=torch.uint8)
    q = q_bytes.view(torch.float8_e4m3fn)
    scales = s_bytes.view(torch.float8_e8m0fnu)
    weights = torch.randn(rows, 32, dtype=torch.bfloat16)
    meta = SimpleNamespace(
        block_table=torch.ones(1, 4, dtype=torch.int32),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor([512], dtype=torch.int32),
        uses_pcp_sharded_layout=True,
    )
    module = ModuleType("vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single")
    result = torch.empty(physical_rows, 1, 2048, dtype=torch.int32)
    kernel = Mock(return_value=(result, None))
    module.quant_lightning_indexer_v2_single = kernel
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(catlass_qli, "_is_npu", lambda _: True)
    monkeypatch.setattr(catlass_qli.torch_npu.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=28))
    actual = catlass_qli.try_catlass_qli(q.view(-1, 128), scales, tuple(q.shape), weights, cache, meta)
    args, kwargs = kernel.call_args
    assert actual.shape == (rows, 1, 2048) and actual.data_ptr() == result.data_ptr()
    assert args[0].shape == (physical_rows, 32, 128)
    torch.testing.assert_close(args[0][:rows].view(torch.uint8), q_bytes)
    torch.testing.assert_close(args[3][:rows].view(torch.uint8), s_bytes)
    torch.testing.assert_close(args[2][:rows], weights.float())
    assert not args[0][rows:].view(torch.uint8).count_nonzero()
    assert not args[3][rows:].view(torch.uint8).count_nonzero()
    assert not args[2][rows:].count_nonzero()
    assert args[1] is cache[0] and args[4] is cache[1]
    torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.tensor([0] + [rows] * 8, dtype=torch.int32))
    torch.testing.assert_close(kwargs["seqused_k"], torch.tensor([512] + [0] * 7, dtype=torch.int32))
    torch.testing.assert_close(kwargs["block_table"][:1], meta.block_table)
    assert not kwargs["block_table"][1:].count_nonzero()
    if rows == physical_rows:
        assert args[0].data_ptr() == q.data_ptr()
        assert args[3].data_ptr() == scales.data_ptr()


@pytest.mark.parametrize("batch,physical_batch", [(1, 8), (2, 8), (3, 8), (4, 8), (7, 8), (8, 8), (9, 16), (16, 16)])
def test_pcp_batch_buckets_preserve_live_metadata(monkeypatch, batch, physical_batch):
    rows = 65
    _, _, _, _, cache, _ = _inputs()
    q = torch.zeros(rows, 32, 128, dtype=torch.uint8).view(torch.float8_e4m3fn)
    sq = torch.zeros(rows, 32, 2, 2, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    starts = torch.arange(batch + 1, dtype=torch.int32) * (rows // batch)
    starts[-1] = rows
    lengths = torch.full((batch,), 512, dtype=torch.int32)
    table = torch.ones(batch, 4, dtype=torch.int32)
    meta = SimpleNamespace(
        query_start_loc=starts, actual_seq_lengths_key=lengths, block_table=table, uses_pcp_sharded_layout=True
    )
    module = ModuleType("vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single")
    kernel = Mock(return_value=(torch.empty(128, 1, 2048, dtype=torch.int32), None))
    module.quant_lightning_indexer_v2_single = kernel
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(catlass_qli, "_is_npu", lambda _: True)
    monkeypatch.setattr(catlass_qli.torch_npu.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=28))
    actual = catlass_qli.try_catlass_qli(q.view(-1, 128), sq, tuple(q.shape), torch.ones(rows, 32), cache, meta)
    kwargs = kernel.call_args.kwargs
    assert actual.shape == (rows, 1, 2048)
    assert kwargs["cu_seqlens_q"].shape == (physical_batch + 1,)
    assert kwargs["seqused_k"].shape == (physical_batch,)
    assert kwargs["block_table"].shape == (physical_batch, 4)
    torch.testing.assert_close(kwargs["cu_seqlens_q"][: batch + 1], starts)
    torch.testing.assert_close(kwargs["seqused_k"][:batch], lengths)
    torch.testing.assert_close(kwargs["block_table"][:batch], table)
    assert bool((kwargs["cu_seqlens_q"][batch + 1 :] == rows).all())
    assert not kwargs["seqused_k"][batch:].count_nonzero()
    assert not kwargs["block_table"][batch:].count_nonzero()
    assert meta.query_start_loc is starts and meta.block_table is table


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


@pytest.fixture
def shared_plan_dispatch(monkeypatch):
    state = SimpleNamespace(
        context=SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL), stream=11, capturing=False
    )
    monkeypatch.setattr(catlass_qli, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(catlass_qli, "get_forward_context", lambda: state.context)
    monkeypatch.setattr(catlass_qli, "_is_npu", lambda _: True)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: state.capturing)
    monkeypatch.setattr(torch.npu, "current_stream", lambda _: SimpleNamespace(npu_stream=state.stream))
    monkeypatch.setattr(catlass_qli.torch_npu.npu, "get_device_properties", lambda _: SimpleNamespace(cube_core_num=32))
    planner = ModuleType("vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single_plan")
    planner.alloc_qli_v2_metadata_plan = Mock(side_effect=lambda *a, **k: object())
    planner.run_qli_v2_metadata_plan = Mock()
    main = ModuleType("vllm_ascend.ops.catlass.qli.quant_lightning_indexer_v2_single")
    main.quant_lightning_indexer_v2_single = Mock(
        side_effect=lambda q, *a, **k: (torch.empty(q.shape[0], 1, 2048, dtype=torch.int32), None)
    )
    monkeypatch.setitem(sys.modules, planner.__name__, planner)
    monkeypatch.setitem(sys.modules, main.__name__, main)
    return state, planner, main.quant_lightning_indexer_v2_single


@pytest.mark.parametrize("pcp", [False, True])
def test_plan_shared_across_layers_but_refreshed_on_next_visit(shared_plan_dispatch, pcp):
    state, planner, main = shared_plan_dispatch
    inputs = _inputs()
    inputs[-1].uses_pcp_sharded_layout = pcp
    for layer in ("layer.0", "layer.1", "layer.2"):
        catlass_qli.try_catlass_qli(*inputs, layer_name=layer)
    assert planner.run_qli_v2_metadata_plan.call_count == 1
    first = main.call_args_list[0].kwargs["metadata_plan"]
    assert all(c.kwargs["metadata_plan"] is first for c in main.call_args_list)
    # Identical shapes and addresses, new contents, same context as graph warmup.
    inputs[-1].actual_seq_lengths_key.fill_(128)
    catlass_qli.try_catlass_qli(*inputs, layer_name="layer.0")
    catlass_qli.try_catlass_qli(*inputs, layer_name="layer.1")
    assert planner.run_qli_v2_metadata_plan.call_count == 2
    assert main.call_args.kwargs["metadata_plan"] is not first
    assert planner.run_qli_v2_metadata_plan.call_args.kwargs["seqused_k"][:2].tolist() == [128, 128]
    # A new forward must refresh even when its first layer is a different one.
    state.context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
    catlass_qli.try_catlass_qli(*inputs, layer_name="layer.1")
    assert planner.run_qli_v2_metadata_plan.call_count == 3


@pytest.mark.parametrize("change", ["metadata", "length_tensor", "capacity", "stream", "capture"])
def test_plan_isolates_incompatible_consumers(shared_plan_dispatch, change):
    state, planner, main = shared_plan_dispatch
    inputs = list(_inputs())
    catlass_qli.try_catlass_qli(*inputs, layer_name="layer.0")
    first = main.call_args.kwargs["metadata_plan"]
    if change == "metadata":
        inputs[-1] = SimpleNamespace(**vars(inputs[-1]))
    elif change == "length_tensor":
        inputs[-1].actual_seq_lengths_key = inputs[-1].actual_seq_lengths_key.clone()
    elif change == "capacity":
        inputs[-1].block_table = torch.ones(2, 8, dtype=torch.int32)
    elif change == "stream":
        state.stream = 12
    else:
        state.capturing = True
    catlass_qli.try_catlass_qli(*inputs, layer_name="layer.1")
    assert planner.run_qli_v2_metadata_plan.call_count == 2
    assert main.call_args.kwargs["metadata_plan"] is not first


def test_piecewise_capture_and_standalone_keep_local_plan(shared_plan_dispatch):
    state, planner, main = shared_plan_dispatch
    inputs = _inputs()
    catlass_qli.try_catlass_qli(*inputs)
    assert main.call_args.kwargs["metadata_plan"] is None
    state.capturing = True
    state.context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    for layer in ("layer.0", "layer.1"):
        catlass_qli.try_catlass_qli(*inputs, layer_name=layer)
        assert main.call_args.kwargs["metadata_plan"] is None
    assert planner.run_qli_v2_metadata_plan.call_count == 0
