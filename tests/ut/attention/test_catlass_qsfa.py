# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from pydantic import ValidationError

from vllm_ascend.ascend_config import AscendFusionConfig
from vllm_ascend.attention import catlass_qsfa
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.catlass_qsfa import (
    CATLASS_QSFA_TABLE_WIDTH,
    check_catlass_version,
    get_catlass_qsfa_query_offsets,
    supports_catlass_qsfa,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadataBuilder
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata


def _metadata(query_tokens=6, kv_length=131072):
    lengths = torch.full((2,), kv_length, dtype=torch.int32)
    starts = torch.arange(3, dtype=torch.int32) * query_tokens
    return AscendCommonAttentionMetadata(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        seq_lens_cpu_upper_bound=lengths,
        num_reqs=2,
        num_actual_tokens=2 * query_tokens,
        num_input_tokens=2 * query_tokens,
        max_query_len=query_tokens,
        max_seq_len=kv_length,
        block_table_tensor=torch.empty((2, 0), dtype=torch.int32),
        slot_mapping=torch.empty(2 * query_tokens, dtype=torch.int64),
        causal=True,
        attn_state=AscendAttentionState.SpecDecoding,
    )


def test_catlass_config_is_typed_and_opt_in():
    assert not AscendFusionConfig().fusion_ops_catlass_qsfa
    assert AscendFusionConfig(fusion_ops_catlass_qsfa=True).fusion_ops_catlass_qsfa
    assert not AscendFusionConfig(fusion_ops_catlass_qsfa="false").fusion_ops_catlass_qsfa
    with pytest.raises(ValidationError):
        AscendFusionConfig(fusion_ops_catlass_qsfa="invalid")


@pytest.mark.parametrize(
    "package,installed",
    [
        ("ascend-catlass-dsl", "2.2.1"),
        ("ascend-catlass", "2.3.0"),
        ("ascend-catlass", "2.2.0"),
        ("ascend-catlass", None),
    ],
)
def test_catlass_dependency_version(monkeypatch, package, installed):
    def version(name):
        if name != package:
            raise catlass_qsfa.PackageNotFoundError
        if installed is None:
            raise catlass_qsfa.PackageNotFoundError
        return installed

    monkeypatch.setattr(catlass_qsfa, "version", version)
    if installed in ("2.2.1", "2.3.0"):
        check_catlass_version()
    else:
        with pytest.raises(RuntimeError, match=r"pip install ascend-catlass==2.3.0"):
            check_catlass_version()


@pytest.mark.parametrize("pcp", [1, 8])
@pytest.mark.parametrize(
    "tp,dcp,is_950,expected", [(1, 1, True, True), (2, 1, True, False), (1, 2, True, False), (1, 1, False, False)]
)
def test_catlass_hardware_and_parallelism(monkeypatch, pcp, tp, dcp, is_950, expected):
    monkeypatch.setattr(catlass_qsfa, "is_950", lambda: is_950)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp
        )
    )
    assert supports_catlass_qsfa(config) == expected


def test_catlass_uses_host_offsets_for_ragged_decode():
    ragged = replace(_metadata(), query_start_loc_cpu=torch.tensor([0, 5, 12]))
    assert get_catlass_qsfa_query_offsets(ragged, 1024) == (0, 5, 12)
    assert get_catlass_qsfa_query_offsets(_metadata(1, 128), 1) == (0, 1, 2)
    assert get_catlass_qsfa_query_offsets(ragged, 1023) is None
    assert get_catlass_qsfa_query_offsets(ragged, 0) is None


@pytest.mark.parametrize("state", list(AscendAttentionState))
@pytest.mark.parametrize("prefilling", [None, [True, True], [False, True], [False, False]])
def test_catlass_accepts_prefill_and_mixed_batch_offsets(state, prefilling):
    metadata = replace(
        _metadata(1024, 40960),
        attn_state=state,
        is_prefilling=None if prefilling is None else torch.tensor(prefilling),
        query_start_loc_cpu=torch.tensor([0, 1, 2048], dtype=torch.int32),
    )
    assert get_catlass_qsfa_query_offsets(metadata, 1055) == (0, 1, 2048)


@pytest.mark.parametrize(
    "changes",
    [
        {"num_reqs": 0},
        {"causal": False},
        {"num_input_tokens": 11},
        {"num_actual_tokens": -1},
        {"seq_lens_cpu_upper_bound": None},
        {"seq_lens_cpu_upper_bound": torch.tensor([0, 128])},
        {"seq_lens_cpu_upper_bound": torch.tensor([128])},
        {"query_start_loc_cpu": torch.tensor([0, 13, 12])},
        {"query_start_loc_cpu": torch.tensor([0, 5, 11])},
        {"query_start_loc_cpu": torch.tensor([1, 5, 12])},
        {"query_start_loc_cpu": torch.tensor([0, 12])},
    ],
)
def test_catlass_rejects_unsupported_metadata(changes):
    assert get_catlass_qsfa_query_offsets(replace(_metadata(), **changes), 1024) is None


@pytest.mark.parametrize("physical_rows", [12, 16, 2050])
def test_catlass_accepts_pcp_padding_and_empty_requests(physical_rows):
    metadata = replace(
        _metadata(),
        num_input_tokens=physical_rows,
        query_start_loc_cpu=torch.tensor([0, 12, 12]),
        seq_lens_cpu_upper_bound=torch.tensor([131072, 0]),
    )
    assert get_catlass_qsfa_query_offsets(metadata, 1024) == (0, 12, 12)


def test_catlass_accepts_fully_padded_graph_batch():
    metadata = replace(
        _metadata(),
        num_actual_tokens=0,
        query_start_loc_cpu=torch.tensor([0, 0, 0]),
        seq_lens_cpu_upper_bound=torch.tensor([0, 0]),
    )
    assert get_catlass_qsfa_query_offsets(metadata, 1024) == (0, 0, 0)


@pytest.mark.parametrize("actual", [6, 12])
def test_catlass_trims_dummy_request_slots(actual):
    metadata = replace(
        _metadata(),
        num_reqs=3,
        num_input_tokens=18,
        num_actual_tokens=actual,
        query_start_loc_cpu=torch.tensor([0, 6, 12, 18]),
        seq_lens_cpu_upper_bound=torch.tensor([128] * (actual // 6) + [0] * (3 - actual // 6)),
    )
    assert get_catlass_qsfa_query_offsets(metadata, 1024) == tuple(range(0, actual + 1, 6))
    assert get_catlass_qsfa_query_offsets(replace(metadata, num_actual_tokens=actual - 1), 1024) is None


def test_catlass_page_capacity_boundaries():
    assert get_catlass_qsfa_query_offsets(_metadata(6, 135000), 1055) == (0, 6, 12)
    assert get_catlass_qsfa_query_offsets(_metadata(6, 163840), 1281) == (0, 6, 12)
    assert get_catlass_qsfa_query_offsets(_metadata(6, 163841), 1281) is None


@pytest.mark.parametrize("width", [1055, CATLASS_QSFA_TABLE_WIDTH, CATLASS_QSFA_TABLE_WIDTH + 1])
def test_catlass_graph_capture_checks_full_table_capacity(width):
    metadata = SimpleNamespace(block_table=torch.empty(2, width), catlass_qsfa_query_offsets=(0, 6, 12))
    builder = SimpleNamespace(build=Mock(return_value=metadata))
    result = AscendSFAMetadataBuilder.build_for_cudagraph_capture(builder, _metadata(6, 1))
    assert result.catlass_qsfa_query_offsets == ((0, 6, 12) if width <= CATLASS_QSFA_TABLE_WIDTH else None)


@pytest.fixture
def dispatch(monkeypatch):
    monkeypatch.setattr(catlass_qsfa, "_is_npu", lambda _: True)
    output = torch.empty(3, 64, 512, dtype=torch.bfloat16)
    module_name = "vllm_ascend.ops.catlass.mixed_quant_sparse_flash_mla_quant_mode2"
    kernel = ModuleType(module_name)
    kernel.run = Mock(return_value=(output, None))
    monkeypatch.setitem(sys.modules, module_name, kernel)
    fallback = Mock(return_value=output)
    monkeypatch.setattr("vllm_ascend.attention.sfa_v1.DeviceOperator.execute_sparse_flash_attention_process", fallback)
    offsets = (0, 1, 3)
    metadata = SimpleNamespace(
        block_table=torch.tensor([[0, 1], [1, 0]], dtype=torch.int32),
        query_start_loc=torch.tensor(offsets, dtype=torch.int32),
        catlass_qsfa_query_offsets=offsets,
    )
    args = dict(
        self=SimpleNamespace(enable_sparse_sfa_turboquant=False, qk_rope_head_dim=64, scale=0.0625),
        ql_nope=torch.randn_like(output),
        q_pe=torch.randn(3, 64, 64, dtype=torch.bfloat16),
        kv_cache=(torch.empty(2, 128, 1, 656, dtype=torch.float8_e4m3fn),),
        topk_indices=torch.zeros(3, 1, 2048, dtype=torch.int32),
        attn_metadata=metadata,
        actual_seq_lengths_query=metadata.query_start_loc[1:],
        actual_seq_lengths_key=torch.tensor([128, 256], dtype=torch.int32),
    )
    return args, kernel.run, fallback, output


def test_pass1_routes_catlass_and_supplies_existing_host_offsets(dispatch):
    args, kernel, fallback, output = dispatch
    assert AscendSFAImpl._execute_sparse_flash_attention_process(**args) is output
    kernel.assert_called_once()
    positional, kwargs = kernel.call_args
    torch.testing.assert_close(positional[0], torch.cat((args["ql_nope"], args["q_pe"]), dim=-1))
    assert positional[1] == 2
    assert kwargs["ori_kv"] is args["kv_cache"][0]
    assert kwargs["ori_sparse_indices"] is args["topk_indices"]
    assert kwargs["cu_seqlens_q"] is args["attn_metadata"].query_start_loc
    assert kwargs["query_offsets_cpu"] is args["attn_metadata"].catlass_qsfa_query_offsets
    assert kwargs["seqused_ori_kv"] is args["actual_seq_lengths_key"]
    assert kwargs["ori_mask_mode"] == 3
    fallback.assert_not_called()


@pytest.mark.parametrize("offsets", [(0, 1, 2), (0, 0, 2), (0, 0, 0)])
def test_padded_dispatch_keeps_physical_shape_and_live_offsets(dispatch, offsets):
    args, kernel, fallback, output = dispatch
    args["attn_metadata"].catlass_qsfa_query_offsets = offsets
    args["attn_metadata"].query_start_loc = torch.tensor(offsets, dtype=torch.int32)
    assert AscendSFAImpl._execute_sparse_flash_attention_process(**args) is output
    assert kernel.call_args.args[0].shape[0] == 3
    assert kernel.call_args.kwargs["query_offsets_cpu"] == offsets
    fallback.assert_not_called()


def test_dummy_request_dispatch_slices_existing_device_metadata(dispatch):
    args, kernel, fallback, output = dispatch
    args["attn_metadata"].catlass_qsfa_query_offsets = (0, 1)
    assert AscendSFAImpl._execute_sparse_flash_attention_process(**args) is output
    kwargs = kernel.call_args.kwargs
    assert kernel.call_args.args[0].shape[0] == 3
    assert kwargs["ori_block_table"].shape[0] == 1
    assert kwargs["seqused_ori_kv"].shape == (1,)
    assert kwargs["cu_seqlens_q"].tolist() == [0, 1]
    assert kwargs["query_offsets_cpu"] == (0, 1)
    fallback.assert_not_called()


@pytest.mark.parametrize("state", [AscendAttentionState.PrefillNoCache, AscendAttentionState.ChunkedPrefill])
def test_prefill_metadata_reaches_catlass_without_device_operator(dispatch, state):
    args, kernel, fallback, output = dispatch
    common = replace(
        _metadata(1, 256),
        num_input_tokens=3,
        num_actual_tokens=3,
        query_start_loc_cpu=torch.tensor([0, 1, 3], dtype=torch.int32),
        attn_state=state,
        is_prefilling=torch.tensor([False, True]),
    )
    args["attn_metadata"].catlass_qsfa_query_offsets = get_catlass_qsfa_query_offsets(common, 2)
    assert AscendSFAImpl._execute_sparse_flash_attention_process(**args) is output
    kernel.assert_called_once()
    fallback.assert_not_called()


@pytest.mark.parametrize(
    "case",
    ["disabled", "override", "query_dtype", "heads", "rope", "cache", "indices", "offsets", "table_dtype", "cpu"],
)
def test_unsupported_dispatch_preserves_device_operator_fallback(dispatch, monkeypatch, case):
    args, kernel, fallback, output = dispatch
    if case == "disabled":
        args["attn_metadata"].catlass_qsfa_query_offsets = None
    elif case == "override":
        args["block_table"] = args["attn_metadata"].block_table
    elif case == "query_dtype":
        args["ql_nope"] = args["ql_nope"].half()
    elif case == "heads":
        args["ql_nope"] = args["ql_nope"][:, :32]
    elif case == "rope":
        args["q_pe"] = None
    elif case == "cache":
        args["kv_cache"] = (args["kv_cache"][0].view(torch.uint8),)
    elif case == "indices":
        args["topk_indices"] = args["topk_indices"].long()
    elif case == "offsets":
        args["attn_metadata"].catlass_qsfa_query_offsets = (0, 4, 3)
    elif case == "table_dtype":
        args["attn_metadata"].block_table = args["attn_metadata"].block_table.long()
    elif case == "cpu":
        monkeypatch.setattr(catlass_qsfa, "_is_npu", lambda _: False)
    assert AscendSFAImpl._execute_sparse_flash_attention_process(**args) is output
    kernel.assert_not_called()
    fallback.assert_called_once()
    assert fallback.call_args.kwargs["block_table"] is args.get("block_table")


def test_kernel_errors_are_not_silently_swallowed(dispatch):
    args, kernel, fallback, _ = dispatch
    kernel.side_effect = RuntimeError("compilation failed")
    with pytest.raises(RuntimeError, match="compilation failed"):
        AscendSFAImpl._execute_sparse_flash_attention_process(**args)
    fallback.assert_not_called()
