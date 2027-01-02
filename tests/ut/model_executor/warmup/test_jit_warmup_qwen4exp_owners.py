# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for Qwen4Exp PLE lookup and LightningV2 preparation JIT warmup."""

from unittest.mock import patch

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops.triton.qwen4_exp import lightning_v2_prepare as lv2
from vllm_ascend.ops.triton.qwen4_exp import ple_lookup, ple_lookup_quantized

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="triton is not installed")


def test_lightning_v2_prepare_keys_and_warmup_inputs():
    owner = lv2._PREPARE_QSA_LIGHTNING_V2_INPUTS_KERNEL
    keys = owner.get_warmup_keys(16)
    assert len(keys) == 4
    assert {(k.compress_ratio, k.length_dtype, k.start_dtype) for k in keys} == {
        (16, ld, sd) for ld in (torch.int32, torch.int64) for sd in (torch.int32, torch.int64)
    }

    inputs = owner.warmup_inputs(keys[0])["launch_kwargs"]
    assert inputs["COMPRESS_RATIO"] == 16
    assert inputs["SCORE_WEIGHT"] == lv2._score_weight()
    assert inputs["BLOCK_SIZE"] == lv2._BLOCK_SIZE
    assert (inputs["rows"], inputs["requests"], inputs["weight_elements"]) == (1, 1, 1)
    assert (inputs["length_stride"], inputs["start_stride"]) == (1, 1)
    for name, expected_dtype, expected_shape, expected_stride in (
        ("lengths_ptr", keys[0].length_dtype, (1,), (1,)),
        ("starts_ptr", keys[0].start_dtype, (2,), (1,)),
        ("weights_ptr", torch.float32, (1, 1), (1, 1)),
        ("cu_query_ptr", keys[0].start_dtype, (2,), (1,)),
        ("compressed_ptr", keys[0].length_dtype, (1,), (1,)),
        ("residual_ptr", keys[0].length_dtype, (1,), (1,)),
    ):
        tensor = inputs[name]
        assert tensor.dtype == expected_dtype
        assert tensor.shape == expected_shape
        assert tensor.stride() == expected_stride
        assert tensor.data_ptr() % 16 == 0


def test_lightning_v2_prepare_registration_gate_and_window():
    registry = make_registry(None)
    with registry.activate():
        assert lv2.register_qsa_lightning_v2_warmup(0) is False
        assert lv2.register_qsa_lightning_v2_warmup(-4) is False
        assert lv2.register_qsa_lightning_v2_warmup(True) is False
        assert lv2.register_qsa_lightning_v2_warmup(1.5) is False  # type: ignore[arg-type]
    assert len(registry) == 0

    with patch.object(torch, "empty", side_effect=AssertionError("registration must be metadata-only")):
        with registry.activate():
            assert lv2.register_qsa_lightning_v2_warmup(16) is True
            assert lv2.register_qsa_lightning_v2_warmup(16) is True
    assert len(registry) == 1
    assert registry._registrations[lv2._PREPARE_QSA_LIGHTNING_V2_INPUTS_KERNEL] == [((16,), {})]


@pytest.mark.parametrize("global_rows", [False, True])
def test_ple_lookup_keys_and_registration(global_rows):
    owner = ple_lookup._PLE_LOOKUP_KERNEL
    keys = owner.get_warmup_keys(1024, 65536, global_rows)
    assert [k.ids_dtype for k in keys] == [torch.int32, torch.int64]
    assert all(k.width == 1024 and k.chunk == 65536 and k.global_rows is global_rows for k in keys)

    inputs = owner.warmup_inputs(keys[0])["launch_kwargs"]
    assert inputs["WIDTH"] == 1024
    assert inputs["CHUNK"] == 65536
    assert inputs["BLOCK"] == 1024
    assert inputs["GLOBAL_ROWS"] is global_rows
    assert (inputs["start"], inputs["end"]) == (1, 2)
    for name, expected_dtype, expected_shape, expected_stride in (
        ("ptrs", torch.int64, (1,), (1,)),
        ("ids", keys[0].ids_dtype, (1,), (1,)),
        ("out", torch.bfloat16, (1, 1024), (1024, 1)),
    ):
        tensor = inputs[name]
        assert tensor.dtype == expected_dtype
        assert tensor.shape == expected_shape
        assert tensor.stride() == expected_stride
        assert tensor.data_ptr() % 16 == 0

    registry = make_registry(None)
    with registry.activate():
        assert ple_lookup.register_ple_lookup_warmup(0, 65536) is False
        assert ple_lookup.register_ple_lookup_warmup(1024, 0) is False
        assert ple_lookup.register_ple_lookup_warmup(True, 65536) is False
        assert ple_lookup.register_ple_lookup_warmup(1024, 65536, global_rows=1) is False  # type: ignore[arg-type]
    assert len(registry) == 0

    with patch.object(torch, "empty", side_effect=AssertionError("registration must be metadata-only")):
        with registry.activate():
            assert ple_lookup.register_ple_lookup_warmup(1024, 65536, global_rows=global_rows) is True
            assert ple_lookup.register_ple_lookup_warmup(1024, 65536, global_rows=global_rows) is True
    assert len(registry) == 1
    assert registry._registrations[owner] == [((1024, 65536, global_rows), {})]


@pytest.mark.parametrize("is_mxfp8,expected_scale_dtype", [(False, torch.float32), (True, torch.uint8)])
def test_ple_lookup_quantized_keys_and_registration(is_mxfp8, expected_scale_dtype):
    owner = ple_lookup_quantized._PLE_LOOKUP_QUANTIZED_KERNEL
    keys = owner.get_warmup_keys(1024, 65536, is_mxfp8)
    assert [k.ids_dtype for k in keys] == [torch.int32, torch.int64]
    assert all(k.width == 1024 and k.chunk_rows == 65536 and k.is_mxfp8 is is_mxfp8 for k in keys)

    scale_cols = 1024 // ple_lookup_quantized.PLE_GROUP_SIZE
    inputs = owner.warmup_inputs(keys[0])["launch_kwargs"]
    assert inputs["EMBEDDING_WIDTH"] == 1024
    assert inputs["CHUNK_ROWS"] == 65536
    assert inputs["GROUP_SIZE"] == ple_lookup_quantized.PLE_GROUP_SIZE
    assert inputs["BLOCK_SIZE"] == 1024
    assert inputs["IS_MXFP8"] is is_mxfp8
    assert (inputs["shard_start"], inputs["shard_end"]) == (1, 2)
    for name, expected_dtype, expected_shape, expected_stride in (
        ("code_chunk_ptrs", torch.int64, (1,), (1,)),
        ("scales", expected_scale_dtype, (1, scale_cols), (scale_cols, 1)),
        ("embedding_ids", keys[0].ids_dtype, (1,), (1,)),
        ("output", torch.bfloat16, (1, 1024), (1024, 1)),
    ):
        tensor = inputs[name]
        assert tensor.dtype == expected_dtype
        assert tensor.shape == expected_shape
        assert tensor.stride() == expected_stride
        assert tensor.data_ptr() % 16 == 0

    registry = make_registry(None)
    with registry.activate():
        assert ple_lookup_quantized.register_ple_lookup_quantized_warmup(1000, 65536, is_mxfp8=is_mxfp8) is False
        assert ple_lookup_quantized.register_ple_lookup_quantized_warmup(0, 65536, is_mxfp8=is_mxfp8) is False
        assert ple_lookup_quantized.register_ple_lookup_quantized_warmup(1024, 0, is_mxfp8=is_mxfp8) is False
        assert ple_lookup_quantized.register_ple_lookup_quantized_warmup(True, 65536, is_mxfp8=is_mxfp8) is False
        assert (
            ple_lookup_quantized.register_ple_lookup_quantized_warmup(1024, 65536, is_mxfp8=1)  # type: ignore[arg-type]
            is False
        )
    assert len(registry) == 0

    with patch.object(torch, "empty", side_effect=AssertionError("registration must be metadata-only")):
        with registry.activate():
            assert ple_lookup_quantized.register_ple_lookup_quantized_warmup(1024, 65536, is_mxfp8=is_mxfp8) is True
            assert ple_lookup_quantized.register_ple_lookup_quantized_warmup(1024, 65536, is_mxfp8=is_mxfp8) is True
    assert len(registry) == 1
    assert registry._registrations[owner] == [((1024, 65536, is_mxfp8), {})]


@pytest.mark.parametrize(
    "owner,args",
    [
        (lv2._PREPARE_QSA_LIGHTNING_V2_INPUTS_KERNEL, (16,)),
        (ple_lookup._PLE_LOOKUP_KERNEL, (1024, 65536, False)),
        (ple_lookup_quantized._PLE_LOOKUP_QUANTIZED_KERNEL, (1024, 65536, False)),
    ],
)
def test_qwen4exp_owners_compile_warms_without_launching(owner, args):
    keys = owner.get_warmup_keys(*args)
    with (
        patch.object(owner.kernel, "warmup") as mock_warmup,
        patch.object(owner.kernel, "__getitem__", side_effect=AssertionError("warmup must not launch")) as mock_getitem,
    ):
        for key in keys:
            owner.compile(key)
    assert mock_warmup.call_count == len(keys)
    for call in mock_warmup.call_args_list:
        assert call.kwargs.get("grid") == (1,)
    mock_getitem.assert_not_called()
