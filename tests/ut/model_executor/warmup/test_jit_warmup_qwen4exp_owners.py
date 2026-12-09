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
    assert inputs["BLOCK_SIZE"] == lv2._BLOCK_SIZE
    assert inputs["weights_ptr"].dtype == torch.float32
    assert inputs["lengths_ptr"].dtype == keys[0].length_dtype
    assert inputs["starts_ptr"].dtype == keys[0].start_dtype


def test_lightning_v2_prepare_registration_gate_and_window():
    registry = make_registry(None)
    with registry.activate():
        assert lv2.register_qsa_lightning_v2_warmup(0) is False
        assert lv2.register_qsa_lightning_v2_warmup(-4) is False
    assert len(registry) == 0

    with patch.object(torch, "empty", side_effect=AssertionError("registration must be metadata-only")):
        with registry.activate():
            assert lv2.register_qsa_lightning_v2_warmup(16) is True
            assert lv2.register_qsa_lightning_v2_warmup(16) is True
    assert len(registry) == 1


def test_ple_lookup_keys_and_registration():
    owner = ple_lookup._PLE_LOOKUP_KERNEL
    keys = owner.get_warmup_keys(1024, 65536, False)
    assert [k.ids_dtype for k in keys] == [torch.int32, torch.int64]
    inputs = owner.warmup_inputs(keys[0])["launch_kwargs"]
    assert inputs["WIDTH"] == 1024
    assert inputs["CHUNK"] == 65536
    assert inputs["BLOCK"] == 1024
    assert inputs["GLOBAL_ROWS"] is False
    assert inputs["out"].dtype == torch.bfloat16

    registry = make_registry(None)
    with registry.activate():
        assert ple_lookup.register_ple_lookup_warmup(0, 65536) is False
        assert ple_lookup.register_ple_lookup_warmup(1024, 65536, global_rows=True) is True
    assert len(registry) == 1


@pytest.mark.parametrize("is_mxfp8,expected_scale_dtype", [(False, torch.float32), (True, torch.uint8)])
def test_ple_lookup_quantized_keys_and_registration(is_mxfp8, expected_scale_dtype):
    owner = ple_lookup_quantized._PLE_LOOKUP_QUANTIZED_KERNEL
    keys = owner.get_warmup_keys(1024, 65536, is_mxfp8)
    assert [k.ids_dtype for k in keys] == [torch.int32, torch.int64]
    inputs = owner.warmup_inputs(keys[0])["launch_kwargs"]
    assert inputs["EMBEDDING_WIDTH"] == 1024
    assert inputs["CHUNK_ROWS"] == 65536
    assert inputs["GROUP_SIZE"] == ple_lookup_quantized.PLE_GROUP_SIZE
    assert inputs["IS_MXFP8"] is is_mxfp8
    assert inputs["scales"].dtype == expected_scale_dtype

    registry = make_registry(None)
    with registry.activate():
        assert ple_lookup_quantized.register_ple_lookup_quantized_warmup(1000, 65536, is_mxfp8=is_mxfp8) is False
        assert ple_lookup_quantized.register_ple_lookup_quantized_warmup(1024, 65536, is_mxfp8=is_mxfp8) is True
    assert len(registry) == 1
