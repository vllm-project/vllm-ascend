# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the converter registry and the DSA row converters."""

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.converters import (
    CONVERTERS,
    dtype_token,
    get_converter,
    parse_convert_key,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.staging import STAGING_ROW_BYTES


def test_dtype_token_uses_short_names_and_falls_back_to_torch_names():
    assert dtype_token(torch.zeros(1, dtype=torch.bfloat16)) == "bf16"
    assert dtype_token(torch.zeros(1, dtype=torch.int8), torch.zeros(1, dtype=torch.float16)) == "int8+fp16"
    assert dtype_token(torch.zeros(1, dtype=torch.uint8)) == "uint8"


def test_parse_convert_key_maps_layer_names_to_tokens():
    assert parse_convert_key("layer.0=bf16;layer.1=int8+fp16") == {"layer.0": "bf16", "layer.1": "int8+fp16"}
    assert parse_convert_key("") == {}


def test_registry_holds_both_dsa_converters():
    assert set(CONVERTERS) == {"bf16_fp8", "int8+fp16_fp8+fp32"}
    assert get_converter("bf16_fp8", 4) is not None
    assert get_converter("fp32_fp32", 4) is None


@pytest.mark.parametrize("key", ["bf16_fp8", "int8+fp16_fp8+fp32"])
def test_staging_components_fit_one_buffer(key):
    max_rows = 4
    converter = get_converter(key, max_rows)
    components = converter.staging_components()
    assert components
    for offset, row_bytes in components:
        assert offset >= 0
        assert offset + max_rows * row_bytes <= max_rows * STAGING_ROW_BYTES
    assert converter.row_bytes <= STAGING_ROW_BYTES


def test_bf16_converter_rejects_a_non_fp8_target():
    converter = get_converter("bf16_fp8", 4)
    with pytest.raises(RuntimeError):
        converter.bind(torch.zeros(2, 4, 512, dtype=torch.bfloat16))


def test_indexer_converter_rejects_unpacked_components():
    converter = get_converter("int8+fp16_fp8+fp32", 4)
    with pytest.raises(RuntimeError):
        converter.bind([torch.zeros(2, 4, 128, dtype=torch.int8), torch.zeros(2, 4, 1, dtype=torch.float16)])


def test_indexer_converter_rejects_a_single_component():
    converter = get_converter("int8+fp16_fp8+fp32", 4)
    with pytest.raises(RuntimeError):
        converter.bind(torch.zeros(2, 4, 128, dtype=torch.int8))
