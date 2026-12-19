# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""The V4 MXFP4 indexer has no in-tree fallback: missing operators fail fast."""

import importlib.util
from unittest import mock

import pytest
import torch
import torch_npu

import vllm_ascend.ops  # noqa: F401  (breaks the device_op import cycle)
from vllm_ascend import platform as ascend_platform
from vllm_ascend.device import device_op


def _cache_planes():
    data = torch.zeros((2, 32, 1, 64), dtype=torch.uint8)
    scale = torch.zeros((2, 32, 1, 4), dtype=torch.uint8)
    return data, scale


def test_cache_writer_requires_the_packaged_operator(monkeypatch):
    monkeypatch.setattr(device_op, "_packaged_indexer_cache_op", lambda: None)
    key = torch.zeros((8, 128), dtype=torch.bfloat16)
    slots = torch.arange(8, dtype=torch.int32)
    data, scale = _cache_planes()
    with pytest.raises(RuntimeError, match="indexer_quant_cache"):
        device_op._write_mxfp4_index_key(key, slots, data, scale)


def test_query_quantizer_requires_the_ascend_c_quantizer(monkeypatch):
    monkeypatch.delattr(torch_npu, "npu_dynamic_mx_quant", raising=False)
    layout = mock.Mock(mxfp4=True)
    with pytest.raises(RuntimeError, match="npu_dynamic_mx_quant"):
        device_op.A5DeviceAdaptor.indexer_quantize_query(torch.zeros((4, 64, 128), dtype=torch.bfloat16), layout)


def test_platform_rejects_missing_operator_package(monkeypatch):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args, **kwargs: None if name == "cann_ops_transformer" else real_find_spec(name, *args, **kwargs),
    )
    with pytest.raises(ValueError, match="cann_ops_transformer"):
        ascend_platform._require_mxfp4_indexer_operators()


def test_platform_rejects_missing_torch_npu_quantizer(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *args, **kwargs: object())
    monkeypatch.delattr(torch_npu, "npu_dynamic_mx_quant", raising=False)
    with pytest.raises(ValueError, match="npu_dynamic_mx_quant"):
        ascend_platform._require_mxfp4_indexer_operators()
