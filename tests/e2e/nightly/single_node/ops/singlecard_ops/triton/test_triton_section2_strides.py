# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

"""Regression tests for RFC #27461 §2 strided output/cache writes."""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import write_mxfp4_indexer_cache
from vllm_ascend.ops.triton.qwen4_exp.ple_lookup import lookup
from vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows import store_qsa_c8_kv_rows
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

DEVICE = "npu"


@pytest.fixture(scope="module", autouse=True)
def _init_triton_device_properties():
    init_device_properties_triton()


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_store_qsa_c8_kv_rows_preserves_skipped_bytes_on_strided_cache():
    # RFC #27461 §2: write 128 key/value codes into alternating bytes (stride 2).
    sentinel = -55
    kc_backing = torch.full((1, 128, 1, 256), sentinel, dtype=torch.int8, device=DEVICE)
    vc_backing = torch.full((1, 128, 1, 256), sentinel, dtype=torch.int8, device=DEVICE)
    kc_packed = torch.zeros((1, 128, 1, 128), dtype=torch.int8, device=DEVICE)
    vc_packed = torch.zeros((1, 128, 1, 128), dtype=torch.int8, device=DEVICE)
    ks_strided = torch.zeros((1, 1, 128, 1), dtype=torch.float32, device=DEVICE)
    ks_packed = torch.zeros((1, 1, 128, 1), dtype=torch.float32, device=DEVICE)

    slots = torch.tensor([0], dtype=torch.int64, device=DEVICE)
    keys = torch.arange(1, 129, dtype=torch.bfloat16, device=DEVICE).view(1, 1, 128)
    values = torch.arange(1, 129, dtype=torch.bfloat16, device=DEVICE).view(1, 1, 128)
    v_scale = torch.ones((1, 128), dtype=torch.float32, device=DEVICE)

    store_qsa_c8_kv_rows(kc_backing[..., ::2], vc_backing[..., ::2], ks_strided, slots, keys, values, v_scale)
    store_qsa_c8_kv_rows(kc_packed, vc_packed, ks_packed, slots, keys, values, v_scale)

    assert (kc_backing[0, 0, 0, 1::2].cpu() == sentinel).all()
    assert (vc_backing[0, 0, 0, 1::2].cpu() == sentinel).all()
    assert torch.equal(kc_backing[0, 0, 0, ::2].cpu(), kc_packed[0, 0, 0].cpu())
    assert torch.equal(vc_backing[0, 0, 0, ::2].cpu(), vc_packed[0, 0, 0].cpu())
    assert torch.equal(ks_strided.cpu(), ks_packed.cpu())


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_write_mxfp4_indexer_cache_preserves_skipped_bytes_at_stride_two():
    # RFC #27461 §2: encode 128 values into 64 bytes at stride 2.
    sentinel = 0xA5
    x = torch.arange(1, 129, dtype=torch.bfloat16, device=DEVICE).view(1, 128) / 16.0
    slots = torch.tensor([[0, 0]], dtype=torch.int32, device=DEVICE)

    data_backing = torch.full((1, 8, 1, 128), sentinel, dtype=torch.uint8, device=DEVICE)
    scale_backing = torch.full((1, 8, 1, 8), sentinel, dtype=torch.uint8, device=DEVICE)
    data_packed = torch.zeros((1, 8, 1, 64), dtype=torch.uint8, device=DEVICE)
    scale_packed = torch.zeros((1, 8, 1, 4), dtype=torch.uint8, device=DEVICE)

    write_mxfp4_indexer_cache(x, slots, data_backing[..., ::2], scale_backing[..., ::2])
    write_mxfp4_indexer_cache(x, slots, data_packed, scale_packed)

    assert (data_backing[0, 0, 0, 1::2].cpu() == sentinel).all()
    assert (scale_backing[0, 0, 0, 1::2].cpu() == sentinel).all()
    assert torch.equal(data_backing[0, 0, 0, ::2].cpu(), data_packed[0, 0, 0].cpu())
    assert torch.equal(scale_backing[0, 0, 0, ::2].cpu(), scale_packed[0, 0, 0].cpu())


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@torch.inference_mode()
def test_ple_lookup_preserves_row_padding_on_strided_output():
    # RFC #27461 §2: write 32 BF16 columns into rows of width 64.
    table = HostUvaBuffer((16, 32), torch.bfloat16, "npu:0", "_host_table", torch.nn.Module())
    try:
        values = torch.arange(16 * 32).reshape(16, 32).bfloat16()
        assert table.tensor is not None and table.ptrs is not None
        table.tensor.copy_(values)
        ids = torch.tensor([1, 2], dtype=torch.int64, device=DEVICE)
        sentinel = torch.tensor(-7.0, dtype=torch.bfloat16)
        backing = torch.full((2, 64), sentinel, dtype=torch.bfloat16, device=DEVICE)

        lookup(table.ptrs, ids, backing[:, :32], 0, 16, 16)

        assert torch.equal(backing[:, :32].cpu(), values[[1, 2]])
        assert (backing[:, 32:].cpu() == sentinel).all()
    finally:
        table.close()
