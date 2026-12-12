# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.lightning_indexer import (
    qsa_select_paged_tokens_lightning_v2,
    store_quantized_indexer_rows,
)
from vllm_ascend.ops.triton.qwen4_exp.mxfp4 import quantize_qsa_mxfp4

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend 950 QuantLightningIndexerV2",
)


@torch.inference_mode()
def test_indexer_store_preserves_page_gaps_and_skips_invalid_slots():
    stride = 32 * 96
    storage = torch.full((2 + 2 * stride,), 255, dtype=torch.uint8, device="npu")
    packet = storage.as_strided((2, 32, 1, 68), (stride, 68, 68, 1), storage_offset=2)
    rows = torch.randn(4, 1, 256, dtype=torch.bfloat16, device="npu")[..., ::2]
    slots = torch.tensor([1, 33, -1, 64], device="npu")
    store_quantized_indexer_rows(packet, slots, rows)

    keys, scales = quantize_qsa_mxfp4(rows[:2])
    expected = torch.full(storage.shape, 255, dtype=torch.uint8)
    for page in range(2):
        base = 2 + page * stride
        expected[base + 64 : base + 128] = keys[page, 0].cpu()
        expected[base + 32 * 64 + 4 : base + 32 * 64 + 8] = scales.view(torch.uint8)[page].flatten().cpu()
    torch.testing.assert_close(storage.cpu(), expected)


@torch.inference_mode()
def test_qsa_mxfp4_topk_reads_strided_pages_and_group_scales():
    # The larger amax selects the next FA3 scale and produces two exact
    # FP4 midpoints. OCP with nearest-even gives the opposite Top1 results.
    keys = torch.zeros(64, 1, 128, dtype=torch.bfloat16)
    keys[7, 0, :3] = torch.tensor([1.25, 0.125, 1.875])
    keys[40, 0, :2] = torch.tensor([1.0, 0.375])
    keys[40, 0, 64:67] = torch.tensor([1.25, 0.125, 1.875])
    keys[7, 0, 64:66] = torch.tensor([1.0, 0.375])
    query = torch.zeros(2, 4, 128, dtype=torch.bfloat16)
    query[0, :, :2] = 1
    query[1, :, 64:66] = 1
    packet = torch.zeros(4, 32, 1, 68, dtype=torch.uint8, device="npu")[::2]
    slots = torch.cat((torch.arange(32, 64), torch.arange(32))).npu()
    store_quantized_indexer_rows(packet, slots, keys.npu())
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([256, 256], dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device="npu"),
        logical_positions=torch.tensor([255, 255], device="npu"),
        token_to_req=torch.tensor([0, 1], dtype=torch.int32, device="npu"),
        block_table=torch.tensor([[1, 0], [1, 0]], dtype=torch.int32, device="npu"),
        num_actual_tokens=2,
    )
    selected = qsa_select_paged_tokens_lightning_v2(query.npu(), packet, metadata, token_topk=4, compress_ratio=4)
    expected = torch.full((2, 7), -1, dtype=torch.int32)
    expected[:, 0] = torch.tensor([7, 40], dtype=torch.int32)
    torch.testing.assert_close(selected.cpu(), expected)


@pytest.mark.parametrize("tokens", [1023, 1024, 1025, 8192])
@torch.inference_mode()
def test_prefill_mxfp4_query_pack_matches_independent_heads(tokens):
    # Each 32-channel group must keep its own scale when heads share one tile.
    query = torch.randn(tokens, 4, 256, dtype=torch.bfloat16, device="npu")[..., ::2]
    query[:, 0].zero_()
    query[:, 1].mul_(32)
    query[:, 2].mul_(0.125)
    actual = quantize_qsa_mxfp4(query)
    reference = quantize_qsa_mxfp4(query.reshape(-1, 1, 128))
    for packed, expected in zip(actual, reference):
        assert torch.equal(packed.view(torch.uint8).cpu(), expected.view(torch.uint8).view(packed.shape).cpu())
