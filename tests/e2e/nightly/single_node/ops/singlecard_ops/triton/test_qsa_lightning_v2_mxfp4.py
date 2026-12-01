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

pytestmark = pytest.mark.skipif(
    not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Ascend 950 QuantLightningIndexerV2",
)


@torch.inference_mode()
def test_qsa_mxfp4_topk_reads_strided_pages_and_group_scales():
    # The two single-token decode requests share history, but score different
    # MX groups. Scale-aware Top1 must return a different logical key for each.
    keys = torch.full((64, 1, 128), 0.25, dtype=torch.bfloat16)
    keys[7, :, :64] = 4
    keys[40, :, 64:] = 8
    query = torch.zeros(2, 4, 128, dtype=torch.bfloat16)
    query[0, :, :64] = 1
    query[1, :, 64:] = 1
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
