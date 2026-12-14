# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu

from vllm_ascend.attention.utils import SFA_QSFA_TILE_SIZE
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.models.hy_v4_flash.dfly_attention import draft_c8_attention

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@torch.inference_mode()
def test_paged_qsfa_matches_dense_attention_with_one_sink():
    """Exercise the actual QSFA max/sum DMA, not just synthetic statistics."""
    torch.manual_seed(1024)
    history, queries, heads, block_size = 75, 6, 32, 64
    latent = torch.randn(history + queries, 512, device="npu", dtype=torch.bfloat16)
    rope = torch.randn(history + queries, 64, device="npu", dtype=torch.bfloat16)
    payload, scales = torch_npu.npu_dynamic_block_quant(
        latent.unsqueeze(1), dst_type=torch.float8_e4m3fn, row_block_size=1, col_block_size=SFA_QSFA_TILE_SIZE
    )
    rows = pack_c8_components(payload, rope, scales)
    selected = torch.full((1, queries, 128 + queries), -1, dtype=torch.int32, device="npu")
    recalled = torch.tensor([1, 3, 60, 74], device="npu")
    selected[:, :, :4] = recalled
    for step in range(queries):
        selected[0, step, 128 : 128 + step + 1] = torch.arange(history, history + step + 1, device="npu")
    query = torch.randn(queries, heads, 576, dtype=torch.bfloat16, device="npu")
    sinks = torch.linspace(-2, 2, heads, device="npu")
    scale = 576**-0.5

    # Reconstruct quantized KV on CPU independently of the DFly decoder.
    dense_latent = (payload.cpu().float().reshape(-1, 4, 128) * scales.cpu().reshape(-1, 4, 1)).flatten(1)
    dense_rows = torch.cat((dense_latent, rope.cpu().float()), dim=-1)
    cpu_query, cpu_sinks = query.cpu().float(), sinks.cpu()
    reference = []
    for step in range(queries):
        ids = torch.cat((recalled.cpu(), torch.arange(history, history + step + 1)))
        kv = dense_rows[ids]
        scores = cpu_query[step] @ kv.T * scale
        probability = torch.cat((scores, cpu_sinks[:, None]), dim=-1).softmax(-1)[:, :-1]
        reference.append(probability @ kv[:, :512])
    expected = torch.stack(reference)
    # Imported KV uses compacted shared history instead of the local mirror.
    history_rows = rows[selected[0, 0, :128].clamp_min(0)]
    staged = torch.cat((history_rows, rows[history:]))[None]
    gathered = draft_c8_attention(query, staged, selected, sinks, scale, block_size=block_size)
    torch.testing.assert_close(gathered.cpu().float(), expected, atol=2**-6, rtol=2**-6)
    assert (gathered.cpu().float() - expected).abs().max() <= 1
