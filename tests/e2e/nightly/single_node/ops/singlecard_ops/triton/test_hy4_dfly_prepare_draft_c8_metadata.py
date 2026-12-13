# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.worker.v2.spec_decode.dfly.attention_metadata import DFlyAttentionMetadataBuilder

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@torch.inference_mode()
def test_target_reuse_metadata_updates_and_clears_padding():
    batch, padded, width, topk, window, columns, page_size = 31, 32, 6, 1024, 128, 17, 64
    snapshot = torch.arange(batch * 2 * topk * 2).reshape(batch * 2, -1)[:, ::2] % 257 - 1
    current = torch.arange(batch * columns * 2).reshape(batch, -1)[:, ::2]
    device_snapshot = snapshot.contiguous().npu().repeat_interleave(2, dim=1)[:, ::2]
    device_current = current.contiguous().npu().repeat_interleave(2, dim=1)[:, ::2]
    draft = SimpleNamespace(
        config=SimpleNamespace(target_index_topk=topk, context_local_window=window),
        query_width=width,
        layers=[SimpleNamespace(self_attn=SimpleNamespace(layer_name="draft"))],
    )
    source = SimpleNamespace(layer_name="target", kv_cache=torch.empty(1, 1, page_size, 656, device="npu"))
    builder = DFlyAttentionMetadataBuilder(draft, (source,), padded, columns * page_size, torch.device("npu"))
    builder._init_attention_buffers()
    builder.query_block_tables[0].fill_(-77)
    builder.query_indices[0].fill_(-77)
    active = torch.arange(padded) < batch
    active[::3] = False
    sources = torch.arange(padded).clamp_max(batch - 1) * 2
    anchors = torch.arange(padded) * 7 + 5
    positions = anchors[:, None] + torch.arange(width)
    metadata = builder.build(
        positions.flatten().npu(),
        (device_snapshot,),
        {"target": SimpleNamespace(block_table_tensor=device_current)},
        active.npu(),
        sources.npu(),
        anchors.npu(),
        batch,
        padded,
    )["draft"]
    expected = torch.full((padded, width, topk + window + width), -1, dtype=torch.int64)
    for request in range(batch):
        if not active[request]:
            continue
        start = int(anchors[request]) - window
        history = snapshot[sources[request]]
        history = history.masked_fill((history < 0) | (history >= start), -1)
        for query in range(width):
            expected[request, query, :topk] = history
            expected[request, query, topk : topk + window] = torch.arange(start, start + window).clamp_min(-1)
            expected[request, query, topk + window : topk + window + query + 1] = anchors[request] + torch.arange(
                query + 1
            )
    torch.testing.assert_close(metadata.indices.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(metadata.block_table[:batch].cpu(), current.int(), rtol=0, atol=0)
    assert metadata.block_table[batch:].eq(0).all()
    torch.testing.assert_close(metadata.query_positions.cpu(), positions, rtol=0, atol=0)
    torch.testing.assert_close(device_snapshot.cpu(), snapshot, rtol=0, atol=0)
    torch.testing.assert_close(device_current.cpu(), current, rtol=0, atol=0)
