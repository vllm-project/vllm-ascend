# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise C8 scatter and QLI across nonadjacent HiSparse manager blocks."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.binding import _quantized_indexer_views, write_hisparse_indexer_c8


@torch.inference_mode()
def test_packed_indexer_matches_dense_qli():
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("requires A3 INT8 QLI")
    gen = torch.Generator().manual_seed(123)
    stride = 6801408
    raw = torch.zeros(4 * stride, dtype=torch.int8, device="npu")
    spec = SimpleNamespace(
        hisparse_pages_per_block=16,
        block_size=2048,
        page_size_bytes=2048 * 130,
        head_size=128,
        scale_dtype=torch.float16,
        dtype=torch.int8,
        state_content_size_bytes=130,
    )

    def views(layer):
        block = torch.as_strided(
            raw, (4, 1, 2048, 130), (stride, 2048 * 130, 130, 1), storage_offset=layer * spec.page_size_bytes
        )
        return _quantized_indexer_views(block, spec)

    key, scale = views(23)
    # Managers 3 and 1 are deliberately out of order. The final write is padding.
    slots = torch.cat([torch.arange(6144, 8192), torch.arange(2048, 4096), torch.tensor([-1])]).int().npu()
    data = torch.randint(-100, 100, (4097, 128), dtype=torch.int8, generator=gen).npu()
    scales = torch.rand(4097, generator=gen).npu() * 0.2
    write_hisparse_indexer_c8(key, scale, data, scales, slots)
    pages = list(range(48, 64)) + list(range(16, 32))
    dense_key = data[:-1].reshape(32, 128, 1, 128)
    dense_scale = scales[:-1].half().reshape(32, 128, 1, 1)
    assert torch.equal(key.cpu()[pages], dense_key.cpu())
    assert torch.equal(scale.cpu()[pages], dense_scale.cpu())
    assert not torch.count_nonzero(views(0)[0].cpu())
    query = torch.randint(-100, 100, (1, 64, 128), dtype=torch.int8, generator=gen).npu()
    weights = torch.rand(1, 64, dtype=torch.float16, generator=gen).npu()
    query_scale = torch.rand(1, 64, dtype=torch.float16, generator=gen).npu()

    def topk(k, s, table):
        result = torch_npu.npu_quant_lightning_indexer(
            query=query,
            key=k,
            weights=weights,
            query_dequant_scale=query_scale,
            key_dequant_scale=s.squeeze(2),
            actual_seq_lengths_query=torch.tensor([1], dtype=torch.int32, device="npu"),
            actual_seq_lengths_key=torch.tensor([4096], dtype=torch.int32, device="npu"),
            block_table=torch.tensor([table], dtype=torch.int32, device="npu"),
            query_quant_mode=0,
            key_quant_mode=0,
            layout_query="TND",
            layout_key="PA_BSND",
            sparse_count=2048,
            sparse_mode=3,
            pre_tokens=2**63 - 1,
            next_tokens=2**63 - 1,
        )
        return (result[0] if isinstance(result, tuple) else result).cpu()

    actual = topk(key, scale, pages)
    assert actual.unique().numel() == 2048
    assert torch.equal(actual, topk(dense_key, dense_scale, list(range(32))))
