# SPDX-License-Identifier: Apache-2.0
"""Check the Inkling 2 Mini tiled short convolution and cache replay on A5."""

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import triton

from vllm_ascend.device.device_config import get_device_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.patch.worker.inkling2_mini.eager import short_conv
from vllm_ascend.patch.worker.inkling2_mini.sconv import _short_conv_prefill_kernel


@pytest.mark.parametrize(("rows", "dynamic"), [(33, False), (544, False), (544, True)])
def test_inkling2_prefill_short_conv_replay(rows, dynamic):
    if get_device_config()._device_type != AscendDeviceType.A5:
        pytest.skip("Inkling 2 Mini is validated on Ascend A5.")

    device = torch.device("npu", torch.npu.current_device())
    generator = torch.Generator().manual_seed(20261211)
    page_size, heads, taps = 128, 8, 4
    width, offset = (128, 0) if dynamic else (288, 256)
    channels = heads * width

    def values(shape):
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16).to(device)

    x, addend, residual = (values((rows, channels)) for _ in range(3))
    weights = values((taps, channels) if dynamic else (channels, taps))
    deltas = values((rows, heads * taps)) if dynamic else weights
    storage = values((12, heads, page_size, 832))
    initial_storage = storage.clone()
    output = torch.empty((rows, channels), dtype=x.dtype, device=device)

    split = rows // 2
    pos = torch.cat((torch.arange(124, 124 + split), torch.arange(259, 259 + rows - split)))
    req = (torch.arange(rows) >= split).long()
    blocks = torch.arange(12, dtype=torch.int32).reshape(2, 6)

    def slots_for(table):
        slots = table[req, pos // page_size].long() * page_size + pos % page_size
        slots[-1] = -1
        return slots

    positions = pos.to(device)
    requests = req.to(device=device, dtype=torch.int32)
    starts = (req * split).to(device=device, dtype=torch.int32)
    table = blocks.to(device)
    slots = slots_for(blocks).to(device)

    def run():
        row_tile = 1 if dynamic else 8
        _short_conv_prefill_kernel[(triton.cdiv(rows, row_tile), triton.cdiv(channels, 512))](
            x,
            weights,
            deltas,
            storage,
            positions,
            table,
            requests,
            slots,
            starts,
            addend,
            residual,
            output,
            x.stride(0),
            *weights.stride(),
            deltas.stride(0) if dynamic else 0,
            *storage.stride()[:3],
            table.stride(0),
            page_size,
            channels,
            width,
            offset,
            taps,
            (taps * (2 if dynamic else 1) + 1) ** -0.5,
            dynamic,
            True,
            True,
            512,
            rows,
            row_tile,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def check():
        expected_storage = initial_storage.clone()
        expected = short_conv(
            x,
            weights,
            expected_storage,
            positions,
            table,
            requests,
            slots,
            starts,
            offset,
            width,
            addend=addend,
            residual=residual,
            dynamic=deltas if dynamic else None,
        )
        assert torch.equal(output, expected)
        assert torch.equal(storage, expected_storage)

    run()
    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()

    x.neg_()
    remapped = blocks.flip(1)
    table.copy_(remapped)
    slots.copy_(slots_for(remapped))
    storage.copy_(initial_storage)
    graph.replay()
    check()
