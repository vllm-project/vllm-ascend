# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.lora_shrink import try_lora_shrink


@pytest.mark.parametrize(
    "rows,hidden,rank,slots,segmented",
    [
        (1, 4096, 8, 2, False),  # decode
        (4, 5120, 1, 2, False),  # rank 8 split over TP8
        (4, 5120, 2, 2, False),  # rank 8 split over TP4
        (4, 1027, 4, 2, False),  # TP-local rank and non-aligned input
        (8, 1024, 8, 576, False),  # two adapters and 288 experts
        (33, 4096, 32, 2, False),  # two-slot dot with a partial tile
        (4, 1024, 8, 2, True),
        (4, 5120, 1, 2, True),  # segmented vector reduction
        (32, 5120, 2, 2, True),  # segmented dot with a partial rank tile
        (32, 1024, 8, 2, True),  # A5 segmented dot with a masked length prefix
        (128, 4096, 16, 2, True),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_lora_shrink_replay(rows, hidden, rank, slots, segmented, dtype):
    if get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5):
        pytest.skip("The Triton Shrink path targets A3 and A5")
    gen = torch.Generator().manual_seed(23427)
    x = (torch.randn(rows, hidden + 3, generator=gen) * 0.01).to(dtype)
    a = (torch.randn(slots, rank, hidden, generator=gen) * 0.01).to(dtype)
    x_npu = x.npu()[:, :hidden]
    a_npu = a.npu().unsqueeze(1)
    out = torch.full((rows, rank), -3.0, device="npu", dtype=torch.float32)
    ids = torch.zeros(4 if segmented else rows, device="npu", dtype=torch.long)
    hint = rows // 4
    lengths = torch.full_like(ids, hint) if segmented else None

    def run():
        assert try_lora_shrink(x_npu, a_npu, out, ids, 0.5, lengths, hint)

    # Exercise cold capture separately from the Eager and replay Expand checks.
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        run()

    # An active segment grows beyond the capture hint. The skipped rows must
    # retain the sentinel even if their slot was active at capture time.
    route = torch.arange(ids.numel()) % 3 - 1
    route[route == 1] = slots - 1
    if segmented:
        sizes = torch.tensor([1, 0, rows - 2, 1])
        assert lengths is not None
        lengths.copy_(sizes)
    for replay, current in enumerate((route, torch.full_like(route, slots - 1))):
        if segmented and replay:
            # Only the live prefix is updated. An earlier long request left
            # a stale second segment that must not run past the first one.
            assert lengths is not None
            lengths.copy_(torch.tensor([rows, 4095, 1, 1]))
            current[1:] = 0
        ids.copy_(current)
        out.fill_(-3.0)
        graph.replay()
        mapping = current
        if segmented:
            mapping = current[:1].expand(rows) if replay else current.repeat_interleave(sizes)
        expected = torch.full((rows, rank), -3.0, dtype=torch.float32)
        for slot in mapping.unique().tolist():
            if slot >= 0:
                mask = mapping == slot
                expected[mask] = (x[mask, :hidden].float() @ a[slot].float().T) * 0.5
        actual = out.cpu()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        assert torch.equal(actual[mapping < 0], expected[mapping < 0])
