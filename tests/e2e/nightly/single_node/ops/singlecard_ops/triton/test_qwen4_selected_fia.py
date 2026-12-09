# SPDX-License-Identifier: Apache-2.0
"""Exercise selected-token QSA with live graph inputs on a single 950DT."""

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.selected_fia import selected_fia

from ..test_qwen4_native_fp8_fia import reference

pytestmark = pytest.mark.skipif(
    not torch.npu.is_available() or torch.npu.get_device_name(0).split("_")[0] != "Ascend950DT",
    reason="Qwen4 FP8 QSA compatibility path on Ascend 950DT",
)


def test_selected_fia_replay_uses_each_requests_pages_and_saved_tail():
    torch.manual_seed(24906)
    q = torch.randn(11, 16, 256, dtype=torch.bfloat16)
    k = torch.randn(12, 128, 2, 256, dtype=q.dtype)
    v = torch.randn_like(k)
    table = torch.full((2, 8192), -1, dtype=torch.int32)
    table[0, 0], table[0, -1] = 2, 1
    table[1, 0], table[1, 1] = 0, 3
    req = torch.tensor([0, 1, -1, 1, 1, 1, 1, 4, 0, 1, 1], dtype=torch.int32)
    pos = torch.tensor([1048575, 132, -1, 130, 132, 132, 1, 130, 132, 132, 2], dtype=torch.int32)
    lens = torch.tensor([1048576, 133], dtype=torch.int32)
    packed = torch.full((len(q), 515), -1, dtype=torch.int32)
    packed[:, 0], packed[:, 2], packed[:, 511], packed[:, 512] = 0, 32, 0, 132
    packed[0, 1], packed[0, 512] = 262143, -1
    # Row 5 verifies a reused draft selection whose saved residual ends before the current position.
    packed[5, 512] = 128
    out = torch.empty_like(q, device="npu")
    args = (q.npu(), k.npu()[::2], v.npu()[::2], packed.npu(), table.npu(), req.npu(), pos.npu(), lens.npu(), out)
    selected_fia(*args)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        selected_fia(*args)
    for page, live in ((1, 133), (-1, 130), (99, 133), (4, 133)):
        table[0, -1], table[1, 0], lens[1] = page, page, live
        args[4].copy_(table)
        args[7].copy_(lens)
        graph.replay()
        expected = torch.zeros_like(q)
        for i, request in enumerate(req.tolist()):
            if not 0 <= request < len(table):
                continue
            visible = min(int(pos[i]) + 1, int(lens[request]))
            residual = {t for t in packed[i, -3:].tolist() if 0 <= t < visible}
            end = (max(residual) + 1 if residual else visible) // 4
            groups = {g for g in packed[i, :-3].tolist() if 0 <= g < end}
            tokens = sorted(residual | {g * 4 + j for g in groups for j in range(4)})
            expected[i : i + 1] = reference(q[i : i + 1], k[::2], v[::2], table[request : request + 1], [tokens])
        torch.testing.assert_close(out.cpu(), expected, atol=2**-6, rtol=2**-6)
