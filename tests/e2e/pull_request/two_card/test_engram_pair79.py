# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused lookup of registered pair79 rows, including decode and partial tiles."""

import pytest
import torch

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, HostUvaBuffer
from vllm_ascend.models.deepseek_v41.engram.pair79 import ROW_BYTES, pair79_dictionary
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Atlas A3 host lookup")


def test_pair79_host_lookup():
    assert enable_custom_op()
    device = torch.device("npu", torch.npu.current_device())
    cores = torch.npu.get_device_properties(device).vector_core_num
    lut = pair79_dictionary(device)
    # Cover all 6241 code pairs in every lane and all supported exponents.
    alphabet = torch.tensor(
        [x for x in range(-120, 121) if x % (1 << max(0, abs(x).bit_length() - 4)) == 0],
        dtype=torch.int8,
    )
    rows = 79**2
    pairs = (torch.arange(rows)[:, None] + torch.arange(128)) % rows
    codes = torch.stack((alphabet[pairs // 79], alphabet[pairs % 79]), dim=-1).flatten(1)
    scales = (torch.arange(rows * 8).reshape(rows, 8) % 24 + 113).byte()
    ref = (codes.float().view(-1, 8, 32) * torch.exp2(scales.float() - 127).unsqueeze(-1)).reshape(-1, 256).bfloat16()
    host = HostUvaBuffer((rows, ROW_BYTES), torch.uint8, device, "_codes_uva", torch.nn.Module())
    try:
        pack = torch.ops._C_ascend.engram_pair79_pack
        pack(codes, scales, host.tensor)
        # Cover the 6/7 and 24/25 dispatch boundaries, then the full alphabet.
        for tokens, heads in ((1, 1), (6, 1), (7, 1), (2, 12), (25, 1), (rows, 1)):
            n = tokens * heads
            start = 2**33 if n % 2 else 17
            dtype = torch.int64 if n % 2 else torch.int32
            ids = torch.arange(start, start + n, dtype=dtype).view(tokens, heads)
            expected = ref[:n].view(tokens, heads, 256).clone()
            if 1 < n < rows:
                ids[0, 0], ids[-1, -1] = start - 1, start + rows
                expected[0, 0].zero_()
                expected[-1, -1].zero_()
            if heads > 1:
                # TP rank 1 reads the second half of a strided layer slice.
                layers = torch.zeros((tokens, 2, 2 * heads), dtype=dtype)
                layers[:, 1, heads:] = ids
                ids_npu, first = layers.to(device)[:, 1], heads
            else:
                ids_npu, first = ids.to(device), 0
            out = torch.empty_like(expected, device=device)
            args = (host.ptrs, lut, ids_npu, out, start, start + rows, first, heads, CHUNK_ROWS, cores)
            torch.ops._C_ascend.engram_pair79_lookup(*args)
            torch.testing.assert_close(out.cpu().view(torch.int16), expected.view(torch.int16))
            if n == 6:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    torch.ops._C_ascend.engram_pair79_lookup(*args)
                ids_npu.copy_(ids.flip(0).to(device))
                graph.replay()
                torch.testing.assert_close(out.cpu().view(torch.int16), expected.flip(0).view(torch.int16))
        with pytest.raises(RuntimeError, match="alphabet"):
            pack(torch.full_like(codes[:1], 17), scales[:1], host.tensor[:1])
        with pytest.raises(RuntimeError, match="E8M0"):
            pack(codes[:1], torch.full_like(scales[:1], 137), host.tensor[:1])
    finally:
        host.close()
