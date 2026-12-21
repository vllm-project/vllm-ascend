# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the A2 private pair79 table with the original INT8 and E8M0 tensors."""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.engram.npu import HostUvaBuffer
from vllm_ascend.models.deepseek_v41.engram.pair79 import ROW_BYTES, pair79_dictionary
from vllm_ascend.ops.triton.engram_pair79 import lookup_pair79
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.utils import enable_custom_op

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A2, reason="Atlas A2 private UVA lookup")


@pytest.fixture(scope="module")
def pair79_table():
    assert enable_custom_op()
    device = torch.device("npu", torch.npu.current_device())
    # Rotate all 6,241 pairs through every position. Derive the reference
    # from the source tensors, independently of the packer and dictionary.
    alphabet = torch.tensor(
        [x for x in range(-120, 121) if x % (1 << max(0, abs(x).bit_length() - 4)) == 0], dtype=torch.int8
    )
    rows = 79**2
    pairs = (torch.arange(rows)[:, None] + torch.arange(128)) % rows
    codes = torch.stack((alphabet[pairs // 79], alphabet[pairs % 79]), dim=-1).flatten(1)
    scales = (torch.arange(rows * 8).reshape(rows, 8) % 24 + 113).byte()
    ref = (codes.float().view(-1, 8, 32) * torch.exp2(scales.float() - 127).unsqueeze(-1)).reshape(-1, 256).bfloat16()
    host = HostUvaBuffer((rows, ROW_BYTES), torch.uint8, device, "_codes_uva", torch.nn.Module())
    try:
        torch.ops._C_ascend.engram_pair79_pack(codes, scales, host.tensor)
        yield host, pair79_dictionary(device), ref
    finally:
        host.close()


@pytest.mark.parametrize("dtype,first,start", [(torch.int32, 0, 0), (torch.int64, 21, 2**33)])
def test_pair79_host_lookup(pair79_table, dtype, first, start):
    host, lut, ref = pair79_table
    init_device_properties_triton()
    cores = get_vectorcore_num()
    heads = 3
    # Cross each dispatch transition with the TP8 head count. The 8,192-token
    # case covers every source row, including the final row of the mapping.
    transitions = (cores + 1, 4 * cores, 18 * cores)
    boundaries = [(rows + heads - 1) // heads for rows in transitions]
    for tokens in (1, 25, *(t + d for t in boundaries for d in (-1, 0, 1)), 8192):
        pad = 4 if tokens == 25 else heads
        local = torch.arange(tokens * heads).view(tokens, heads) % len(ref)
        expected = torch.full((tokens, pad, 256), -777, dtype=torch.bfloat16)
        expected[:, :heads] = ref[local]
        # A layer slice has 24 visible heads but a 48-element token stride.
        ids = torch.full((tokens, 2, 24), -1, dtype=dtype)
        fields = ids[:, 1, first : first + heads]
        fields.copy_(local + start)
        fields[0, 0], fields[-1, -1] = start - 1, start + len(ref)
        expected[0, 0].zero_()
        expected[-1, heads - 1].zero_()
        ids_npu = ids.to(lut.device)
        output = torch.full((tokens * pad, 256), -777, dtype=torch.bfloat16, device=lut.device)
        args = dict(
            head_start=first,
            local_heads=heads,
            pad_heads=pad,
            output=output,
            vocab_start=start,
            vocab_end=start + len(ref),
        )
        lookup_pair79(host, lut, ids_npu[:, 1], **args)
        torch.testing.assert_close(output.cpu().view(torch.int16), expected.flatten(0, 1).view(torch.int16))
        if tokens in (25, 8192):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                lookup_pair79(host, lut, ids_npu[:, 1], **args)
            ids_npu.copy_(ids.flip(0))
            graph.replay()
            torch.testing.assert_close(output.cpu().view(torch.int16), expected.flip(0).flatten(0, 1).view(torch.int16))


@pytest.mark.parametrize("code,exponent,error", [(17, 127, "alphabet"), (-1, 112, "E8M0"), (120, 137, "E8M0")])
def test_pair79_pack_rejects_unrepresentable_values(code, exponent, error):
    assert enable_custom_op()
    codes = torch.zeros((1, 256), dtype=torch.int8)
    scales = torch.full((1, 8), 127, dtype=torch.uint8)
    codes[0, -1] = code
    scales[0, -1] = exponent
    with pytest.raises(RuntimeError, match=error):
        torch.ops._C_ascend.engram_pair79_pack(codes, scales, torch.empty((1, ROW_BYTES), dtype=torch.uint8))
