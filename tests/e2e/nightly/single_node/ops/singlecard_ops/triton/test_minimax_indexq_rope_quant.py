# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.minimax_m3.ops.msa_m3_npu import _quantize_index_int8
from vllm_ascend.ops.rotary_embedding import rope_forward_oot
from vllm_ascend.ops.triton.msa.minimax_indexq_rope_quant import minimax_indexq_rope_quant
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


@torch.inference_mode()
def test_minimax_prefill_indexq_rope_quant_matches_split_path():
    if get_ascend_device_type() is not AscendDeviceType.A3:
        pytest.skip("MiniMax fused Index Q prefill requires Ascend A3")

    tokens, offset, head_dim, rotary_dim = 32768, 98304, 128, 64
    rng = torch.Generator().manual_seed(1024 + tokens)
    query = torch.randn((tokens, 1, head_dim), generator=rng).bfloat16()
    key = torch.randn((tokens, 1, head_dim), generator=rng).bfloat16()
    query[::257] = 0
    query[::257, :, 0] = 2
    query[::257, :, 1] = 1
    query[::257, :, 2] = -1
    query[1::257] = 0

    frequency = 10000.0 ** (-torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
    phase = torch.arange(offset + tokens, dtype=torch.float32)[:, None] * frequency
    cache = torch.cat((phase.cos(), phase.sin()), dim=-1).bfloat16()
    positions = torch.arange(offset, offset + tokens, dtype=torch.int64)
    positions[::257] = 0
    query, key, positions, cache = (tensor.npu() for tensor in (query, key, positions, cache))
    init_device_properties_triton()

    expected_q, expected_k = rope_forward_oot(positions, query, key, cache, head_dim, rotary_dim, True)
    expected_int8, expected_scale = _quantize_index_int8(expected_q)
    actual_int8, actual_scale, actual_k = minimax_indexq_rope_quant(query, key, positions, cache)

    for actual, expected in ((actual_int8, expected_int8), (actual_scale, expected_scale), (actual_k, expected_k)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
