# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.layernorm import LayerNorm

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.indexer_layernorm import normalize_indexer_key
from vllm_ascend.ops.triton.layernorm_gated import layer_norm_fwd_npu

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.STRIDED_INDEXER_PREFILL_NORM),
    reason="packed large-batch key normalization is enabled on A5",
)


@pytest.mark.parametrize("rows", [0, 1, 127, 128, 129, 1328, 2048])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("constant", [False, True])
@torch.inference_mode()
def test_packed_key_norm(rows, bias, constant):
    torch.manual_seed(17)
    packed = torch.randn(rows, 160, device="npu", dtype=torch.bfloat16)
    if constant:
        packed[:, :128].fill_(0.5)
    before = packed.clone()
    x = packed[:, :128]
    with set_current_vllm_config(VllmConfig()):
        norm = LayerNorm(128, eps=1e-6, dtype=torch.float32, bias=bias).to("npu")
    norm.weight.copy_(torch.randn_like(norm.weight) * 0.2 + 1)
    if bias:
        norm.bias.copy_(torch.randn_like(norm.bias) * 0.1)
    expected = LayerNorm.forward_native(norm, x)
    with patch("vllm_ascend.ops.indexer_layernorm.layer_norm_fwd_npu", wraps=layer_norm_fwd_npu) as kernel:
        actual = normalize_indexer_key(x, norm)
    assert kernel.call_count == int(rows >= 128)
    assert actual.dtype == x.dtype and actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=2**-6, atol=2**-6)
    torch.testing.assert_close(packed, before, rtol=0, atol=0)
