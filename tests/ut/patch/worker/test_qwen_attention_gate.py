# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.patch.worker.patch_qwen3_5 import _apply_attention_gate


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attention_gate_cpu_fallback(dtype):
    x = torch.randn(4, 16, dtype=dtype)
    gate = torch.randn(4, 32, dtype=dtype)[:, ::2]
    original = x.clone()
    result = _apply_attention_gate(x, gate)
    torch.testing.assert_close(result, original * gate.sigmoid())
    torch.testing.assert_close(x, original)
