# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib.util import find_spec
from types import SimpleNamespace

import pytest
import torch

if find_spec("vllm.models.hy_v4_flash") is None:
    pytest.skip("requires paired vLLM main HY4 implementation", allow_module_level=True)
if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the target prerequisite #25711", allow_module_level=True)

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash import moe


@pytest.mark.skipif(not torch.npu.is_available() or not is_950(), reason="requires Ascend 950")
def test_router_preserves_logits_across_packed_prefill_rows(monkeypatch):
    generator = torch.Generator().manual_seed(1024)
    row = torch.randn(1, 3072, generator=generator, dtype=torch.bfloat16)
    weight = torch.randn(512, 3072, generator=generator, dtype=torch.bfloat16)
    gate = moe.FlashGateLinear.__new__(moe.FlashGateLinear)
    torch.nn.Module.__init__(gate)
    gate.mixed_serving = True
    gate.prefill_router_weight = weight.npu()
    gate.out_dtype = torch.float32
    gate.bias = None
    batch = SimpleNamespace(prefill_reqs=(True,), precise_decode_reqs=(False,))
    monkeypatch.setattr(moe, "get_flash_attention_metadata", lambda name: batch)
    monkeypatch.setattr(
        moe.GateLinear,
        "forward",
        lambda self, x: (x.float() @ self.prefill_router_weight.float().T, None),
    )

    # The same prompt token can occupy the end of a serial chunk or an
    # interior row after speculative decode tokens have been packed first.
    packed = row.npu().expand(4096, -1).contiguous()
    serial, _ = gate(packed)
    batch.prefill_reqs = (False, False, True)
    batch.precise_decode_reqs = (True, True, False)
    mixed, _ = gate(packed)
    torch.testing.assert_close(mixed[35], serial[-1], rtol=0, atol=0)
    reference = (row.double() @ weight.double().T).float().squeeze(0)
    torch.testing.assert_close(mixed[35].cpu(), reference, rtol=1e-5, atol=2e-4)
