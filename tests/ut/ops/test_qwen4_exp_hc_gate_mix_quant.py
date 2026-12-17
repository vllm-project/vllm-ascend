import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp import hc as hc_mod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


def test_hc_gate_mix_quant_cpu_fallback():
    torch.manual_seed(0)
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    gate = torch.randn(4, 16, dtype=torch.bfloat16)
    out = hc_mod.hc_gate_mix_quant(x, gate, hc_count=4)
    assert isinstance(out, PreparedLinearInput)
    assert out.quantized.shape == (4, 4)
    assert out.quantized.dtype == torch.int8
    assert out.scale is not None
    assert out.scale.shape == (4,)
    assert out.scale.dtype == torch.float32
    assert out.output_dtype == torch.bfloat16

    mixed = hc_mod.hc_gate_mix(x, gate, hc_count=4)
    deq = out.quantized.float() * out.scale.unsqueeze(-1)
    assert (deq - mixed.float()).abs().max().item() < 0.05


def test_hc_gate_mix_quant_fake():
    x = torch.empty((3, 16), dtype=torch.bfloat16, device="meta")
    gate = torch.empty((3, 16), dtype=torch.bfloat16, device="meta")
    q, scale = hc_mod._hc_gate_mix_quant_fake(x, gate, hc_count=4)
    assert q.shape == (3, 4)
    assert q.dtype == torch.int8
    assert scale.shape == (3,)
    assert scale.dtype == torch.float32
