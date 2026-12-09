# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from statistics import median

import pytest
import torch
import torch.nn.functional as F
import torch_npu
from vllm.config import VllmConfig, set_current_vllm_config

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.activation import AscendSiluAndMul
from vllm_ascend.ops.layernorm import AscendRMSNorm

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)


def _assert_bf16_reference(actual, reference):
    assert actual.shape == reference.shape
    assert actual.dtype == torch.bfloat16
    assert actual.device.type == "npu"
    diff = (actual.cpu().float() - reference).abs()
    assert (diff <= (1 + reference.abs()) * 2**-6).float().mean().item() >= 0.99
    assert diff.max().item() <= 1


@pytest.mark.parametrize("hidden_size", [11008, 12288, 14336])
@torch.inference_mode()
def test_shared_swiglu_matches_reference_and_native(hidden_size):
    generator = torch.Generator().manual_seed(42)
    with set_current_vllm_config(VllmConfig()):
        layer = AscendSiluAndMul()
        # Vary row count while exercising the same width, including cached launch.
        for rows in (1, 17):
            x = torch.randn(rows, 2 * hidden_size, generator=generator).to(torch.bfloat16)
            gate, up = x.float().chunk(2, dim=-1)
            reference = F.silu(gate) * up
            x_npu = x.to("npu")
            _assert_bf16_reference(layer.forward_oot(x_npu), reference)
            _assert_bf16_reference(torch_npu.npu_swiglu(x_npu), reference)
            torch.testing.assert_close(x_npu.cpu(), x, rtol=0, atol=0)


@pytest.mark.parametrize("hidden_size", [11008, 12288, 14336])
@torch.inference_mode()
def test_shared_swiglu_graph_latency_vs_native(hidden_size):
    calls_per_graph = 20
    generator = torch.Generator().manual_seed(42)
    with set_current_vllm_config(VllmConfig()):
        layer = AscendSiluAndMul()
        for rows in (1, 17, 128):
            x_cpu = torch.randn((rows, 2 * hidden_size), generator=generator).to(torch.bfloat16)
            x = x_cpu.to("npu")
            gate, up = x_cpu.float().chunk(2, dim=-1)
            reference = F.silu(gate) * up
            operators = {"triton": layer.forward_oot, "native": torch_npu.npu_swiglu}
            graphs = {}
            outputs = {}
            for name, run in operators.items():
                run(x)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    for _ in range(calls_per_graph):
                        outputs[name] = run(x)
                graph.replay()
                _assert_bf16_reference(outputs[name], reference)
                graphs[name] = graph

            samples = {name: [] for name in operators}
            for trial in range(6):
                order = operators if trial % 2 == 0 else reversed(operators)
                for name in order:
                    start = torch.npu.Event(enable_timing=True)
                    end = torch.npu.Event(enable_timing=True)
                    start.record()
                    graphs[name].replay()
                    end.record()
                    end.synchronize()
                    samples[name].append(start.elapsed_time(end) * 1000 / calls_per_graph)
            print(
                f"SwiGLU H={hidden_size} rows={rows} graph us/op "
                f"triton={median(samples['triton']):.3f} native={median(samples['native']):.3f}"
            )


@pytest.mark.parametrize("hidden_size", [4096, 8192])
@torch.inference_mode()
def test_shared_residual_rmsnorm_matches_reference(hidden_size):
    generator = torch.Generator().manual_seed(42)
    weight = torch.randn(hidden_size, generator=generator).to(torch.bfloat16)
    eps = 1e-6
    with set_current_vllm_config(VllmConfig()):
        layer = AscendRMSNorm(hidden_size, eps=eps, dtype=torch.bfloat16).to("npu")
        layer.weight.copy_(weight)
        for rows in (1, 17):
            x = torch.randn(rows, hidden_size, generator=generator).to(torch.bfloat16)
            residual = torch.randn(rows, hidden_size, generator=generator).to(torch.bfloat16)
            summed = x.float() + residual.float()
            reference = F.rms_norm(summed, (hidden_size,), weight.float(), eps)
            x_npu, residual_npu = x.to("npu"), residual.to("npu")
            actual, updated_residual = layer.forward_oot(x_npu, residual_npu)
            _assert_bf16_reference(actual, reference)
            torch.testing.assert_close(updated_residual.cpu(), summed.to(torch.bfloat16), rtol=0, atol=0)
            torch.testing.assert_close(x_npu.cpu(), x, rtol=0, atol=0)
            torch.testing.assert_close(residual_npu.cpu(), residual, rtol=0, atol=0)
