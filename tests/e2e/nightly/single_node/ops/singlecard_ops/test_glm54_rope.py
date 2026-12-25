# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch_npu

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm54.loop import interleaved_rope, mrope_axis_map
from vllm_ascend.ops.triton.rope import rope_forward_triton_siso

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950")


def _complex_reference(x, positions, *, half_output):
    # Independent complex-pair rotation, including the model's three-axis map.
    axes = [0, 1, 2] * 8 + [1, 1, 2, 1, 1, 2, 2, 2]
    if positions.ndim == 1:
        positions = positions.repeat(3, 1)
    frequency = 8000000 ** (-torch.arange(0, 64, 2).float() / 64)
    phase = torch.stack([positions[axis] * frequency[i] for i, axis in enumerate(axes)], dim=-1)
    cos, sin = phase.cos()[:, None, :], phase.sin()[:, None, :]
    real, imag = x.float()[..., :64:2], x.float()[..., 1:64:2]
    rotated_real, rotated_imag = real * cos - imag * sin, real * sin + imag * cos
    if half_output:
        return torch.cat((rotated_real, rotated_imag), dim=-1)
    rotated = torch.stack((rotated_real, rotated_imag), dim=-1).flatten(-2)
    return torch.cat((rotated, x.float()[..., 64:]), dim=-1)


@pytest.mark.parametrize("heads", [8, 64])
@pytest.mark.parametrize("multimodal", [False, True])
def test_glm54_rope_consumers_match_complex_reference_and_graph(heads, multimodal):
    torch.manual_seed(54)
    positions_cpu = torch.tensor([0, 1, 127, 512, 6678, 7941, 134999])
    if multimodal:
        positions_cpu = torch.stack((positions_cpu, positions_cpu + 17, positions_cpu + 63))
    positions = positions_cpu.to("npu")
    axes = torch.tensor(mrope_axis_map([8, 12, 12]), device="npu")
    frequency = 8000000 ** (-torch.arange(0, 64, 2, device="npu").float() / 64)
    query_cpu = torch.randn(7, heads, 64, dtype=torch.bfloat16) * 0.2
    kv_cpu = torch.randn(7, 1, 576, dtype=torch.bfloat16) * 0.2
    index_cpu = torch.randn(7, 32, 128, dtype=torch.bfloat16) * 0.2
    query, kv, index = (x.to("npu") for x in (query_cpu, kv_cpu, index_cpu))
    gamma = torch.ones(512, device="npu", dtype=torch.bfloat16)
    key_cache = torch.zeros(1, 128, 1, 512, device="npu", dtype=torch.bfloat16)
    rope_cache = torch.zeros(1, 128, 1, 64, device="npu", dtype=torch.bfloat16)
    slots = torch.arange(7, device="npu", dtype=torch.int64)

    def run():
        cos, sin = interleaved_rope(positions, frequency, axes, query.dtype)
        q = torch_npu.npu_interleave_rope(query.unsqueeze(2), cos, sin).squeeze(2)
        torch_npu.npu_kv_rmsnorm_rope_cache(
            kv.unsqueeze(2), gamma, cos, sin, slots, rope_cache, key_cache, epsilon=1e-5, cache_mode="PA"
        )
        iq = rope_forward_triton_siso(index.clone(), cos, sin, rope_dim=64, is_neox_style=False)
        return q, iq

    def check(outputs):
        q, iq = outputs
        expected_q = _complex_reference(query_cpu, positions_cpu, half_output=True)
        expected_k = _complex_reference(kv_cpu[..., 512:], positions_cpu, half_output=True)
        expected_i = _complex_reference(index_cpu, positions_cpu, half_output=False)
        torch.testing.assert_close(q.cpu().float(), expected_q, rtol=0.02, atol=0.003)
        torch.testing.assert_close(
            rope_cache[:1, :7].reshape(7, 1, 64).cpu().float(), expected_k, rtol=0.02, atol=0.003
        )
        torch.testing.assert_close(iq.cpu().float(), expected_i, rtol=0.02, atol=0.003)

    check(run())
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured = run()
    positions_cpu += 5
    positions.copy_(positions_cpu)
    graph.replay()
    torch.npu.synchronize()
    check(captured)
