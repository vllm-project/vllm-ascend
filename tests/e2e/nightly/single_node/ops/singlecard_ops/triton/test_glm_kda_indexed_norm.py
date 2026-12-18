# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.kda.kda import rms_norm_gated


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("packed_gate", [False, True])
@pytest.mark.parametrize(
    "tokens,heads,batches,selection",
    [
        (1, 4, 0, "repeat"),
        (7, 4, 1, "repeat"),
        (64, 4, 1, "reverse"),
        (65, 4, 1, "repeat"),
        (192, 4, 0, "reverse"),
        (193, 4, 1, "repeat"),
        (4096, 4, 1, "pcp"),
        (7, 4, 1, "empty"),
        (7, 4, 2, "repeat"),
    ],
)
def test_glm_kda_indexed_norm(dtype, index_dtype, packed_gate, tokens, heads, batches, selection):
    """Check token-only reordering, packed BFG strides and the batched fallback."""
    torch.manual_seed(1024)
    dim = 128  # GLM KDA head dimension; cover all three multirow tile buckets.
    shape = (tokens, heads, dim) if batches == 0 else (batches, tokens, heads, dim)
    x_cpu = torch.randn(shape, device="cpu").to(dtype)
    gate_cpu = torch.randn(shape, device="cpu").to(dtype)
    weight_cpu = torch.randn(dim, device="cpu").to(dtype)
    x, gate, weight = (t.to("npu") for t in (x_cpu, gate_cpu, weight_cpu))
    if packed_gate:
        packed_shape = (*shape[:-3], tokens, heads + 2 * heads * dim)
        packed = torch.full(packed_shape, torch.nan, dtype=dtype, device="npu")
        gate = packed[..., heads + heads * dim :].view(shape)
        gate.copy_(gate_cpu)
    if selection == "empty":
        order = []
    elif selection == "pcp":
        # Select one PCP shard from the gathered prefill output.
        order = list(range(tokens - 1, -1, -8))
    elif selection == "reverse":
        order = list(range(tokens - 1, -1, -1))
    else:
        order = [-tokens, -1, 0, tokens // 2, 0]
    # A non-contiguous persistent index view must also preserve the caller's data.
    indices = torch.tensor(order, dtype=index_dtype, device="npu").repeat_interleave(2)[::2]
    before = [t.clone() for t in (x, gate, weight, indices)]
    actual = rms_norm_gated(x, gate, weight, None, "sigmoid", token_indices=indices)
    torch.npu.synchronize()

    ref = x_cpu.float() * torch.rsqrt(x_cpu.float().square().mean(-1, keepdim=True) + 1e-6)
    ref = ref * weight_cpu.float() * gate_cpu.float().sigmoid()
    expected = ref[..., order, :, :]
    result = actual.cpu().float()
    assert result.shape == expected.shape
    assert actual.dtype == dtype
    if expected.numel():
        # Unified mixed-error and absolute-error limits, against an FP32 reference.
        tolerance = 2**-9 if dtype == torch.float16 else 2**-6
        absolute_limit = 0.1 if dtype == torch.float16 else 1.0
        error = (result - expected).abs()
        assert torch.isfinite(result).all()
        assert (error <= tolerance + tolerance * expected.abs()).float().mean().item() >= 0.99
        assert error.max().item() <= absolute_limit
    for tensor, saved in zip((x, gate, weight, indices), before):
        torch.testing.assert_close(tensor, saved, rtol=0, atol=0)
