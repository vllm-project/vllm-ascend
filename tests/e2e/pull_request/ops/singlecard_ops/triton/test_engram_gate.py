# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical and replay coverage for post-wkv Engram fusion on Ascend.

TRITON_INTERPRET=1 runs arithmetic coverage on CPU; NPU runs also exercise
the Ascend compiler, device execution and ACL graph replay.
"""

import os
import statistics

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.engram_gate import fused_engram_gate
from vllm_ascend.ops.triton.engram_gate_a3 import fused_engram_gate_a3

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def _inputs(tokens, dim, dtype, strided, device):
    generator = torch.Generator().manual_seed(17)
    step = 2 if strided else 1
    hidden = torch.randn(tokens * step, 4, dim, generator=generator).to(dtype=dtype, device=device)[::step]
    kv = torch.randn(tokens * step, 5 * dim, generator=generator).to(dtype=dtype, device=device)[::step]
    q = torch.randn(4, dim, generator=generator).to(dtype=dtype, device=device)
    k = torch.randn(4, dim, generator=generator).to(dtype=dtype, device=device)
    mask = (torch.arange(tokens * step, device=device) % 3 != 1)[::step]
    # Non-identity orthogonal block makes a wrong-basis gate observable.
    rotation = torch.linalg.qr(torch.randn(32, 32, generator=generator)).Q.to(device)
    return hidden, kv, q, k, mask, rotation


def _inverse_rotate(hidden, rotation, *, bf16: bool = False):
    rot_dtype = torch.bfloat16 if bf16 and hidden.dtype == torch.bfloat16 else torch.float32
    return (hidden.to(rot_dtype).unflatten(-1, (-1, 32)) @ rotation.to(rot_dtype).T).flatten(-2).float()


def _reference(hidden, kv, q, k, mask, original, *, eps: float = 1e-6):
    tokens, branches, dim = hidden.shape
    key, value = kv.split([branches * dim, dim], -1)
    key = key.view(tokens, branches, dim).float()
    rstd = torch.rsqrt(original.square().mean(-1) + eps)
    rstd *= torch.rsqrt(key.square().mean(-1) + eps)
    dot = (original * (q.float() * k.float()) * key).sum(-1) * rstd * dim**-0.5
    magnitude = dot.abs().clamp_min(1e-6).sqrt()
    gate = torch.sigmoid(torch.where(torch.signbit(dot), -magnitude, magnitude))
    gate = gate.masked_fill(~mask.unsqueeze(-1), 0)
    return (hidden.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden.dtype)


@pytest.mark.parametrize(
    "tokens,dim,strided,rotated",
    [
        (1, 96, False, True),
        (132, 5120, False, True),
        (432, 5120, True, True),
        (7, 96, True, False),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_engram_gate_matches_unfused(tokens, dim, strided, rotated, dtype):
    device = "cpu" if INTERPRET else "npu"
    hidden, kv, q, k, mask, rotation = _inputs(tokens, dim, dtype, strided, device)
    original = _inverse_rotate(hidden, rotation, bf16=True) if rotated else hidden.float()
    if rotated:
        actual = fused_engram_gate_a3(hidden, kv, q, k, rotation, mask, 1e-6)
    else:
        actual = fused_engram_gate(hidden, kv, q, k, mask, 1e-6)
    # CPU FP32 reference is independent of the device's reduction implementation.
    expected = _reference(*(x.cpu() for x in (hidden, kv, q, k, mask, original)))
    tolerance = 1e-2 if dtype == torch.bfloat16 else 1e-3
    actual_cpu = actual.cpu()
    torch.testing.assert_close(actual_cpu, expected, rtol=tolerance, atol=tolerance)
    error = (actual_cpu.float() - expected.float()).abs()
    print(
        f"tokens={tokens} dim={dim} dtype={dtype} rotated={rotated} strided={strided}: "
        f"max_abs={error.max().item():.8f} mean_abs={error.mean().item():.8f}"
    )
    torch.testing.assert_close(actual[~mask], hidden[~mask], rtol=0, atol=0)
    if rotated:
        wrong_basis = _reference(hidden, kv, q, k, mask, hidden.float())
        assert (actual[mask].float() - wrong_basis[mask].float()).abs().max() > 0.05


@pytest.mark.parametrize("tokens,dim,strided,eps", [(132, 5120, False, 1e-6), (432, 5120, True, 1e-20)])
@torch.inference_mode()
def test_engram_gate_bf16_rotation_matches_unfused(tokens, dim, strided, eps):
    device = "cpu" if INTERPRET else "npu"
    hidden, kv, q, k, mask, rotation = _inputs(tokens, dim, torch.bfloat16, strided, device)
    actual = fused_engram_gate_a3(hidden, kv, q, k, rotation, mask, eps)
    actual_cpu = actual.cpu()
    hidden_cpu, kv_cpu, q_cpu, k_cpu, mask_cpu = (x.cpu() for x in (hidden, kv, q, k, mask))
    original_bf16 = _inverse_rotate(hidden, rotation, bf16=True)
    expected_bf16 = _reference(hidden_cpu, kv_cpu, q_cpu, k_cpu, mask_cpu, original_bf16.cpu(), eps=eps)
    torch.testing.assert_close(actual_cpu, expected_bf16, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(actual[~mask], hidden[~mask], rtol=0, atol=0)

    # Also measure precision drift relative to the previous FP32 inverse-rotation baseline.
    original_fp32 = _inverse_rotate(hidden, rotation, bf16=False)
    expected_fp32 = _reference(hidden_cpu, kv_cpu, q_cpu, k_cpu, mask_cpu, original_fp32.cpu(), eps=eps)
    error = (actual_cpu.float() - expected_fp32.float()).abs()
    within_tol = (error <= (2**-6) + (2**-6) * expected_fp32.float().abs()).float().mean().item()
    print(
        f"bf16_rotation vs fp32_ref tokens={tokens} dim={dim} strided={strided} eps={eps}: "
        f"max_abs={error.max().item():.8f} mean_abs={error.mean().item():.8f} within_bf16_tol={within_tol:.6f}"
    )
    assert within_tol >= 0.99
    assert error.max().item() <= 1.0


@pytest.mark.skipif(INTERPRET or not is_950(), reason="MXFP8 ACL graph replay requires Ascend 950 (A5)")
@torch.inference_mode()
def test_engram_packed_fetch_masks_dead_heads_and_clears_replayed_padding():
    from vllm_ascend.models.deepseek_v41.engram.edp_buffer import allocate_mxfp8_lookup, stage_mxfp8_lookup

    capacity, heads, width = 4, 2, 64
    out = allocate_mxfp8_lookup(capacity, heads, width, "npu")
    hashes = torch.ones((capacity, heads), dtype=torch.int32, device="npu")
    values = torch.full((capacity, heads * width), 17, dtype=torch.uint8, device="npu")
    scales = torch.full((capacity, heads), 0x7574, dtype=torch.int16, device="npu")

    def stage():
        stage_mxfp8_lookup(values.view(torch.float8_e4m3fn), scales, hashes, out, capacity)

    stage()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        stage()

    for live, value, scale in ((1, 23, 0x7372), (3, 31, 0x7170)):
        ids = torch.ones((capacity, heads), dtype=torch.int32)
        ids[live:] = -1
        ids[live - 1, 0] = -1
        hashes.copy_(ids)
        values.fill_(value)
        scales.fill_(scale)
        graph.replay()

        valid = ids >= 0
        expected = (valid.unsqueeze(-1) * value).expand(capacity, heads, width).to(torch.uint8)
        expected_scales = torch.where(valid, scale, 0x7F7F).to(torch.int16)
        torch.testing.assert_close(out[0].view(torch.uint8).cpu().reshape_as(expected), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            out[1].view(torch.int16).cpu().reshape_as(expected_scales), expected_scales, rtol=0, atol=0
        )


@pytest.mark.skipif(INTERPRET, reason="ACL graphs require NPU execution")
@torch.inference_mode()
def test_engram_gate_replay_reads_updated_inputs():
    hidden, kv, q, k, mask, rotation = _inputs(132, 5120, torch.bfloat16, False, "npu")

    def operation():
        return fused_engram_gate_a3(hidden, kv, q, k, rotation, mask, 1e-6)

    for _ in range(3):
        operation()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = operation()
    for scale in (0.25, -0.5):
        hidden.mul_(scale)
        kv.add_(0.125)
        mask.logical_not_()
        graph.replay()
        original = _inverse_rotate(hidden, rotation, bf16=True)
        expected = _reference(*(x.cpu() for x in (hidden, kv, q, k, mask, original)))
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(INTERPRET, reason="Dispatch coverage requires real NPU tensors")
@pytest.mark.parametrize(
    "hardware,rotated,expected_call",
    [
        ("A3", True, "fused_engram_gate_a3"),
        ("A5", False, "fused_engram_gate"),
        ("A3", False, "engram_gate"),
        ("A5", True, "engram_gate"),
        ("A2", True, "fused_engram_gate_a3"),
        ("A2", False, "engram_gate"),
    ],
)
@torch.inference_mode()
def test_engram_gate_dispatch_preserves_hardware_paths(monkeypatch, hardware, rotated, expected_call):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models.deepseek_v41.engram import layer as layer_module

    hidden, kv, q, k, mask, rotation = _inputs(2, 96, torch.bfloat16, False, "npu")
    layer = object.__new__(layer_module.AscendEngram)
    torch.nn.Module.__init__(layer)
    # Supply an already projected tensor so this test exercises gate dispatch
    # and arithmetic without loading a checkpoint or allocating a GEMM weight.
    layer.wkv = torch.nn.Identity()
    layer.hc_mult, layer.dim, layer.eps = 4, 96, 1e-6
    layer.q_weight = torch.nn.Parameter(q, requires_grad=False)
    layer.k_weight = torch.nn.Parameter(k, requires_grad=False)
    profile = get_hardware_profile(getattr(AscendDeviceType, hardware))
    monkeypatch.setattr(layer_module, "get_current_hardware_profile", lambda: profile)
    calls = []
    for name in ("fused_engram_gate", "fused_engram_gate_a3", "engram_gate"):
        function = getattr(layer_module, name)

        def record_call(*args, _name=name, _function=function, **kwargs):
            calls.append(_name)
            return _function(*args, **kwargs)

        monkeypatch.setattr(layer_module, name, record_call)
    actual = layer(hidden, kv, mask, rotation if rotated else None)
    original = _inverse_rotate(hidden, rotation, bf16=hardware in ("A2", "A3")) if rotated else hidden.float()
    expected = _reference(*(x.cpu() for x in (hidden, kv, q, k, mask, original)))
    assert calls == [expected_call]
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(INTERPRET, reason="Device timing requires NPU execution")
@torch.inference_mode()
def test_engram_gate_profile_shape_latency():
    """Time post-wkv ACL replays so Python launch gaps do not skew decode."""
    hidden, kv, q, k, mask, rotation = _inputs(132, 5120, torch.bfloat16, False, "npu")

    def unfused():
        return _reference(hidden, kv, q, k, mask, _inverse_rotate(hidden, rotation))

    def fused():
        return fused_engram_gate_a3(hidden, kv, q, k, rotation, mask, 1e-6)

    timings = {}
    for name, operation in (
        ("unfused_post_wkv", unfused),
        ("fused_post_wkv", fused),
    ):
        for _ in range(10):
            operation()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            _output = operation()
        for _ in range(10):
            graph.replay()
        samples = []
        for _ in range(5):
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(30):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / 30)
        timings[name] = statistics.median(samples)
        print(f"{name}_acl_replay: median={timings[name]:.3f} us samples={samples}")
    assert timings["fused_post_wkv"] < timings["unfused_post_wkv"]


@pytest.mark.skipif(INTERPRET, reason="Large int64 offset test requires NPU execution")
@pytest.mark.parametrize("rotated", [False, True])
@torch.inference_mode()
def test_engram_gate_int64_token_offsets(rotated):
    """Regression: token * kv_stride_t must not overflow int32 at long-context shapes."""
    # DeepSeek V4.1 shape (dim=5120, branches=4 -> kv_stride_t=25600):
    # token * kv_stride_t crosses 2^31 at token 83,887 (within a 128K prefill).
    tokens, branches, dim = 83900, 4, 5120
    hidden = torch.ones((tokens, branches, dim), dtype=torch.bfloat16, device="npu")
    kv = torch.ones((tokens, (branches + 1) * dim), dtype=torch.bfloat16, device="npu")
    kv[:, branches * dim :] = 4.0
    q = torch.ones((branches, dim), dtype=torch.bfloat16, device="npu")
    k = torch.ones((branches, dim), dtype=torch.bfloat16, device="npu")
    mask = torch.ones((tokens,), dtype=torch.bool, device="npu")
    if rotated:
        rotation = torch.eye(32, dtype=torch.float32, device="npu")
        actual = fused_engram_gate_a3(hidden, kv, q, k, rotation, mask, 1e-6)
    else:
        actual = fused_engram_gate(hidden, kv, q, k, mask, 1e-6)
    # Check tokens immediately before and past the int32 overflow boundary.
    probe = [83885, 83888, 83899]
    expected = _reference(
        hidden[probe].cpu(),
        kv[probe].cpu(),
        q.cpu(),
        k.cpu(),
        mask[probe].cpu(),
        hidden[probe].float().cpu(),
    )
    torch.testing.assert_close(actual[probe].cpu(), expected, rtol=1e-2, atol=1e-2)
