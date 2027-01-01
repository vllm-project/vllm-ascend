# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Small-head SISO coverage for default dimensions and existing input modes."""

import pytest
import torch

from vllm_ascend.ops.triton.rope import rope_forward_triton_siso


def _siso_reference(query, cos, sin, rotary_dim, is_neox_style):
    rotated = query[..., :rotary_dim].float()
    if is_neox_style:
        first, second = rotated.chunk(2, dim=-1)
        perpendicular = torch.cat((-second, first), dim=-1)
        cos = cos.repeat(1, 2)
        sin = sin.repeat(1, 2)
    else:
        perpendicular = torch.stack((-rotated[..., 1::2], rotated[..., ::2]), dim=-1).flatten(-2)
        cos = cos.repeat_interleave(2, dim=-1)
        sin = sin.repeat_interleave(2, dim=-1)
    result = rotated * cos.float().unsqueeze(1) + perpendicular * sin.float().unsqueeze(1)
    return torch.cat((result.to(query.dtype), query[..., rotary_dim:]), dim=-1)


def _check_siso_result(query, ref_cos, ref_sin, rotary_dim, is_neox_style, **kwargs):
    expected = _siso_reference(query, ref_cos, ref_sin, rotary_dim, is_neox_style)
    actual_input = query.to("npu:0")
    actual = rope_forward_triton_siso(actual_input, is_neox_style=is_neox_style, **kwargs)
    assert actual.data_ptr() == actual_input.data_ptr()
    actual_cpu = actual.cpu()
    if query.dtype == torch.float32:
        torch.testing.assert_close(actual_cpu, expected, atol=2**-16, rtol=2**-10)
        assert (actual_cpu - expected).abs().max() <= 0.01
    else:
        torch.testing.assert_close(actual_cpu, expected, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(actual_cpu[..., rotary_dim:], query[..., rotary_dim:], atol=0, rtol=0)


@pytest.mark.parametrize("is_neox_style", [True, False])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rotary_dim", [64, 96, 128])
@pytest.mark.parametrize("dimension_arg", ["omitted", "sentinel", "explicit"])
@pytest.mark.parametrize("input_mode", ["separate", "cache"])
@torch.inference_mode()
def test_rope_siso_dimension_modes(is_neox_style, dtype, rotary_dim, input_mode, dimension_arg):
    # Keep the head count small to avoid the separate large-head UB limit.
    generator = torch.Generator(device="cpu").manual_seed(0)
    query = torch.randn(4, 2, 128, generator=generator, dtype=dtype, device="cpu")
    cache = torch.randn(8, 128, generator=generator, dtype=dtype, device="cpu")
    positions = torch.tensor([7, 1, 4, 0], dtype=torch.int64, device="cpu")
    selected = cache.index_select(0, positions)[:, :rotary_dim]
    cos, sin = selected.chunk(2, dim=-1)
    if input_mode == "cache":
        # Slice after transfer so partial rotations exercise the padded row stride.
        kwargs = {"cos_sin_cache": cache.to("npu:0")[:, :rotary_dim], "positions": positions.to("npu:0")}
    else:
        device_cos, device_sin = selected.to("npu:0").chunk(2, dim=-1)
        kwargs = {"cos": device_cos, "sin": device_sin}
    if dimension_arg == "sentinel":
        kwargs["rope_dim"] = -1
    elif dimension_arg == "explicit":
        kwargs["rope_dim"] = rotary_dim
    _check_siso_result(query, cos, sin, rotary_dim, is_neox_style, **kwargs)


@torch.inference_mode()
def test_rope_siso_strided_positions():
    query = torch.ones(4, 1, 128, dtype=torch.float16, device="cpu")
    angles = torch.arange(8, dtype=torch.float32, device="cpu").unsqueeze(1).expand(-1, 32)
    cache = torch.cat((angles.cos(), angles.sin()), dim=1).to(query.dtype)
    indices = torch.tensor([7, 1, 4, 0, 6, 2, 5, 3], device="cpu")
    cos, sin = cache.index_select(0, indices[::2]).chunk(2, dim=1)
    positions = indices.to("npu:0")[::2]
    assert positions.stride() == (2,)
    _check_siso_result(query, cos, sin, 64, True, cos_sin_cache=cache.to("npu:0"), positions=positions)


@torch.inference_mode()
def test_rope_siso_explicit_dimension_with_wider_tables():
    query = torch.ones(4, 1, 128, dtype=torch.bfloat16, device="cpu")
    angles = torch.arange(4 * 64, dtype=torch.float32, device="cpu").view(4, 64)
    cos, sin = angles.cos().to(query.dtype), angles.sin().to(query.dtype)
    _check_siso_result(query, cos[:, :32], sin[:, :32], 64, True, cos=cos.to("npu:0"), sin=sin.to("npu:0"), rope_dim=64)
