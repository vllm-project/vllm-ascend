# SPDX-License-Identifier: Apache-2.0
"""Exact E4M3FN payload tests against PyTorch's independent CPU conversion."""

import pytest
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.step5.fp8_software import encode_e4m3fn, indexer_store_cast

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A3 or A5",
)


@triton.jit
def _encode_kernel(input_ptr, output_ptr, size, ROUND_TO_BF16: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    values = tl.load(input_ptr + offsets, offsets < size, other=0)
    if ROUND_TO_BF16:
        encoded = indexer_store_cast(values, tl.bfloat16, tl.uint8)
    else:
        encoded = encode_e4m3fn(values)
    tl.store(output_ptr + offsets, encoded, offsets < size)


def _check_encoding(values, *, round_to_bf16=False):
    reference_values = values.to(torch.bfloat16) if round_to_bf16 else values
    reference = reference_values.to(torch.float8_e4m3fn).view(torch.uint8)
    inputs = values.npu()
    output = torch.empty(values.shape, dtype=torch.uint8, device="npu")
    _encode_kernel[(triton.cdiv(values.numel(), 256),)](
        inputs, output, values.numel(), ROUND_TO_BF16=round_to_bf16, BLOCK_SIZE=256
    )
    actual = output.cpu()
    # NaN sign/payload is not part of the contract. All finite encodings,
    # including +0 and -0, must match exactly; overflow must remain NaN.
    # CPU PyTorch versions differ in overflow policy (some saturate even
    # infinity). Define nonsaturating overflow explicitly; retain the
    # independent CPU cast for every finite rounding decision.
    expected_nan = ~torch.isfinite(reference_values) | (reference_values.abs().float() > 464.0)
    actual_nan = (actual & 0x7F) == 0x7F
    torch.testing.assert_close(actual_nan, expected_nan, rtol=0, atol=0)
    torch.testing.assert_close(actual[~expected_nan], reference[~expected_nan], rtol=0, atol=0)


def test_encode_e4m3fn_all_bf16_values():
    # Exhaust the production input domain, including subnormals, exponent
    # transitions, overflow, both zero signs and all BF16 NaN bit patterns.
    values = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    _check_encoding(values)


def test_encode_e4m3fn_fp32_rounding_boundaries():
    # Decode the finite FP8 codebook using PyTorch, then test each midpoint
    # and its adjacent FP32 numbers. This catches tie direction, subnormal
    # promotion and exponent carry without reproducing the encoder's math.
    finite = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    midpoints = (finite[:-1] + finite[1:]) / 2
    # 464 is the halfway point between max finite 448 and the NaN code.
    midpoints = torch.cat((midpoints, torch.tensor([464.0])))
    around = torch.cat(
        (
            torch.nextafter(midpoints, torch.full_like(midpoints, -float("inf"))),
            midpoints,
            torch.nextafter(midpoints, torch.full_like(midpoints, float("inf"))),
            finite,
        )
    )
    special = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), -float("nan")])
    _check_encoding(torch.cat((around, -around, special)))


def test_indexer_store_preserves_bf16_rounding():
    # Each value is just above an E4M3 midpoint but rounds back to the
    # midpoint in BF16. A direct FP32 -> FP8 cast picks the opposite code.
    values = torch.tensor([1.0634765625, -1.0634765625, 2.126953125, -2.126953125])
    direct = values.to(torch.float8_e4m3fn).view(torch.uint8)
    staged = values.to(torch.bfloat16).to(torch.float8_e4m3fn).view(torch.uint8)
    assert torch.all(direct != staged)
    _check_encoding(values, round_to_bf16=True)
