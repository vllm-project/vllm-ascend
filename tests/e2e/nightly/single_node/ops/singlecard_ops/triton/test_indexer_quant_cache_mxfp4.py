# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Reference checks for the MXFP4 indexer cache writer (linear slot model).

``write_mxfp4_indexer_cache_linear`` publishes two planes per page: the packed
E2M1 K rows and the per-32 E8M0 scale bytes. The tests below drive it across a
page boundary, with a skipped (``-1``) slot, and compare the whole allocation
against an independent CPU reference that derives every byte from the same
inputs with plain tensor arithmetic (no Triton).
"""

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.quantize_mxfp4_indexer import write_mxfp4_indexer_cache_linear

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.MXFP4_INDEXER),
    reason="A5 MXFP4 indexer cache",
)

WIDTH = 128
GROUP = 32
GROUPS = WIDTH // GROUP
PACKED = WIDTH // 2
MIN_AMAX = 6.0 * 2.0**-126
GUARD = 13


def reference_planes(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive ``(packed_data, e8m0_bytes)`` for ``x[T,128]`` with plain torch ops.

    Mirrors the operator contract: one E8M0 exponent per 32 values covering the
    group maximum, ``ceil(log2(scale))`` as a finite exponent byte, E2M1 codes
    with ties resolved to the lower code, and the sign bit kept for negative
    values that quantize to zero.
    """
    values = x.detach().to("cpu", torch.float32)
    rows = values.shape[0]
    grouped = values.reshape(rows, GROUPS, GROUP)
    amax = grouped.abs().amax(dim=-1)
    scale_float = torch.maximum(amax, torch.tensor(MIN_AMAX, dtype=torch.float32)) / 6.0
    bits = scale_float.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exponent = (exponent + (mantissa != 0).to(torch.int32)).clamp(1, 254)
    scale = (exponent << 23).contiguous().view(torch.float32)

    scaled = grouped / scale.unsqueeze(-1)
    magnitude = scaled.abs().clamp(max=6.0)
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for threshold in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        code += (magnitude > threshold).to(torch.uint8)
    code |= (scaled < 0).to(torch.uint8) << 3

    flat = code.reshape(rows, WIDTH)
    packed = (flat[:, 0::2] & 0x0F) | ((flat[:, 1::2] & 0x0F) << 4)
    return packed.to(torch.uint8), exponent.to(torch.uint8)


def make_cache(pages: int, rows_per_page: int, page_pad: int = 0):
    """One allocation holding both planes per page, with guards and page padding."""
    page_bytes = rows_per_page * (PACKED + GROUPS) + page_pad
    prefix = 32
    backing = torch.full((prefix + pages * page_bytes + 32,), GUARD, dtype=torch.uint8, device="npu")
    data = backing.as_strided(
        (pages, rows_per_page, 1, PACKED),
        (page_bytes, PACKED, PACKED, 1),
        prefix,
    )
    scale = backing.as_strided(
        (pages, rows_per_page, 1, GROUPS),
        (page_bytes, GROUPS, GROUPS, 1),
        prefix + rows_per_page * PACKED,
    )
    return backing, data, scale, prefix, page_bytes


def expected_backing(backing: torch.Tensor, prefix: int, page_bytes: int, pages: int, rows_per_page: int, x, slots):
    expected = backing.cpu().clone()
    data = expected.as_strided((pages, rows_per_page, 1, PACKED), (page_bytes, PACKED, PACKED, 1), prefix)
    scale = expected.as_strided(
        (pages, rows_per_page, 1, GROUPS),
        (page_bytes, GROUPS, GROUPS, 1),
        prefix + rows_per_page * PACKED,
    )
    packed, exponents = reference_planes(x)
    for row, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        page, inner = divmod(slot, rows_per_page)
        data[page, inner, 0] = packed[row]
        scale[page, inner, 0] = exponents[row]
    return expected, packed, exponents


def assert_untouched_rows_still_guarded(data, scale, pages: int, rows_per_page: int, slots, packed, exponents):
    written = {divmod(slot, rows_per_page) for slot in slots.tolist() if slot >= 0}
    for page in range(pages):
        for inner in range(rows_per_page):
            if (page, inner) in written:
                continue
            assert torch.all(data[page, inner] == GUARD), (page, inner)
            assert torch.all(scale[page, inner] == GUARD), (page, inner)


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("page_pad", [0, 64])
@torch.inference_mode()
def test_linear_writer_matches_reference_across_pages_with_skipped_slot(slot_dtype, page_pad):
    pages, rows_per_page = 4, 32
    backing, data, scale, prefix, page_bytes = make_cache(pages, rows_per_page, page_pad)
    # 30/31 cross page 0, 32/33 start page 1, 63/64 cross the page 1 boundary
    # and 127 is the last row of the last page. 62 keeps the second-to-last
    # row of page 1 untouched, and -1 must not write at all.
    slots = torch.tensor([30, 31, 32, 33, 63, 64, 127, -1], dtype=slot_dtype)
    generator = torch.Generator().manual_seed(20261208)
    x = torch.randn(len(slots), WIDTH, generator=generator).bfloat16()
    # Include a zero row, values straddling the E2M1 tie points, and a
    # negative value that quantizes to zero (keeps the sign bit).
    x[0] = 0
    x[1] = torch.linspace(-7.0, 7.0, WIDTH)
    x[2, :GROUP] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.1] * 4)
    order = torch.randperm(len(slots), generator=generator)
    x = x[order].npu()
    slots = slots[order].npu()

    expected, packed, exponents = expected_backing(
        backing, prefix, page_bytes, pages, rows_per_page, x.cpu(), slots.cpu()
    )
    for _ in range(2):
        write_mxfp4_indexer_cache_linear(x, slots, data_cache=data, scale_cache=scale)
        torch.npu.synchronize()
        torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)

    # Compare the planes explicitly as well, so a wrong plane offset cannot be
    # hidden by a matching error in the other plane.
    assert torch.equal(
        data.cpu(),
        expected.as_strided((pages, rows_per_page, 1, PACKED), (page_bytes, PACKED, PACKED, 1), prefix),
    )
    assert torch.equal(
        scale.cpu(),
        expected.as_strided(
            (pages, rows_per_page, 1, GROUPS),
            (page_bytes, GROUPS, GROUPS, 1),
            prefix + rows_per_page * PACKED,
        ),
    )
    assert_untouched_rows_still_guarded(data.cpu(), scale.cpu(), pages, rows_per_page, slots.cpu(), packed, exponents)


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_linear_writer_graph_replay_keeps_reference_bytes(slot_dtype):
    pages, rows_per_page = 4, 32
    backing, data, scale, prefix, page_bytes = make_cache(pages, rows_per_page)
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(6, WIDTH, generator=generator).bfloat16().npu()
    slots = torch.tensor([31, 32, -1, 63, 64, 126], dtype=slot_dtype, device="npu")

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="global"):
        write_mxfp4_indexer_cache_linear(x, slots, data_cache=data, scale_cache=scale)

    # Move every destination across a page boundary and refresh the inputs
    # before the replay; the graph must pick up the new contents.
    next_x = torch.randn(6, WIDTH, generator=generator).bfloat16()
    next_slots = torch.tensor([0, 30, 31, 32, 62, 63], dtype=slot_dtype)
    x.copy_(next_x.npu())
    slots.copy_(next_slots.npu())
    expected, _, _ = expected_backing(backing, prefix, page_bytes, pages, rows_per_page, x.cpu(), next_slots)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0)
