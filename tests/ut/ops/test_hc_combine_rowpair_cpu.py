# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Execute the row-pair Triton address expressions using strict CPU loads."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


def _load_hc_functions(names, scope):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/hc.py"
    functions = [
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in functions} == names
    for node in functions:
        node.decorator_list.clear()
    exec(compile(ast.Module(body=list[ast.stmt](functions), type_ignores=[]), str(path), "exec"), scope)


class Pointer:
    def __init__(self, tensor, offset=0):
        self.tensor = tensor
        self.offset = offset
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)

    def __add__(self, offset):
        return Pointer(self.tensor, self.offset + offset)

    def storage(self):
        length = self.tensor.untyped_storage().nbytes() // self.tensor.element_size()
        return self.tensor.as_strided((length,), (1,), storage_offset=0)


class CpuTile:
    program: int | tuple[int, int, int] = 0
    constexpr = int
    float32 = torch.float32
    int64 = torch.int64
    arange = staticmethod(torch.arange)
    static_range = staticmethod(range)
    sum = staticmethod(torch.sum)
    rsqrt = staticmethod(torch.rsqrt)
    sigmoid = staticmethod(torch.sigmoid)
    where = staticmethod(torch.where)

    def program_id(self, axis):
        if isinstance(self.program, tuple):
            return torch.tensor(self.program[axis], dtype=torch.int32)
        assert axis == 0
        return torch.tensor(self.program, dtype=torch.int32)

    @staticmethod
    def load(ptr, mask=True, other=0):
        index = torch.as_tensor(ptr.offset + ptr.tensor.storage_offset())
        active = torch.as_tensor(mask).expand_as(index)
        storage = ptr.storage()
        assert ((index[active] >= 0) & (index[active] < storage.numel())).all()
        return torch.where(active, storage[torch.where(active, index, 0)], other)

    @staticmethod
    def store(ptr, values, mask=True):
        index = ptr.offset + ptr.tensor.storage_offset()
        mask = torch.as_tensor(mask).expand_as(index)
        storage = ptr.storage()
        assert ((index[mask] >= 0) & (index[mask] < storage.numel())).all()
        storage[index[mask]] = values[mask].to(ptr.tensor.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_delayed_add_masks_both_inputs_and_rounds_before_injection(dtype):
    tile = CpuTile()
    scope: dict[str, Any] = {"tl": tile}
    _load_hc_functions({"_hc_combine_final_kernel", "_hc_add_routed"}, scope)
    rng = torch.Generator().manual_seed(27951)
    residual = torch.randn((4, 26), generator=rng, dtype=dtype)
    shared = torch.randn((3, 13), generator=rng, dtype=dtype)
    routed = torch.randn((3, 17), generator=rng, dtype=dtype)[:, :13]
    injection = torch.randn((4, 2), generator=rng, dtype=dtype)
    output = torch.empty_like(residual)
    for row in range(4):
        for stream in range(2):
            for block in range(2):
                tile.program = (row, stream, block)
                scope["_hc_combine_final_kernel"](
                    Pointer(residual),
                    Pointer(shared),
                    Pointer(injection),
                    Pointer(output),
                    residual.stride(0),
                    shared.stride(0),
                    injection.stride(0),
                    output.stride(0),
                    3,
                    13,
                    2,
                    True,
                    8,
                    routed_ptr=Pointer(routed),
                    stride_routed_row=routed.stride(0),
                )
    expected = residual.float().view(4, 2, 13)
    expected[:3] += (shared + routed).float()[:, None] * injection[:3].float()[:, :, None]
    torch.testing.assert_close(output, expected.flatten(1).to(dtype), atol=0, rtol=0)


@pytest.mark.parametrize(
    "rows,width,channels,pad,has_injection",
    [
        (1, 2560, 4, 0, True),
        (32, 2560, 4, 0, False),
        (5, 769, 3, 19, True),
        (3, 256, 5, 7, False),
        (1, 1, 1, 0, True),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("delayed", [False, True])
def test_rowpair_matches_independent_reference(rows, width, channels, pad, has_injection, dtype, delayed):
    names = {"_hc_add_routed", "_hc_combine_final_row_segment", "_hc_combine_final_rowpair_kernel"}
    tile = CpuTile()
    scope: dict[str, Any] = {"tl": tile}
    _load_hc_functions(names, scope)

    rng = torch.Generator().manual_seed(724)
    hidden = channels * width
    residual = torch.randn((rows, hidden + 2 * pad), generator=rng, dtype=dtype)[:, pad : pad + hidden]
    block = torch.randn((rows, width + 2 * pad), generator=rng, dtype=dtype)[:, pad : pad + width]
    gates = torch.randn((rows, channels + 2 * pad), generator=rng, dtype=dtype)[:, pad : pad + channels]
    if has_injection:
        gates[:, 0] = 0
    backing = torch.full((rows, hidden + 2 * pad), float("nan"), dtype=dtype)
    output = backing[:, pad : pad + hidden]
    multiplier = gates.float()[:, :, None] if has_injection else 1.0
    routed = torch.randn((rows, width), generator=rng, dtype=dtype) if delayed else None
    update = block + routed if routed is not None else block
    expected = residual.float().reshape(rows, channels, width) + update.float()[:, None, :] * multiplier
    expected = expected.reshape(rows, hidden).to(dtype)

    full = 1 << (width.bit_length() - 1)
    remainder = width - full
    tail = 1 << ((remainder - 1).bit_length()) if remainder else 0
    for program in range((rows + 1) // 2):
        tile.program = program
        scope["_hc_combine_final_rowpair_kernel"](
            Pointer(residual),
            Pointer(block),
            Pointer(gates if has_injection else residual),
            Pointer(output),
            rows,
            residual.stride(0),
            block.stride(0),
            gates.stride(0),
            output.stride(0),
            width,
            channels,
            has_injection,
            full,
            tail,
            routed_ptr=Pointer(routed) if routed is not None else None,
            stride_routed_row=routed.stride(0) if routed is not None else 0,
        )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert torch.isnan(backing[:, :pad]).all()
    assert torch.isnan(backing[:, pad + hidden :]).all()


@pytest.mark.parametrize(
    "rows,width,channels,pad,has_injection,shared_weight",
    [
        (1, 2560, 4, 0, True, True),
        (112, 2560, 4, 0, False, False),
        (3, 769, 5, 17, True, False),
        (5, 127, 3, 7, False, True),
    ],
)
@pytest.mark.parametrize("final_injection,delayed", [(False, False), (True, False), (True, True)])
def test_final_combine_norm_materializes_residual_first(
    rows, width, channels, pad, has_injection, shared_weight, final_injection, delayed
):
    tile = CpuTile()
    scope: dict[str, Any] = {"tl": tile, "_HC_INJECTION_SIGMOID_SCALE": 2.0}
    _load_hc_functions({"_hc_add_routed", "_hc_combine_norm_stream", "_hc_combine_norm_kernel"}, scope)
    shape = (rows, channels * width)
    rng = torch.Generator().manual_seed(911)
    residual = torch.randn((rows, shape[1] + pad), generator=rng, dtype=torch.bfloat16)[:, : shape[1]]
    block = torch.randn((rows, width + pad), generator=rng, dtype=torch.bfloat16)[:, :width]
    routed = torch.randn((rows, width + 3), generator=rng, dtype=block.dtype)[:, :width] if delayed else None
    update = block + routed if routed is not None else block
    gate = torch.randn((rows, channels + pad), generator=rng, dtype=torch.bfloat16)[:, :channels]
    gate[:, 0] = 0
    weights = torch.randn(width if shared_weight else shape[1], generator=rng, dtype=torch.float32)
    combined = torch.empty(shape, dtype=torch.bfloat16)
    normalized = torch.empty_like(combined)
    for program in range(rows * channels):
        tile.program = program
        scope["_hc_combine_norm_kernel"](
            Pointer(residual),
            Pointer(block),
            Pointer(gate),
            Pointer(weights),
            Pointer(combined),
            Pointer(normalized),
            residual.stride(0),
            block.stride(0),
            gate.stride(0),
            combined.stride(0),
            normalized.stride(0),
            width,
            channels,
            has_injection,
            shared_weight,
            1 << ((width - 1).bit_length()),
            1e-6,
            STREAMS_PER_PROGRAM=1,
            WIDE_OFFSETS=False,
            FINAL_INJECTION=final_injection,
            routed_ptr=Pointer(routed) if routed is not None else None,
            stride_routed_row=routed.stride(0) if routed is not None else 0,
        )
    injection = gate.to(torch.float64) if final_injection else 2 * torch.sigmoid(gate.to(torch.float64) / channels)
    scale = injection.unsqueeze(-1) if has_injection else 1.0
    combined_ref = (
        residual.to(torch.float64).reshape(rows, channels, width) + update.to(torch.float64)[:, None] * scale
    ).to(torch.bfloat16)
    row = combined_ref.to(torch.float64)
    norm_ref = row * torch.rsqrt(row.square().mean(dim=-1, keepdim=True) + 1e-6)
    norm_ref *= 1 + weights.to(torch.float64).reshape(1, 1 if shared_weight else channels, width)
    torch.testing.assert_close(
        combined.reshape_as(combined_ref),
        combined_ref,
        atol=0 if final_injection else 2e-3,
        rtol=0 if final_injection else 0.016,
    )
    torch.testing.assert_close(normalized, norm_ref.reshape(shape).to(torch.bfloat16), atol=1e-6, rtol=8e-3)


@pytest.mark.parametrize("streams,delayed", [(2, False), (4, False), (2, True)])
@pytest.mark.parametrize(
    "rows,width,channels,pad,has_injection,shared_weight",
    [
        (1, 2560, 4, 0, True, True),
        (8, 2560, 4, 0, True, False),
        (14, 2560, 4, 0, False, False),
        (32, 2560, 4, 0, True, True),
        (112, 2560, 4, 0, True, False),
        (3, 769, 5, 17, True, False),
        (5, 128, 3, 7, False, True),
    ],
)
def test_segmented_norm_reuses_block_and_preserves_reference(
    streams, delayed, rows, width, channels, pad, has_injection, shared_weight
):
    names = {"_hc_add_routed", "_hc_store_segmented_norm", "_hc_combine_final_norm_segmented_kernel"}
    tile = CpuTile()
    scope: dict[str, Any] = {"tl": tile}
    _load_hc_functions(names, scope)
    hidden = width * channels
    rng = torch.Generator().manual_seed(713)
    residual = torch.randn((rows, hidden + pad), generator=rng, dtype=torch.bfloat16)[:, :hidden]
    block = torch.randn((rows, width + pad), generator=rng, dtype=torch.bfloat16)[:, :width]
    routed = torch.randn((rows, width + 3), generator=rng, dtype=block.dtype)[:, :width] if delayed else None
    update = block + routed if routed is not None else block
    gate = torch.randn((rows, channels + pad), generator=rng, dtype=torch.bfloat16)[:, :channels]
    weights = torch.randn(width if shared_weight else hidden, generator=rng, dtype=torch.float32)
    combined_backing = torch.full((rows, hidden + pad), float("nan"), dtype=torch.bfloat16)
    normalized_backing = torch.full_like(combined_backing, float("nan"))
    combined = combined_backing[:, :hidden]
    normalized = normalized_backing[:, :hidden]
    full = 1 << (width.bit_length() - 1)
    remainder = width - full
    tail = 1 << (remainder - 1).bit_length() if remainder else 0
    stream_blocks = (channels + streams - 1) // streams
    for program in range(rows * stream_blocks):
        tile.program = program
        scope["_hc_combine_final_norm_segmented_kernel"](
            Pointer(residual),
            Pointer(block),
            Pointer(gate),
            Pointer(weights),
            Pointer(combined),
            Pointer(normalized),
            residual.stride(0),
            block.stride(0),
            gate.stride(0),
            combined.stride(0),
            normalized.stride(0),
            width,
            channels,
            has_injection,
            shared_weight,
            full,
            tail,
            streams,
            stream_blocks,
            1e-6,
            WIDE_OFFSETS=False,
            routed_ptr=Pointer(routed) if routed is not None else None,
            stride_routed_row=routed.stride(0) if routed is not None else 0,
        )
    scale = gate.to(torch.float64).unsqueeze(-1) if has_injection else 1.0
    expected_combined = (
        residual.to(torch.float64).reshape(rows, channels, width) + update.to(torch.float64)[:, None] * scale
    ).to(torch.bfloat16)
    row = expected_combined.to(torch.float64)
    expected_normalized = row * torch.rsqrt(row.square().mean(dim=-1, keepdim=True) + 1e-6)
    expected_normalized *= 1 + weights.to(torch.float64).reshape(1, 1 if shared_weight else channels, width)
    assert torch.equal(combined.reshape_as(expected_combined).view(torch.int16), expected_combined.view(torch.int16))
    torch.testing.assert_close(
        normalized, expected_normalized.reshape_as(normalized).to(torch.bfloat16), atol=1e-6, rtol=8e-3
    )
    assert torch.isnan(combined_backing[:, hidden:]).all()
    assert torch.isnan(normalized_backing[:, hidden:]).all()


@pytest.mark.parametrize(
    "rows,strides", [(209718, (10240, 2560, 4, 10240)), (18, (2**28, 2**28 + 1, 2**28 + 2, 2**28 + 3))]
)
def test_rowpair_large_offsets_are_widened_before_multiplication(rows, strides):
    """Evaluate the real address expression without allocating a huge tensor."""
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/hc.py"
    node = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == "_hc_combine_final_rowpair_kernel"
    )
    node.decorator_list.clear()
    tile = CpuTile()
    tile.program = rows // 2 - 1
    addresses = []
    scope: dict[str, Any] = {"tl": tile, "_hc_combine_final_row_segment": lambda *args: addresses.append(args[:4])}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    scope["_hc_combine_final_rowpair_kernel"](0, 0, 0, 0, rows, *strides, 2560, 4, True, 2048, 0)
    assert len(addresses) == 2
    for lane, values in enumerate(addresses):
        row = tile.program * 2 + lane
        assert [int(value) for value in values] == [row * stride for stride in strides]
        assert all(value.dtype == torch.int64 for value in values)
    assert int(addresses[-1][0]) > 2**31 - 1


def test_segmented_norm_widens_row_before_block_load(monkeypatch):
    tile = CpuTile()
    tile.program = 8
    scope: dict[str, Any] = {"tl": tile}
    _load_hc_functions({"_hc_combine_final_norm_segmented_kernel"}, scope)

    class FirstLoad(Exception):
        pass

    def check_address(ptr):
        assert ptr[0].item() == 2**31
        raise FirstLoad

    monkeypatch.setattr(tile, "load", check_address)
    # Stop before dereferencing any pointer. Row 8 crosses int32 at the block stride.
    pointers = (0,) * 6
    strides = (10240, 2**28, 4, 10240, 10240)
    with pytest.raises(FirstLoad):
        scope["_hc_combine_final_norm_segmented_kernel"](
            *pointers, *strides, 2560, 4, True, False, 2048, 512, 4, 1, 1e-6, WIDE_OFFSETS=True
        )
