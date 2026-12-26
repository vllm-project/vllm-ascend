# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Execute HC Triton address expressions using strict CPU loads."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch


def _load_hc_functions(names, scope, filename="hc.py"):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp" / filename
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
    program: int = 0
    column: int = 0
    rows: int = 1

    def num_programs(self, axis):
        assert axis == 0
        return self.rows

    constexpr = int
    bfloat16 = torch.bfloat16
    float32 = torch.float32
    int64 = torch.int64
    arange = staticmethod(torch.arange)
    static_range = staticmethod(range)
    sum = staticmethod(torch.sum)
    rsqrt = staticmethod(torch.rsqrt)
    sigmoid = staticmethod(torch.sigmoid)
    exp = staticmethod(torch.exp)
    where = staticmethod(torch.where)
    sqrt = staticmethod(torch.sqrt)
    reshape = staticmethod(torch.reshape)
    trans = staticmethod(torch.t)

    def program_id(self, axis):
        return torch.tensor((self.program, self.column)[axis], dtype=torch.int32)

    @staticmethod
    def static_assert(condition):
        assert condition

    @staticmethod
    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=dtype)

    @staticmethod
    def dot(a, b, acc=None):
        # Fail if poisoned padding reaches a matrix multiply, even if its output is masked.
        assert torch.isfinite(b).all()
        product = a.float() @ b.float()
        return product if acc is None else product + acc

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


@pytest.mark.parametrize("hidden", [256, 2048])
def test_hc_prefill_combine_with_and_without_norm(hidden):
    """The standalone update must not read gamma or write a normalization output."""
    tile = CpuTile()
    scope: dict[str, Any] = {"tl": tile}
    _load_hc_functions({"_hc_prefill_combine_kernel"}, scope, "hc_prefill.py")
    combine = scope["_hc_prefill_combine_kernel"]
    weights = torch.tensor([0, 0.5, -1, 2], dtype=torch.bfloat16)
    streams = weights.numel()
    residual = (torch.arange(streams * hidden) % 13 - 6).view(streams, hidden).bfloat16()
    block = (torch.arange(hidden) % 17 - 8).bfloat16() / 8
    gamma = residual.float() / 16
    inputs = tuple(map(Pointer, (residual, block, weights)))
    standalone, combined, normalized = (torch.empty_like(residual) for _ in range(3))
    combine(*inputs, Pointer(standalone), None, None, streams, hidden, 1e-6, WITH_NORM=False)
    combine(
        *inputs,
        Pointer(combined),
        Pointer(gamma),
        Pointer(normalized),
        streams,
        hidden,
        1e-6,
        WITH_NORM=True,
    )
    expected = (residual.float() + weights.float()[:, None] * block.float()).bfloat16()
    inv_rms = torch.rsqrt(expected.float().square().mean(-1, keepdim=True) + 1e-6)
    assert torch.equal(standalone, expected)
    assert torch.equal(combined, expected)
    assert torch.equal(normalized, ((expected.float() * inv_rms) * (1.0 + gamma)).bfloat16())


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("gate_cols", [0, 16], ids=["final_mixer", "decoder"])
def test_hc_prefill_matches_bf16_reference(recompute, gate_cols):
    """Run one full tile and a one-row tail through all three prefill kernels."""
    tile = CpuTile()
    scope: dict[str, Any] = {"tl": tile}
    names = {"_load_norm", "_hc_prefill_combine_kernel", "_hc_down_project_kernel", "_hc_up_mix_kernel"}
    _load_hc_functions(names, scope, "hc_prefill.py")
    rows, streams, hidden, rank = 17, 4, 128, 32
    block_m, block_k, block_n = 16, 32, 32
    width = streams * hidden
    rng = torch.Generator().manual_seed(731)

    def sample(*shape):
        return torch.randint(-31, 32, shape, generator=rng).bfloat16() / 16

    residual, block, weights = sample(rows, width), sample(rows, hidden), sample(rows, streams)
    gamma = sample(width).float() / 8
    down, up = sample(rank + gate_cols, width) / 16, sample(width, rank) / 16
    down[rank + streams :] = torch.nan
    combined, normalized = torch.empty_like(residual), torch.empty_like(residual)
    activated = residual.new_empty((rows, rank))
    injection, mixed = torch.empty_like(weights), torch.empty_like(block)
    tile.rows = rows
    inv = torch.empty((streams, rows), dtype=torch.float32)
    combine_ptrs = (
        *map(Pointer, (residual, block, weights, combined)),
        None if recompute else Pointer(gamma),
        Pointer(inv if recompute else normalized),
    )
    norm_ptrs = (Pointer(combined), Pointer(inv), Pointer(gamma)) if recompute else (Pointer(normalized), None, None)
    down_ptrs = (*norm_ptrs, Pointer(down), Pointer(activated), Pointer(injection) if gate_cols else None)
    up_ptrs = (Pointer(activated), Pointer(up), *norm_ptrs, Pointer(mixed))
    for tile.program in range(rows):
        scope["_hc_prefill_combine_kernel"](*combine_ptrs, streams, hidden, EPS=1e-6, WITH_NORM=True)
    for tile.program in range((rows + block_m - 1) // block_m):
        scope["_hc_down_project_kernel"](*down_ptrs, rows, width, streams, rank, gate_cols, 2.0, block_m, block_k)
        for tile.column in range(hidden // block_n):
            scope["_hc_up_mix_kernel"](*up_ptrs, rows, streams, hidden, rank, block_m, block_n)

    merged = residual.float().view(rows, streams, hidden) + weights.float()[:, :, None] * block.float()[:, None, :]
    rounded = merged.bfloat16().double()
    norm = rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-6)
    x = (norm.flatten(1) * (1 + gamma.double())).bfloat16().double()
    projected = (x @ down[: rank + streams].double().T).bfloat16().double() / streams
    low = torch.nn.functional.silu(projected[:, :rank]).bfloat16()
    gates = (low.double() @ up.double().T).bfloat16().double().sigmoid()
    expected = (x * gates).view(rows, streams, hidden).mean(1).bfloat16()
    assert torch.equal(combined, rounded.flatten(1).bfloat16())
    if recompute:
        reconstructed = (combined.float().view(rows, streams, hidden) * inv.T.unsqueeze(-1)).flatten(1) * (1.0 + gamma)
        assert torch.equal(reconstructed.bfloat16(), x.bfloat16())
    else:
        assert torch.equal(normalized, x.bfloat16())
    assert torch.equal(activated, low)
    if gate_cols:
        assert torch.equal(injection, (2 * projected[:, rank:].sigmoid()).bfloat16())
    assert torch.equal(mixed, expected)


def test_hc_up_mix_scales_before_accumulation():
    """An unscaled FP32 sum can overflow even when the gated mean is finite."""
    scope: dict[str, Any] = {"tl": CpuTile()}
    _load_hc_functions({"_load_norm", "_hc_up_mix_kernel"}, scope, "hc_prefill.py")
    streams, hidden, rank = 4, 16, 16
    activated = torch.zeros((1, rank), dtype=torch.bfloat16)
    up = activated.new_zeros((streams * hidden, rank))
    normalized = activated.new_full((1, streams * hidden), torch.finfo(torch.bfloat16).max)
    mixed = activated.new_empty((1, hidden))
    inputs = (Pointer(activated), Pointer(up), Pointer(normalized), None, None, Pointer(mixed))
    scope["_hc_up_mix_kernel"](*inputs, 1, streams, hidden, rank, 16, hidden)
    # Zero logits give every stream a sigmoid weight of one half.
    assert torch.equal(mixed, normalized[:, :hidden] * 0.5)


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
def test_rowpair_matches_independent_reference(rows, width, channels, pad, has_injection, dtype):
    names = {"_hc_combine_final_row_segment", "_hc_combine_final_rowpair_kernel"}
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
    expected = residual.float().reshape(rows, channels, width) + block.float()[:, None, :] * multiplier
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
@pytest.mark.parametrize("final_injection", [False, True])
def test_final_combine_norm_materializes_residual_first(
    rows, width, channels, pad, has_injection, shared_weight, final_injection
):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/hc.py"
    node = next(
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "_hc_combine_norm_kernel"
    )
    stream_node = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_hc_combine_norm_stream"
    )
    node.decorator_list.clear()
    stream_node.decorator_list.clear()
    tile = CpuTile()
    scope: dict[str, Any] = {"tl": tile, "_HC_INJECTION_SIGMOID_SCALE": 2.0}
    exec(compile(ast.Module(body=[stream_node, node], type_ignores=[]), str(path), "exec"), scope)
    shape = (rows, channels * width)
    rng = torch.Generator().manual_seed(911)
    residual = torch.randn((rows, shape[1] + pad), generator=rng, dtype=torch.bfloat16)[:, : shape[1]]
    block = torch.randn((rows, width + pad), generator=rng, dtype=torch.bfloat16)[:, :width]
    gate = torch.randn((rows, channels + pad), generator=rng, dtype=torch.bfloat16)[:, :channels]
    gate[:, 0] = 0
    weights = torch.randn(width if shared_weight else shape[1], generator=rng, dtype=torch.float32)
    combined = torch.empty(shape, dtype=torch.bfloat16)
    normalized = torch.empty_like(combined)
    for program in range(rows * channels):
        tile.program = program
        scope[node.name](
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
        )
    injection = gate.to(torch.float64) if final_injection else 2 * torch.sigmoid(gate.to(torch.float64) / channels)
    scale = injection.unsqueeze(-1) if has_injection else 1.0
    combined_ref = (
        residual.to(torch.float64).reshape(rows, channels, width) + block.to(torch.float64)[:, None] * scale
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


@pytest.mark.parametrize("streams", [2, 4])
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
    streams, rows, width, channels, pad, has_injection, shared_weight
):
    names = {"_hc_store_segmented_norm", "_hc_combine_final_norm_segmented_kernel"}
    tile = CpuTile()
    scope: dict[str, Any] = {"tl": tile}
    _load_hc_functions(names, scope)
    hidden = width * channels
    rng = torch.Generator().manual_seed(713)
    residual = torch.randn((rows, hidden + pad), generator=rng, dtype=torch.bfloat16)[:, :hidden]
    block = torch.randn((rows, width + pad), generator=rng, dtype=torch.bfloat16)[:, :width]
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
        )
    scale = gate.to(torch.float64).unsqueeze(-1) if has_injection else 1.0
    expected_combined = (
        residual.to(torch.float64).reshape(rows, channels, width) + block.to(torch.float64)[:, None] * scale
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
