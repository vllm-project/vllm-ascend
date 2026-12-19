import pytest
import torch
import torch_npu

from vllm_ascend._310p.ops.quant_batch_matmul import quant_batch_matmul
from vllm_ascend.utils import enable_custom_op, nd_to_zn


@pytest.fixture(autouse=True, scope="module")
def enable_qbm():
    # Match the worker's FRACTAL_NZ configuration in the standalone pytest process.
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch.npu.config.allow_internal_format = True
    try:
        enable_custom_op()
        yield
    finally:
        torch.npu.config.allow_internal_format = previous != b"disable"


@pytest.mark.parametrize("m", [1, 17])
def test_pertoken_scale_before_fp16_rounding(m):
    k, n = 5120, 256
    x = torch.full((m, k), 127, dtype=torch.int8)
    weight = torch.full((n, k), 127, dtype=torch.int8)
    weight[1::2].neg_()
    scale = torch.full((n,), 0.001, dtype=torch.float32)
    pt = torch.tensor([0.001, -0.002, 0.0, 0.003], dtype=torch.float32)[torch.arange(m) % 4]

    # The per-channel product exceeds the FP16 limit before the row scale
    # brings it back into range. Include both signs and a zero row.
    acc = x.int() @ weight.int().T
    expected = (acc.float() * scale * pt[:, None]).half()
    assert expected[0, 0].item() == 82.5625
    actual = quant_batch_matmul(x.npu(), nd_to_zn(weight.npu()), scale.npu(), pertoken_scale=pt.npu()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0.001, atol=0)


def test_pertoken_group_cancellation():
    k, n = 1024, 272
    x = torch.full((2, k), 127, dtype=torch.int8)
    weight = torch.full((n, k), 127, dtype=torch.int8)
    weight[:, k // 2 :].neg_()
    scale = torch.tensor([1 / 32, 31 / 1024], dtype=torch.float32)[:, None].repeat(1, n)
    pt = torch.tensor([0.25, -1 / 64], dtype=torch.float32)

    # Each scaled partial overflows FP16. Their difference must remain finite.
    acc = 127 * 127 * (k // 2)
    expected = ((acc * scale[0] - acc * scale[1]) * pt[:, None]).half()
    actual = quant_batch_matmul(x.npu(), nd_to_zn(weight.npu()), scale.npu(), pertoken_scale=pt.npu()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0.001, atol=0)


@pytest.mark.parametrize(
    ("token_shape", "k", "n"),
    [
        ((), 128, 64),
        ((4, 1), 128, 64),
        ((3, 7), 128, 64),
        ((2, 3, 4), 128, 64),
        ((32,), 1536, 5120),
        ((127,), 5120, 1536),
        ((128,), 5120, 1536),
        ((256,), 5120, 1536),
        ((769,), 32, 2576),
    ],
)
def test_dynamic_projection_matches_cpu(token_shape, k, n):
    rng = torch.Generator().manual_seed(17641)
    x = torch.randint(-7, 8, (*token_shape, k), dtype=torch.int8, generator=rng)
    weight = torch.randint(-7, 8, (n, k), dtype=torch.int8, generator=rng)
    scale = torch.randint(-8, 9, (n,), generator=rng).float() / 64
    pt = torch.randint(-8, 9, token_shape, generator=rng).float() / 16

    # Distinct signed columns expose a stale L1 weight when a core advances to
    # its next N stripe. The integer dots and binary-fraction scales are exact in FP32.
    expected = ((x.double() @ weight.double().T).float() * scale * pt[..., None]).half()
    actual = quant_batch_matmul(x.npu(), nd_to_zn(weight.npu()), scale.npu(), pertoken_scale=pt.npu()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("m", "k", "n"),
    [
        (2048, 2560, 16640),  # odd number of column tiles
        (2048, 2560, 18432),  # even number of column tiles
        (257, 2560, 18432),  # tails on M, N and the last MMAD
        (1025, 4096, 4096),  # narrower N, coalesced scales and a short final row tile
        (2048, 2560, 10240),  # coalesced QKV, more K steps than vector stripes
        (1, 4096, 2560),  # single token with multiple column tiles per core
        (1, 2112, 2064),  # single token with partial N and K tiles
        (16, 1536, 2816),  # small K uses the general picker
        (16, 2560, 2816),  # uneven distribution of column tiles
        (128, 4096, 2560),  # short projection partitioned across both axes
        (193, 4096, 2560),  # one row in the last M tile
        (255, 4096, 2560),  # partial final row tile
        (256, 4096, 2560),  # full final row tile
        (448, 4096, 2560),  # partition the output across both grid axes
        (577, 4096, 2560),  # partial final row tile
        (2560, 4096, 2560),  # multiple row tiles per core with a short last tile
        (704, 9216, 2560),  # retain the wider M tile when W would need more passes
    ],
)
def test_dynamic_prefill_alternating_outputs(m, k, n):
    # The last accumulator and output slot must drain before the next row tile.
    rng = torch.Generator().manual_seed(17641)
    basis = torch.randint(-7, 8, (16, k), dtype=torch.int8, generator=rng)
    rows = torch.randint(0, len(basis), (m,), generator=rng)
    weight = torch.randint(-7, 8, (n, k), dtype=torch.int8, generator=rng)
    scale = torch.randint(-8, 9, (n,), generator=rng).float() / 64
    pt = torch.randint(-8, 9, (m,), generator=rng).float() / 16

    actual = quant_batch_matmul(basis[rows].npu(), nd_to_zn(weight.npu()), scale.npu(), pertoken_scale=pt.npu()).cpu()
    # Compute each distinct dot product once and check every output row.
    dots = basis.float() @ weight.float().T
    for start in range(0, m, 128):
        tile = slice(start, start + 128)
        expected = (dots[rows[tile]] * scale * pt[tile, None]).half()
        torch.testing.assert_close(actual[tile], expected, rtol=0, atol=0)


@pytest.mark.parametrize(("x_stride", "scale_stride"), [(1, 1), (2, 1), (1, 2)])
def test_shared_weight_with_strided_inputs(x_stride, scale_stride):
    m, k, n = 13, 96, 80
    rng = torch.Generator().manual_seed(17641)
    storage = torch.randint(-7, 8, (1 + m * k * x_stride,), dtype=torch.int8, generator=rng)
    weight = torch.randint(-7, 8, (n, k), dtype=torch.int8, generator=rng)
    scale_storage = torch.arange(1, n * scale_stride + 1, dtype=torch.float32) / 64
    pt = torch.arange(1, m + 1, dtype=torch.float32) / 16

    # Form the view on device so an implicit CPU-to-NPU copy cannot make it dense.
    x = storage[1::x_stride].view(m, k)
    x_npu = storage.npu()[1::x_stride].view(m, k)
    scale = scale_storage[::scale_stride]
    scale_npu = scale_storage.npu()[::scale_stride]
    expected = ((x.double() @ weight.double().T).float() * scale * pt[:, None]).half()
    actual = quant_batch_matmul(x_npu, nd_to_zn(weight.npu()), scale_npu, pertoken_scale=pt.npu()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
