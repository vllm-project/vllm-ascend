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


def test_32_row_dynamic_projection_matches_split_rows():
    m, k, n = 32, 1536, 5120
    rng = torch.Generator().manual_seed(17641)
    x = torch.randint(-127, 128, (m, k), dtype=torch.int8, generator=rng).npu()
    weight = nd_to_zn(torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=rng).npu())
    scale = (0.001 + 0.008 * torch.rand(n, generator=rng)).npu()
    pt = (0.002 + 0.04 * torch.rand(m, generator=rng)).npu()

    actual = quant_batch_matmul(x, weight, scale, pertoken_scale=pt).cpu()
    expected = torch.cat(
        [
            quant_batch_matmul(rows, weight, scale, pertoken_scale=row_scales).cpu()
            for rows, row_scales in zip(x.chunk(2), pt.chunk(2))
        ]
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
