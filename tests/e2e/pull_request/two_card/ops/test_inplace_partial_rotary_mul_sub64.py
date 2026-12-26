import pytest
import torch

from vllm_ascend.utils import enable_custom_op

enable_custom_op()


def _golden_interleave_partial_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start: int, end: int
) -> torch.Tensor:
    x32 = x.float()
    x_rot = x32[..., start:end]
    x_swap = torch.empty_like(x_rot)
    x_swap[..., 0::2] = x_rot[..., 1::2]
    x_swap[..., 1::2] = x_rot[..., 0::2]
    sin_term = x_swap * sin.float()
    sin_term[..., 0::2] *= -1
    y = x32.clone()
    y[..., start:end] = x_rot * cos.float() + sin_term
    return y


@pytest.mark.parametrize("rope_dim", [16, 32, 48])
@pytest.mark.parametrize(
    "dtype, atol, rtol",
    [
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 8e-3, 8e-3),
        (torch.float32, 1e-5, 1e-5),
    ],
)
def test_inplace_partial_rotary_mul_sub64_rope_dim(rope_dim: int, dtype, atol, rtol):
    torch.manual_seed(0)
    nope_dim = 32
    head_dim = nope_dim + rope_dim

    x = torch.randn(4, 1, 16, head_dim, dtype=dtype)
    base = torch.randn(4, 1, 1, rope_dim, dtype=torch.float32)
    cos = torch.cos(base)
    sin = torch.sin(base)

    out = x.clone().npu()
    torch.ops._C_ascend.inplace_partial_rotary_mul(
        out,
        cos.npu(),
        sin.npu(),
        rotary_mode="interleave",
        partial_slice=[nope_dim, head_dim],
        negate_sin=False,
    )
    ref = _golden_interleave_partial_rope(x, cos, sin, nope_dim, head_dim)
    torch.testing.assert_close(out.cpu(), ref.to(dtype), atol=atol, rtol=rtol)
