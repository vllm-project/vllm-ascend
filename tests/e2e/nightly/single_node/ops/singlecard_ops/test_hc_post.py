import gc

import cann_ops_transformer  # noqa: F401
import pytest
import torch
import torch_npu

torch_npu.npu.config.allow_internal_format = True


@torch.inference_mode()
@pytest.mark.parametrize(
    ("token_shape", "hidden_size", "dtype"),
    [
        pytest.param((1, 1), 2048, torch.bfloat16, id="single-full-tile"),
        pytest.param((1, 1), 256, torch.float16, id="small-hidden"),
        pytest.param((2, 17), 4096, torch.bfloat16, id="deepseek-v4-flash"),
        pytest.param((1, 3), 4224, torch.float16, id="large-hidden"),
        pytest.param((1, 96), 7168, torch.float16, id="long-sequence"),
        pytest.param((17,), 2048, torch.bfloat16, id="packed-tokens"),
    ],
)
def test_npu_hc_post_matches_ordered_fp32_reference(token_shape, hidden_size, dtype):
    torch.manual_seed(1024)
    heads = 4
    x = torch.randn(*token_shape, hidden_size, dtype=dtype)
    residual = torch.randn(*token_shape, heads, hidden_size, dtype=dtype)
    post = torch.randn(*token_shape, heads, dtype=torch.float32)
    comb = torch.randn(*token_shape, heads, heads, dtype=torch.float32)

    expected = x.float().unsqueeze(-2) * post.float().unsqueeze(-1)
    for head in range(heads):
        expected.add_(residual[..., head, :].float().unsqueeze(-2) * comb[..., head, :].float().unsqueeze(-1))
    expected = expected.to(dtype)

    actual = torch.ops.cann_ops_transformer.mhc_post(residual.npu(), comb.npu(), x.npu(), post.npu()).cpu()
    assert actual.shape == residual.shape
    assert actual.dtype == dtype
    tolerance = 1e-3 if dtype == torch.float16 else 1e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    gc.collect()
    torch.npu.empty_cache()
