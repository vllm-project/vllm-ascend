import gc

import cann_ops_transformer  # noqa: F401
import pytest
import torch
import torch.nn.functional as F
import torch_npu

torch_npu.npu.config.allow_internal_format = True

HC_MULT = 4
DSV4_FLASH_HIDDEN_SIZE = 4096
HIDDEN_SIZE = DSV4_FLASH_HIDDEN_SIZE
SECOND_HIDDEN_SIZE = 5120
EXTENDED_HIDDEN_SIZE = 7168
MIX_HC = 24
HC_SINKHORN_ITERS = 20
NORM_EPS = 1e-6
HC_EPS = 1e-6
HF32_MANTISSA_BITS = 10
FP32_MANTISSA_BITS = 23
Y_DIFF_THRESHOLD = 4e-3
Y_REQUIRED_PASS_RATE = 0.98
AUX_DIFF_THRESHOLD = 1e-4
AUX_REQUIRED_PASS_RATE = 0.995


@pytest.fixture(scope="module", autouse=True)
def _collect_garbage_after_module():
    yield
    gc.collect()


def _make_hc_pre_inputs(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16):
    torch.manual_seed(1024)
    hidden_size = shape[-1]
    fan_in = HC_MULT * hidden_size
    x = (torch.rand(shape, dtype=torch.float32) * 2).to(dtype)
    hc_fn = (
        torch.rand(
            MIX_HC,
            fan_in,
            dtype=torch.float32,
        )
        / fan_in
    )
    hc_scale = torch.rand(3, dtype=torch.float32) * 2
    hc_base = torch.rand(MIX_HC, dtype=torch.float32) * 2
    return x, hc_fn, hc_scale, hc_base


def _to_hf32(tensor: torch.Tensor) -> torch.Tensor:
    dropped_mantissa_bits = FP32_MANTISSA_BITS - HF32_MANTISSA_BITS
    mantissa_mask = ~((1 << dropped_mantissa_bits) - 1)
    bits = tensor.contiguous().view(torch.int32)
    return (bits & mantissa_mask).view(torch.float32)


def _hc_pre_cpu(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_mix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x_float = x.float()
    x_flat = x_float.flatten(-2)
    inv_rms = torch.rsqrt(x_flat.square().mean(-1, keepdim=True) + NORM_EPS)

    # Match the CANN projection's HF32 rounding.
    mixes = F.linear(_to_hf32(x_flat), _to_hf32(hc_fn)) * inv_rms
    pre, post, comb_frag = mixes.split(
        [HC_MULT, HC_MULT, HC_MULT * HC_MULT],
        dim=-1,
    )
    comb_frag = comb_frag.unflatten(-1, (HC_MULT, HC_MULT))

    pre = torch.sigmoid(pre * hc_scale[0] + hc_base[:HC_MULT]) + HC_EPS
    post = 2 * torch.sigmoid(post * hc_scale[1] + hc_base[HC_MULT : 2 * HC_MULT])
    comb_frag = comb_frag * hc_scale[2] + hc_base[2 * HC_MULT :].view(HC_MULT, HC_MULT)

    comb_frag = comb_frag.softmax(-1) + HC_EPS
    comb_frag = comb_frag / (comb_frag.sum(-2, keepdim=True) + HC_EPS)
    for _ in range(HC_SINKHORN_ITERS - 1):
        comb_frag = comb_frag / (comb_frag.sum(-1, keepdim=True) + HC_EPS)
        comb_frag = comb_frag / (comb_frag.sum(-2, keepdim=True) + HC_EPS)

    mix_for_y = pre_mix.float() if pre_mix is not None else pre
    y = (mix_for_y.unsqueeze(-1) * x_float).sum(dim=-2).to(x.dtype)
    return y, post, comb_frag.flatten(-2), pre


def _assert_close_with_pass_rate(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    diff_threshold: float,
    required_pass_rate: float,
):
    actual = actual.cpu().float()
    expected = expected.cpu().float()
    abs_diff = (actual - expected).abs()
    magnitude = torch.maximum(actual.abs(), expected.abs())
    close = (abs_diff <= diff_threshold) | (
        abs_diff / magnitude.clamp_min(torch.finfo(torch.float32).tiny) <= diff_threshold
    )
    pass_rate = close.float().mean().item()
    max_abs_diff = abs_diff.max().item()
    assert pass_rate >= required_pass_rate, (
        f"pass rate {pass_rate:.2%} is below {required_pass_rate:.2%}; max absolute difference: {max_abs_diff}"
    )


def _compare_hc_pre_with_cpu(shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16):
    x, hc_fn, hc_scale, hc_base = _make_hc_pre_inputs(shape, dtype)
    expected_y, expected_post, expected_comb_frag, _ = _hc_pre_cpu(
        x,
        hc_fn,
        hc_scale,
        hc_base,
    )
    y, post, comb_frag, *_ = torch.ops.cann_ops_transformer.mhc_pre_sinkhorn(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        HC_MULT,
        HC_SINKHORN_ITERS,
        HC_EPS,
        NORM_EPS,
        False,
        None,
    )

    batch_shape = shape[:-2]
    assert y.shape == (*batch_shape, shape[-1])
    assert post.shape == (*batch_shape, HC_MULT)
    assert comb_frag.shape == (*batch_shape, HC_MULT * HC_MULT)
    assert y.dtype == x.dtype
    assert post.dtype == torch.float32
    assert comb_frag.dtype == torch.float32
    _assert_close_with_pass_rate(
        y,
        expected_y,
        diff_threshold=Y_DIFF_THRESHOLD,
        required_pass_rate=Y_REQUIRED_PASS_RATE,
    )
    _assert_close_with_pass_rate(
        post,
        expected_post,
        diff_threshold=AUX_DIFF_THRESHOLD,
        required_pass_rate=AUX_REQUIRED_PASS_RATE,
    )
    _assert_close_with_pass_rate(
        comb_frag,
        expected_comb_frag,
        diff_threshold=AUX_DIFF_THRESHOLD,
        required_pass_rate=AUX_REQUIRED_PASS_RATE,
    )


@torch.inference_mode()
def test_npu_hc_pre_v2_bf16_3d_input():
    _compare_hc_pre_with_cpu((2, HC_MULT, HIDDEN_SIZE))
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_npu_hc_pre_v2_4d_input(dtype):
    _compare_hc_pre_with_cpu((2, 3, HC_MULT, HIDDEN_SIZE), dtype)
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@torch.inference_mode()
def test_npu_hc_pre_v2_bf16_dsv4_flash_hidden_size():
    _compare_hc_pre_with_cpu((4, HC_MULT, DSV4_FLASH_HIDDEN_SIZE))
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@torch.inference_mode()
def test_npu_hc_pre_v2_bf16_extended_hidden_size():
    _compare_hc_pre_with_cpu((2, HC_MULT, EXTENDED_HIDDEN_SIZE))
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@torch.inference_mode()
@pytest.mark.parametrize(
    ("shape", "use_pre_mix"),
    [
        pytest.param((2, HC_MULT, HIDDEN_SIZE), True, id="packed-external"),
        pytest.param((2, HC_MULT, HIDDEN_SIZE), False, id="packed-internal"),
        pytest.param((2, 3, HC_MULT, HIDDEN_SIZE), True, id="batched-external"),
        pytest.param((2, 3, HC_MULT, HIDDEN_SIZE), False, id="batched-internal"),
        pytest.param((33, HC_MULT, HIDDEN_SIZE), True, id="packed-tail-external"),
        pytest.param((65, HC_MULT, 1536), True, id="small-hidden-external"),
        pytest.param((65, HC_MULT, SECOND_HIDDEN_SIZE), False, id="multirow-internal"),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_npu_hc_pre_v3_matches_reference(shape: tuple[int, ...], use_pre_mix: bool, dtype: torch.dtype):
    x, hc_fn, hc_scale, hc_base = _make_hc_pre_inputs(shape, dtype)
    pre_mix = torch.rand(shape[:-1], dtype=torch.float32) if use_pre_mix else None
    expected_y, expected_post, expected_comb_frag, expected_pre = _hc_pre_cpu(x, hc_fn, hc_scale, hc_base, pre_mix)
    y, post, comb_frag, pre, *_ = torch.ops.cann_ops_transformer.mhc_pre_sinkhorn(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        HC_MULT,
        HC_SINKHORN_ITERS,
        HC_EPS,
        NORM_EPS,
        not use_pre_mix,
        pre_mix.npu() if use_pre_mix else None,
    )
    batch_shape = shape[:-2]
    assert y.shape == (*batch_shape, shape[-1])
    assert post.shape == (*batch_shape, HC_MULT)
    assert comb_frag.shape == (*batch_shape, HC_MULT * HC_MULT)
    assert pre.shape == (*batch_shape, HC_MULT)
    assert y.dtype == x.dtype
    assert post.dtype == torch.float32
    assert comb_frag.dtype == torch.float32
    assert pre.dtype == torch.float32
    for actual, expected, diff_threshold, required_pass_rate in (
        (y, expected_y, Y_DIFF_THRESHOLD, Y_REQUIRED_PASS_RATE),
        (post, expected_post, AUX_DIFF_THRESHOLD, AUX_REQUIRED_PASS_RATE),
        (comb_frag, expected_comb_frag, AUX_DIFF_THRESHOLD, AUX_REQUIRED_PASS_RATE),
        (pre, expected_pre, AUX_DIFF_THRESHOLD, AUX_REQUIRED_PASS_RATE),
    ):
        _assert_close_with_pass_rate(
            actual,
            expected,
            diff_threshold=diff_threshold,
            required_pass_rate=required_pass_rate,
        )
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@torch.inference_mode()
@pytest.mark.parametrize(
    ("hidden_size", "iters", "error"),
    [(1464, HC_SINKHORN_ITERS, "multiple of 128"), (512, 1, r"numIters must be in range \[20\]")],
)
def test_npu_hc_pre_rejects_unsupported_cann_inputs(hidden_size, iters, error):
    inputs = [tensor.npu() for tensor in _make_hc_pre_inputs((2, HC_MULT, hidden_size))]
    try:
        with pytest.raises(RuntimeError, match=error):
            torch.ops.cann_ops_transformer.mhc_pre_sinkhorn(*inputs, HC_MULT, iters, HC_EPS, NORM_EPS, False, None)
    finally:
        torch.npu.empty_cache()


# ---------------------------------------------------------------------------
# Row-position invariance (issue #19357 regression)
# ---------------------------------------------------------------------------
#
# These invariance cases run on every SOC that schedules this directory. CANN
# MhcPreSinkhornV2 currently accepts 20 Sinkhorn iterations, so all cases use
# the supported value while still crossing batch and tiling boundaries.

# Covers short and long token batches and tile edges.
ROW_POSITION_TOKEN_COUNTS = (1, 3, 8, 16, 32, 33, 65, 128, 129)
HC_BASE_KINDS = ("zeros", "normal", "small")
# Representative points for the hc_base sweep; the 5120 case covers a second hidden size.
HC_BASE_SWEEP_CASES = (
    (1, DSV4_FLASH_HIDDEN_SIZE),
    (32, DSV4_FLASH_HIDDEN_SIZE),
    (33, DSV4_FLASH_HIDDEN_SIZE),
    (33, SECOND_HIDDEN_SIZE),
    (129, DSV4_FLASH_HIDDEN_SIZE),
)
# Include smaller hidden sizes alongside the model-sized dimensions.
SMALL_HIDDEN_SIZE_SWEEP = (512, 1024, 2048)
# Exercise multi-row batches.
SMALL_HIDDEN_TOKEN_SWEEP = (65, 128)


def _make_hc_base(kind: str) -> torch.Tensor:
    """Build one of the three hc_base regimes: all zeros, normal, or small random."""
    torch.manual_seed(1024)
    if kind == "zeros":
        return torch.zeros(MIX_HC, dtype=torch.float32)
    if kind == "small":
        return 0.001 * torch.randn(MIX_HC, dtype=torch.float32)
    assert kind == "normal"
    return torch.randn(MIX_HC, dtype=torch.float32)


def _make_identical_row_inputs(
    num_tokens: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inputs whose every token row is identical and whose GEMM contribution is zero.

    ``hc_fn`` and ``hc_scale`` are all zeros so ``comb`` depends only on ``hc_base``
    and the Sinkhorn normalization, while every token row of ``x``/``pre_mix`` is a
    broadcast of the same row. The kernel then has no legitimate reason to
    produce row-position-dependent outputs.
    """
    torch.manual_seed(1024)
    x_row = torch.randn(HC_MULT, hidden_size, dtype=torch.float32).to(torch.bfloat16)
    x = x_row.unsqueeze(0).expand(num_tokens, HC_MULT, hidden_size).contiguous()
    hc_fn = torch.zeros(MIX_HC, HC_MULT * hidden_size, dtype=torch.float32)
    hc_scale = torch.zeros(3, dtype=torch.float32)
    pre_mix_row = torch.rand(HC_MULT, dtype=torch.float32)
    pre_mix = pre_mix_row.unsqueeze(0).expand(num_tokens, HC_MULT).contiguous()
    return x, hc_fn, hc_scale, pre_mix


def _make_identical_row_inputs_random_hc_fn(
    num_tokens: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Identical token rows with nonzero projection weights and zero projection scale."""
    torch.manual_seed(1024)
    x_row = torch.randn(HC_MULT, hidden_size, dtype=torch.float32).to(torch.bfloat16)
    x = x_row.unsqueeze(0).expand(num_tokens, HC_MULT, hidden_size).contiguous()
    fan_in = HC_MULT * hidden_size
    bound = fan_in**-0.5
    hc_fn = torch.empty(MIX_HC, fan_in, dtype=torch.float32).uniform_(-bound, bound)
    hc_scale = torch.zeros(3, dtype=torch.float32)
    pre_mix_row = torch.rand(HC_MULT, dtype=torch.float32)
    pre_mix = pre_mix_row.unsqueeze(0).expand(num_tokens, HC_MULT).contiguous()
    return x, hc_fn, hc_scale, pre_mix


def _assert_rows_bitwise_identical(name: str, tensor: torch.Tensor) -> None:
    """Assert every row of ``tensor`` is bitwise equal to its first row."""
    first_row = tensor[0:1].expand_as(tensor)
    if torch.equal(tensor, first_row):
        return
    mismatched_elements = (tensor != first_row).sum().item()
    max_abs_diff = (tensor.float() - first_row.float()).abs().max().item()
    raise AssertionError(
        f"{name} differs across token positions within one npu_hc_pre call "
        f"(row-position invariance violated, issue #19357): "
        f"{mismatched_elements} mismatched elements, max abs diff {max_abs_diff:.3e}, "
        f"shape {tuple(tensor.shape)}"
    )


def _check_v3_row_position_invariance(
    num_tokens: int,
    hidden_size: int,
    hc_base: torch.Tensor,
) -> None:
    x, hc_fn, hc_scale, pre_mix = _make_identical_row_inputs(num_tokens, hidden_size)
    y, post, comb, pre, *_ = torch.ops.cann_ops_transformer.mhc_pre_sinkhorn(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        HC_MULT,
        HC_SINKHORN_ITERS,
        HC_EPS,
        NORM_EPS,
        False,
        pre_mix.npu(),
    )
    assert y.shape == (num_tokens, hidden_size)
    assert post.shape == (num_tokens, HC_MULT)
    assert comb.shape == (num_tokens, HC_MULT * HC_MULT)
    assert pre.shape == (num_tokens, HC_MULT)
    _assert_rows_bitwise_identical("comb", comb)
    _assert_rows_bitwise_identical("post", post)
    _assert_rows_bitwise_identical("pre", pre)


def _check_v2_row_position_invariance(
    num_tokens: int,
    hidden_size: int,
    hc_base: torch.Tensor,
) -> None:
    x, hc_fn, hc_scale, _ = _make_identical_row_inputs(num_tokens, hidden_size)
    y, post, comb, *_ = torch.ops.cann_ops_transformer.mhc_pre_sinkhorn(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        HC_MULT,
        HC_SINKHORN_ITERS,
        HC_EPS,
        NORM_EPS,
        False,
        None,
    )
    assert y.shape == (num_tokens, hidden_size)
    assert post.shape == (num_tokens, HC_MULT)
    assert comb.shape == (num_tokens, HC_MULT * HC_MULT)
    _assert_rows_bitwise_identical("comb", comb)
    _assert_rows_bitwise_identical("post", post)


@torch.inference_mode()
@pytest.mark.parametrize("num_tokens", ROW_POSITION_TOKEN_COUNTS)
def test_npu_hc_pre_v3_row_position_invariance(num_tokens: int) -> None:
    """Identical token rows must give bitwise identical outputs, for any row position."""
    _check_v3_row_position_invariance(
        num_tokens,
        DSV4_FLASH_HIDDEN_SIZE,
        _make_hc_base("normal"),
    )
    torch.npu.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize("hidden_size", SMALL_HIDDEN_SIZE_SWEEP)
@pytest.mark.parametrize("num_tokens", SMALL_HIDDEN_TOKEN_SWEEP)
def test_npu_hc_pre_v3_row_position_invariance_small_hidden(num_tokens: int, hidden_size: int) -> None:
    """The residual mixing matrix is row-invariant for small hidden sizes."""
    x, hc_fn, hc_scale, pre_mix = _make_identical_row_inputs_random_hc_fn(num_tokens, hidden_size)
    hc_base = _make_hc_base("normal")
    _, _, comb, *_ = torch.ops.cann_ops_transformer.mhc_pre_sinkhorn(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        HC_MULT,
        HC_SINKHORN_ITERS,
        HC_EPS,
        NORM_EPS,
        False,
        pre_mix.npu(),
    )
    _assert_rows_bitwise_identical("comb", comb)
    torch.npu.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize(
    ("num_tokens", "hidden_size"),
    HC_BASE_SWEEP_CASES,
)
@pytest.mark.parametrize("hc_base_kind", HC_BASE_KINDS)
def test_npu_hc_pre_v3_row_position_invariance_hc_base_sweep(
    num_tokens: int,
    hidden_size: int,
    hc_base_kind: str,
) -> None:
    """Row-position invariance must hold for zeros, normal, and small hc_base regimes."""
    _check_v3_row_position_invariance(
        num_tokens,
        hidden_size,
        _make_hc_base(hc_base_kind),
    )
    torch.npu.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize("num_tokens", ROW_POSITION_TOKEN_COUNTS)
def test_npu_hc_pre_v2_row_position_invariance(num_tokens: int) -> None:
    """Identical token rows produce identical mixing weights without premix."""
    _check_v2_row_position_invariance(
        num_tokens,
        DSV4_FLASH_HIDDEN_SIZE,
        _make_hc_base("normal"),
    )
    torch.npu.empty_cache()
