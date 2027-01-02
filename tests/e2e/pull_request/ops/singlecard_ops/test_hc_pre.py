import gc

import pytest
import torch
import torch.nn.functional as F
import torch_npu
from vllm.model_executor.kernels.mhc.torch import mhc_pre_torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import A5DeviceAdaptor, MhcPostCombInputs
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

# The A5 hardware profile does not enable RUNTIME_CUSTOM_OPS, so enable_custom_op()
# is a no-op there. Bootstrap the custom-op environment and import the extension
# explicitly (same pattern as test_scatter_nd_update_sk.py and
# test_add_rms_norm_bias.py) so running this file standalone also registers
# torch.ops._C_ascend on every SOC that schedules this directory.
bootstrap_custom_op_env()
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401, E402

torch_npu.npu.config.allow_internal_format = True
enable_custom_op()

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
A3_ONLY = pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3, reason="Exercises the optimized A3 HC pre kernel"
)


@pytest.fixture(scope="module", autouse=True)
def _collect_garbage_after_module():
    yield
    gc.collect()


def _make_hc_pre_inputs(shape: tuple[int, ...]):
    torch.manual_seed(1024)
    hidden_size = shape[-1]
    fan_in = HC_MULT * hidden_size
    x = (torch.rand(shape, dtype=torch.float32) * 2).to(torch.bfloat16)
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

    # HcPre performs this matmul in HF32 round-toward-zero mode.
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
    return y, post, comb_frag, pre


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


def _compare_hc_pre_with_cpu(shape: tuple[int, ...]):
    x, hc_fn, hc_scale, hc_base = _make_hc_pre_inputs(shape)
    expected_y, expected_post, expected_comb_frag, _ = _hc_pre_cpu(
        x,
        hc_fn,
        hc_scale,
        hc_base,
    )
    y, post, comb_frag = torch.ops._C_ascend.npu_hc_pre_v2(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        HC_MULT,
        HC_SINKHORN_ITERS,
        NORM_EPS,
        HC_EPS,
    )

    batch_shape = shape[:-2]
    assert y.shape == (*batch_shape, shape[-1])
    assert post.shape == (*batch_shape, HC_MULT)
    assert comb_frag.shape == (*batch_shape, HC_MULT, HC_MULT)
    assert y.dtype == torch.bfloat16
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
def test_npu_hc_pre_v2_bf16_4d_input():
    _compare_hc_pre_with_cpu((1, 2, HC_MULT, HIDDEN_SIZE))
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
        pytest.param((2, HC_MULT, HIDDEN_SIZE), True, id="external-pre-mix"),
        pytest.param((65, HC_MULT, 1464), True, id="unaligned-bf16-row", marks=A3_ONLY),
        pytest.param((65, HC_MULT, SECOND_HIDDEN_SIZE), False, id="internal-pre-mix", marks=A3_ONLY),
    ],
)
def test_npu_hc_pre_v3_matches_reference(shape: tuple[int, ...], use_pre_mix: bool):
    x, hc_fn, hc_scale, hc_base = _make_hc_pre_inputs(shape)
    pre_mix = torch.rand(shape[:-1], dtype=torch.float32) if use_pre_mix else None
    expected_y, expected_post, expected_comb_frag, expected_pre = _hc_pre_cpu(x, hc_fn, hc_scale, hc_base, pre_mix)
    y, post, comb_frag, pre = torch.ops._C_ascend.npu_hc_pre_v3(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        pre_mix.npu() if pre_mix is not None else None,
        hc_mult=HC_MULT,
        hc_sinkhorn_iters=HC_SINKHORN_ITERS,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
    )
    assert y.shape == (shape[0], shape[-1])
    assert post.shape == (shape[0], HC_MULT)
    assert comb_frag.shape == (shape[0], HC_MULT, HC_MULT)
    assert pre.shape == (shape[0], HC_MULT)
    assert y.dtype == torch.bfloat16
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


# ---------------------------------------------------------------------------
# Row-position invariance (issue #19357 regression)
# ---------------------------------------------------------------------------
#
# These invariance cases run on every SOC that schedules this directory (A2/A3
# and A5). The epsilon defect fixed above lives in the non-arch35 kernel; on
# A5 the same row-invariance contract is checked against the separate arch35
# implementation, which registers the same operators.
#
# The Sinkhorn column normalization of npu_hc_pre_v3/v2 added hc_eps to the
# column denominators over hc_mult elements while the column sums live in an
# hc_mult_align-strided aligned layout, so token rows in the tail of a tile
# missed the epsilon contribution. The visible symptom: within a single kernel
# call, identical inputs at different token positions produced different comb
# values -- a deterministic ~5e-7 difference that the pass-rate checks above
# (1e-4 threshold) cannot catch. The tests below instead zero out the GEMM
# contribution (hc_fn/hc_scale all zeros), make every token row of x/pre_mix
# identical, and assert bitwise (torch.equal) equality of every output row
# with row 0.

# Crosses SMALL_BS_THRESHOLD (bs <= 32 hits the ProcessOriginal copy) and tile edges.
ROW_POSITION_CASES = [
    # Compare the shortest and longest iteration counts on both sides of each boundary.
    (num_tokens, hc_sinkhorn_iters)
    for num_tokens in (32, 33, 128, 129)
    for hc_sinkhorn_iters in (1, 20)
] + [
    (1, 1),
    (1, 20),
    (3, 2),
    (8, 4),
    (16, 1),
    (16, 20),
    (65, 2),
    (65, 4),
]
HC_BASE_KINDS = ("zeros", "normal", "small")
# Representative points for the hc_base sweep; the 5120 case covers a second hidden size.
HC_BASE_SWEEP_CASES = (
    (1, 1, DSV4_FLASH_HIDDEN_SIZE),
    (32, 2, DSV4_FLASH_HIDDEN_SIZE),
    (33, HC_SINKHORN_ITERS, DSV4_FLASH_HIDDEN_SIZE),
    (33, HC_SINKHORN_ITERS, SECOND_HIDDEN_SIZE),
    (129, 4, DSV4_FLASH_HIDDEN_SIZE),
)
# hidden <= 2048 makes the premix tiling pick rowFactor >= 2, where the
# eps-coverage bug can manifest; 4096/5120 always pick rowFactor == 1.
SMALL_HIDDEN_SIZE_SWEEP = (512, 1024, 2048)
# Multi-row-per-core batches (rowFactor >= 2). 129 is excluded: at (129, 2048)
# both kernels emit NaN rows (independent artifact).
SMALL_HIDDEN_TOKEN_SWEEP = (65, 128)
CPU_REFERENCE_NUM_TOKENS = 33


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
    """Identical token rows with a random (non-zero) ``hc_fn``.

    A zero ``hc_fn`` makes small-hidden shapes emit NaN rows (``rsqrt(0) * 0``),
    so this variant uses a normal random ``hc_fn`` instead. Every token row of
    ``x`` is still a broadcast of the same row, so the per-row GEMM contribution
    is row-identical and ``comb`` has no legitimate reason to vary by row
    position on a fixed kernel.
    """
    torch.manual_seed(1024)
    x_row = torch.randn(HC_MULT, hidden_size, dtype=torch.float32).to(torch.bfloat16)
    x = x_row.unsqueeze(0).expand(num_tokens, HC_MULT, hidden_size).contiguous()
    hc_fn = torch.randn(MIX_HC, HC_MULT * hidden_size, dtype=torch.float32)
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
    hc_sinkhorn_iters: int,
    hc_base: torch.Tensor,
) -> None:
    x, hc_fn, hc_scale, pre_mix = _make_identical_row_inputs(num_tokens, hidden_size)
    y, post, comb, pre = torch.ops._C_ascend.npu_hc_pre_v3(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        pre_mix.npu(),
        hc_mult=HC_MULT,
        hc_sinkhorn_iters=hc_sinkhorn_iters,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
    )
    assert y.shape == (num_tokens, hidden_size)
    assert post.shape == (num_tokens, HC_MULT)
    assert comb.shape == (num_tokens, HC_MULT, HC_MULT)
    assert pre.shape == (num_tokens, HC_MULT)
    _assert_rows_bitwise_identical("comb", comb)
    _assert_rows_bitwise_identical("post", post)
    _assert_rows_bitwise_identical("pre", pre)


def _check_v2_row_position_invariance(
    num_tokens: int,
    hidden_size: int,
    hc_sinkhorn_iters: int,
    hc_base: torch.Tensor,
) -> None:
    x, hc_fn, hc_scale, _ = _make_identical_row_inputs(num_tokens, hidden_size)
    y, post, comb = torch.ops._C_ascend.npu_hc_pre_v2(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        HC_MULT,
        hc_sinkhorn_iters,
        NORM_EPS,
        HC_EPS,
    )
    assert y.shape == (num_tokens, hidden_size)
    assert post.shape == (num_tokens, HC_MULT)
    assert comb.shape == (num_tokens, HC_MULT, HC_MULT)
    _assert_rows_bitwise_identical("comb", comb)
    _assert_rows_bitwise_identical("post", post)


@torch.inference_mode()
@pytest.mark.parametrize("num_tokens,hc_sinkhorn_iters", ROW_POSITION_CASES)
def test_npu_hc_pre_v3_row_position_invariance(num_tokens: int, hc_sinkhorn_iters: int) -> None:
    """Identical token rows must give bitwise identical outputs, for any row position."""
    _check_v3_row_position_invariance(
        num_tokens,
        DSV4_FLASH_HIDDEN_SIZE,
        hc_sinkhorn_iters,
        _make_hc_base("normal"),
    )
    torch.npu.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize("hidden_size", SMALL_HIDDEN_SIZE_SWEEP)
@pytest.mark.parametrize("num_tokens", SMALL_HIDDEN_TOKEN_SWEEP)
def test_npu_hc_pre_v3_row_position_invariance_small_hidden(num_tokens: int, hidden_size: int) -> None:
    """Small-hidden shapes where premix rowFactor >= 2: comb must stay row-invariant.

    This is the discriminating case for the eps-coverage fix: on the unfixed
    kernel the column-eps Adds only covers curRowFactor * hcMult elements of the
    hcMultAlign-strided reduce buffer, so comb picks up row-position-dependent
    eps differences (~1e-6, fp32-visible). Only comb is asserted: ``pre`` has a
    separate multi-row-batch defect (both kernels, see ProcessPrePostBatch from
    #18293) and ``post`` can hit NaN rows at (129, 2048); neither is this fix.
    """
    x, hc_fn, hc_scale, pre_mix = _make_identical_row_inputs_random_hc_fn(num_tokens, hidden_size)
    hc_base = _make_hc_base("normal")
    _, _, comb, _ = torch.ops._C_ascend.npu_hc_pre_v3(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        pre_mix.npu(),
        hc_mult=HC_MULT,
        hc_sinkhorn_iters=HC_SINKHORN_ITERS,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
    )
    _assert_rows_bitwise_identical("comb", comb)
    torch.npu.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize(
    ("num_tokens", "hc_sinkhorn_iters", "hidden_size"),
    HC_BASE_SWEEP_CASES,
)
@pytest.mark.parametrize("hc_base_kind", HC_BASE_KINDS)
def test_npu_hc_pre_v3_row_position_invariance_hc_base_sweep(
    num_tokens: int,
    hc_sinkhorn_iters: int,
    hidden_size: int,
    hc_base_kind: str,
) -> None:
    """Row-position invariance must hold for zeros, normal, and small hc_base regimes."""
    _check_v3_row_position_invariance(
        num_tokens,
        hidden_size,
        hc_sinkhorn_iters,
        _make_hc_base(hc_base_kind),
    )
    torch.npu.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize("num_tokens,hc_sinkhorn_iters", ROW_POSITION_CASES)
def test_npu_hc_pre_v2_row_position_invariance(num_tokens: int, hc_sinkhorn_iters: int) -> None:
    """v2 (no pre_mix) must also be row-position invariant.

    num_tokens <= 32 hits the ProcessOriginal copy; larger token counts hit the
    tiled copies. Both must treat identical rows identically.
    """
    _check_v2_row_position_invariance(
        num_tokens,
        DSV4_FLASH_HIDDEN_SIZE,
        hc_sinkhorn_iters,
        _make_hc_base("normal"),
    )
    torch.npu.empty_cache()


@torch.inference_mode()
def test_npu_hc_pre_v3_matches_cpu_reference() -> None:
    """The fixed operator must still match the CPU reference at a tail shape.

    Token count 33 with 20 Sinkhorn iterations sits just above the
    SMALL_BS_THRESHOLD tiling boundary, exercising the tiled copy that the
    epsilon fix touched.
    """
    torch.manual_seed(1024)
    hidden_size = DSV4_FLASH_HIDDEN_SIZE
    fan_in = HC_MULT * hidden_size
    x = (torch.rand(CPU_REFERENCE_NUM_TOKENS, HC_MULT, hidden_size) * 2).to(torch.bfloat16)
    hc_fn = torch.rand(MIX_HC, fan_in, dtype=torch.float32) / fan_in
    hc_scale = torch.rand(3, dtype=torch.float32) * 2
    hc_base = torch.rand(MIX_HC, dtype=torch.float32) * 2
    pre_mix = torch.rand(CPU_REFERENCE_NUM_TOKENS, HC_MULT, dtype=torch.float32)

    expected_y, expected_post, expected_comb, expected_pre = _hc_pre_cpu(
        x,
        hc_fn,
        hc_scale,
        hc_base,
        pre_mix,
    )
    y, post, comb, pre = torch.ops._C_ascend.npu_hc_pre_v3(
        x.npu(),
        hc_fn.npu(),
        hc_scale.npu(),
        hc_base.npu(),
        pre_mix.npu(),
        hc_mult=HC_MULT,
        hc_sinkhorn_iters=HC_SINKHORN_ITERS,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
    )

    assert y.shape == (CPU_REFERENCE_NUM_TOKENS, hidden_size)
    assert post.shape == (CPU_REFERENCE_NUM_TOKENS, HC_MULT)
    assert comb.shape == (CPU_REFERENCE_NUM_TOKENS, HC_MULT, HC_MULT)
    assert pre.shape == (CPU_REFERENCE_NUM_TOKENS, HC_MULT)
    assert y.dtype == torch.bfloat16
    assert post.dtype == torch.float32
    assert comb.dtype == torch.float32
    assert pre.dtype == torch.float32
    for actual, expected, diff_threshold, required_pass_rate in (
        (y, expected_y, Y_DIFF_THRESHOLD, Y_REQUIRED_PASS_RATE),
        (post, expected_post, AUX_DIFF_THRESHOLD, AUX_REQUIRED_PASS_RATE),
        (comb, expected_comb, AUX_DIFF_THRESHOLD, AUX_REQUIRED_PASS_RATE),
        (pre, expected_pre, AUX_DIFF_THRESHOLD, AUX_REQUIRED_PASS_RATE),
    ):
        _assert_close_with_pass_rate(
            actual,
            expected,
            diff_threshold=diff_threshold,
            required_pass_rate=required_pass_rate,
        )
    torch.npu.empty_cache()


def test_glm_hc_pre_zero_iterations_keeps_initial_normalization():
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.n, layer.mhc_sinkhorn_iterations = HC_MULT, 0
    layer.rms_norm_eps, layer.hc_eps, layer.mhc_post_mult_value = NORM_EPS, HC_EPS, 2.0
    inputs = _make_hc_pre_inputs((4, HC_MULT, HIDDEN_SIZE))
    _, expected, _ = mhc_pre_torch(*inputs, NORM_EPS, HC_EPS, HC_EPS, 2.0, 0)
    _, comb, _ = layer.hc_pre(*(value.npu() for value in inputs))
    torch.testing.assert_close(comb.cpu(), expected, atol=AUX_DIFF_THRESHOLD, rtol=0)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="CANN MegaMhc requires A5")
@torch.inference_mode()
def test_post_comb_mhc_graph_replays_after_norm_reload():
    adapter = A5DeviceAdaptor
    device = torch.device("npu", torch.npu.current_device())
    reason = adapter.cann_megamhc_fallback_reason(
        hc_mult=HC_MULT,
        hidden_size=HIDDEN_SIZE,
        iterations=HC_SINKHORN_ITERS,
        norm_eps=NORM_EPS,
        hc_eps=HC_EPS,
        dtype=torch.bfloat16,
        device=device,
    )
    if reason:
        pytest.skip(reason)

    def unexpected_split(*args, **kwargs):
        pytest.fail("eligible post/comb inputs must use the fused path")

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        residual, fn, scale, base = (value.npu() for value in _make_hc_pre_inputs((4, HC_MULT, HIDDEN_SIZE)))
        x = residual[:, 0].contiguous()
        post = torch.ones(4, HC_MULT, 1, device=device, dtype=torch.float32)
        comb = torch.eye(HC_MULT, device=device, dtype=torch.float32).repeat(4, 1, 1)
        mixes = MhcPostCombInputs(post, comb, HC_MULT, 2.0, True)
        norm = torch.nn.Module()
        norm.weight = torch.nn.Parameter(torch.ones(HIDDEN_SIZE, dtype=x.dtype, device=device))
        norm.variance_epsilon = NORM_EPS
        adapter.prepare_mhc_norm(norm)

        def run():
            outputs, _, _ = adapter.megamhc(
                x,
                residual,
                mixes,
                fn,
                scale,
                base,
                norm,
                NORM_EPS,
                HC_EPS,
                HC_SINKHORN_ITERS,
                hc_post=unexpected_split,
                hc_pre=unexpected_split,
            )
            return outputs[1]

        before = run()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            captured = run()
        norm.weight.fill_(0.5)
        adapter.prepare_mhc_norm(norm)
        graph.replay()
        torch.testing.assert_close(captured.cpu(), run().cpu(), atol=0, rtol=0)
        assert not torch.equal(before.cpu(), captured.cpu())
