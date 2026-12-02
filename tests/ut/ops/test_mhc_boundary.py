# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import pytest
import torch

from vllm_ascend.ops.triton import mhc_boundary


class _KernelRecorder:
    def __init__(self) -> None:
        self.launches: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []
        self._grid: tuple[int, ...] = ()

    def __getitem__(self, grid: tuple[int, ...]) -> "_KernelRecorder":
        self._grid = grid
        return self

    def __call__(self, *args: object, **kwargs: object) -> None:
        self.launches.append((self._grid, args, kwargs))


def _inputs(rows: int, hidden_size: int, hc_mult: int = 4, seed: int = 1024):
    generator = torch.Generator().manual_seed(seed)
    comb = torch.rand(rows, hc_mult, hc_mult, dtype=torch.float32, generator=generator)
    return (
        torch.randn(rows, hidden_size, dtype=torch.bfloat16, generator=generator),
        torch.randn(rows, hc_mult, hidden_size, dtype=torch.bfloat16, generator=generator),
        torch.rand(rows, hc_mult, dtype=torch.float32, generator=generator) * 2,
        comb / comb.sum(-2, keepdim=True),
        torch.rand(rows, hc_mult, dtype=torch.float32, generator=generator),
        torch.randn(hidden_size, dtype=torch.bfloat16, generator=generator),
    )


def _unfused(sublayer_out, residual, post, comb, pre_mix, weight, epsilon):
    """The post, collapse and RMSNorm sequence the kernel replaces."""
    updated = (post.unsqueeze(-1) * sublayer_out.float().unsqueeze(-2)).add_(
        (comb.unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(-3)
    )
    updated = updated.to(residual.dtype)
    collapsed = (pre_mix.unsqueeze(-1) * updated.float()).sum(-2).to(sublayer_out.dtype).float()
    reciprocal_rms = torch.rsqrt(collapsed.square().mean(-1, keepdim=True) + epsilon)
    return updated, (collapsed * reciprocal_rms * weight.float()).to(sublayer_out.dtype)


@pytest.mark.parametrize(
    ("hidden_size", "expected"),
    (
        (5120, (2048, 2, 1024)),
        (4096, (2048, 2, 0)),
        (2048, (2048, 1, 0)),
        (8192, (4096, 2, 0)),
        (7168, (2048, 3, 1024)),
        (1464, (1024, 1, 512)),
        (1, (1, 1, 0)),
        (0, None),
        (mhc_boundary.MHC_MAX_HIDDEN_SIZE + 1, None),
    ),
)
def test_part_plan_covers_the_row_exactly(hidden_size: int, expected: tuple[int, int, int] | None) -> None:
    plan = mhc_boundary.plan_mhc_boundary_parts(hidden_size)
    assert plan == expected
    if plan is None:
        return
    part_size, num_full_parts, tail_block = plan
    assert num_full_parts <= mhc_boundary.MHC_MAX_FULL_PARTS
    covered = num_full_parts * part_size
    assert covered <= hidden_size <= covered + tail_block
    assert tail_block in (0, 1) or tail_block & (tail_block - 1) == 0


@pytest.mark.parametrize(
    ("hidden_size", "hc_mult", "dtype", "expected"),
    (
        (5120, 4, torch.bfloat16, True),
        (5120, 2, torch.bfloat16, False),
        (5120, 4, torch.float16, False),
        (16384, 4, torch.bfloat16, False),
    ),
)
def test_fusion_applies_only_to_the_covered_geometry(
    hidden_size: int,
    hc_mult: int,
    dtype: torch.dtype,
    expected: bool,
) -> None:
    assert mhc_boundary.mhc_boundary_fusion_applies(hidden_size, hc_mult, dtype) is expected


@pytest.mark.parametrize(("rows", "hidden_size"), ((1, 5120), (7, 5120), (3, 1464), (2, 2048)))
def test_fallback_matches_the_unfused_sequence(rows: int, hidden_size: int) -> None:
    sublayer_out, residual, post, comb, pre_mix, weight = _inputs(rows, hidden_size)
    updated, normalized = mhc_boundary.mhc_boundary_norm(sublayer_out, residual, post, comb, pre_mix, weight, 1e-6)
    expected_updated, expected_normalized = _unfused(sublayer_out, residual, post, comb, pre_mix, weight, 1e-6)
    assert updated.shape == residual.shape
    assert normalized.shape == sublayer_out.shape
    assert updated.dtype == normalized.dtype == torch.bfloat16
    torch.testing.assert_close(updated, expected_updated, rtol=2**-6, atol=2**-6)
    torch.testing.assert_close(normalized, expected_normalized, rtol=2**-6, atol=2**-6)


def test_npu_dispatch_launches_one_program_per_token(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _KernelRecorder()
    monkeypatch.setattr(mhc_boundary, "_mhc_boundary_norm_kernel", recorder)
    sublayer_out, residual, post, comb, pre_mix, weight = _inputs(17, 5120)

    updated, normalized = mhc_boundary._mhc_boundary_norm(sublayer_out, residual, post, comb, pre_mix, weight, 1e-6)

    assert updated.shape == residual.shape
    assert normalized.shape == sublayer_out.shape
    assert len(recorder.launches) == 1
    grid, _, kwargs = recorder.launches[0]
    assert grid == (17,)
    assert kwargs["HIDDEN_SIZE"] == 5120
    assert kwargs["HC_MULT"] == 4
    assert (kwargs["PART_SIZE"], kwargs["NUM_FULL_PARTS"], kwargs["TAIL_BLOCK"]) == (2048, 2, 1024)
    assert kwargs["enable_fp_fusion"] is False


def test_empty_batch_skips_the_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    recorder = _KernelRecorder()
    monkeypatch.setattr(mhc_boundary, "_mhc_boundary_norm_kernel", recorder)
    sublayer_out, residual, post, comb, pre_mix, weight = _inputs(0, 5120)

    updated, normalized = mhc_boundary._mhc_boundary_norm(sublayer_out, residual, post, comb, pre_mix, weight, 1e-6)

    assert recorder.launches == []
    assert updated.shape == (0, 4, 5120)
    assert normalized.shape == (0, 5120)


@pytest.mark.parametrize("argument", ("sublayer_out", "residual", "post", "comb", "pre_mix", "weight"))
def test_shape_mismatches_are_rejected(argument: str) -> None:
    names = ("sublayer_out", "residual", "post", "comb", "pre_mix", "weight")
    tensors = dict(zip(names, _inputs(3, 2048)))
    tensors[argument] = tensors[argument][..., :-1]
    with pytest.raises(ValueError):
        mhc_boundary.mhc_boundary_norm(*(tensors[name] for name in names), 1e-6)


def test_non_contiguous_inputs_are_rejected() -> None:
    sublayer_out, residual, post, comb, pre_mix, weight = _inputs(3, 2048)
    with pytest.raises(ValueError, match="contiguous"):
        mhc_boundary.mhc_boundary_norm(sublayer_out.t().contiguous().t(), residual, post, comb, pre_mix, weight, 1e-6)


def test_uncovered_hidden_size_is_rejected_by_the_kernel_entry_point() -> None:
    sublayer_out, residual, post, comb, pre_mix, weight = _inputs(2, mhc_boundary.MHC_MAX_HIDDEN_SIZE + 1)
    with pytest.raises(ValueError, match="hidden size"):
        mhc_boundary._mhc_boundary_norm(sublayer_out, residual, post, comb, pre_mix, weight, 1e-6)
