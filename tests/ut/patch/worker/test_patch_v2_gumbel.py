# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark sampling dispatch through the NPU gumbel_sample binding.

The gumbel_sample fan-out used to be installed (and unit-tested) by the
retired patch/worker/patch_triton.py; it is now registered through the
official kernel dispatcher, whose table is covered by
tests/ut/ops/test_triton_kernel_overrides.py.
"""

import importlib
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock, create_autospec

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dspark_speculator

from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample


def test_dspark_sample_logits_is_not_patched():
    # The upstream sampler must stay untouched: tests build a DraftLogitsCache
    # instead of relying on an Ascend compatibility shim for raw tensors.
    assert dspark_speculator.DSparkSpeculator._sample_logits.__globals__ is vars(dspark_speculator)


@pytest.mark.parametrize("probabilistic", [False, True])
def test_dspark_sample_logits_dispatch(monkeypatch, probabilistic):
    speculator = dspark_speculator.DSparkSpeculator.__new__(dspark_speculator.DSparkSpeculator)
    speculator.model = MagicMock()
    speculator.model.map_draft_to_target.side_effect = lambda tokens: tokens + 10
    speculator._d2t_scatter_index = None
    speculator.temperature = torch.tensor([0.5, 1.5])
    speculator.seeds = torch.tensor([3, 7])
    speculator._step_cols = torch.arange(2, dtype=torch.int32)
    # Main supplies the cache object itself instead of separate shard args.
    from vllm.v1.worker.gpu.spec_decode.draft_logits import (  # type: ignore[import-not-found]
        DraftLogitsCache,
    )

    speculator.draft_logits = (  # type: ignore[assignment]
        DraftLogitsCache(2, 2, 3, dtype=torch.float32, fill=0.0, device="cpu") if probabilistic else None
    )
    speculator.use_fp64_gumbel = False

    # This fixture bypasses __init__, so provide defaults used by current main.
    # They are harmless extra instance attributes on the v0.28-compatible lane.
    speculator.acceptance_estimator = None
    speculator.draft_watermarker = None

    logits = torch.tensor([[1.0, 3.0, 2.0], [4.0, 2.0, 1.0]])
    idx_mapping = torch.tensor([1, 0], dtype=torch.int32)
    sample_pos = torch.tensor([8, 12])
    sampled = torch.tensor([2, 1])
    sample = create_autospec(categorical_sample, return_value=sampled)
    monkeypatch.setattr(dspark_speculator, "gumbel_sample", sample)

    result = speculator._sample_logits(
        logits,
        idx_mapping,
        sample_pos,
        step=1,
    )

    if probabilistic:
        assert result is sampled
        sample.assert_called_once()
        args, kwargs = sample.call_args
        assert args[0] is logits
        assert args[1] is idx_mapping
        torch.testing.assert_close(args[4], sample_pos - 1)
        assert kwargs["apply_temperature"] is True
        assert kwargs["is_drafting"] is True
        assert kwargs["logits_cache"] is speculator.draft_logits.values  # type: ignore[attr-defined]
        row_mapping = speculator.draft_logits.row_mapping  # type: ignore[attr-defined]
        assert kwargs["logits_cache_row_mapping"] is row_mapping
        torch.testing.assert_close(
            kwargs["logits_cache_col"],
            speculator._step_cols[1],
        )
        assert kwargs["use_fp64"] is False
    else:
        sample.assert_not_called()
        torch.testing.assert_close(
            result,
            logits.argmax(dim=-1) + 10,
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("with_bias", [False, True])
def test_categorical_sampler_applies_markov_bias_before_cache_and_temperature(monkeypatch, dtype, with_bias):
    module = importlib.import_module("vllm_ascend.ops.triton.sample.categorical_sample")
    logits = torch.tensor([[1.25, -2.5, 4.0], [-3.0, 2.25, 0.5]], dtype=dtype)
    original = logits.clone()
    bias = torch.tensor([[0.01, 2.0, -6.0], [4.0, -0.1, 1.5]], dtype=dtype) if with_bias else None
    cache = torch.empty(2, 2, 3, dtype=dtype)
    sampled = torch.tensor([1, 0])
    kernel = MagicMock(return_value=sampled)
    monkeypatch.setattr(module, "_categorical_sample", kernel)
    result = module.categorical_sample(
        logits,
        torch.tensor([1, 0]),
        torch.tensor([0.5, 1.5]),
        torch.tensor([3, 7]),
        torch.tensor([8, 12]),
        apply_temperature=True,
        is_drafting=True,
        logits_cache=cache,
        bias=bias,
    )
    assert result is sampled
    kernel.assert_called_once()
    passed_logits = kernel.call_args.args[0]
    if bias is None:
        assert passed_logits is logits
    else:
        expected = (original.float() + bias.float()).to(dtype)
        torch.testing.assert_close(passed_logits, expected, rtol=0, atol=0)
        assert passed_logits is not logits
    torch.testing.assert_close(logits, original, rtol=0, atol=0)
    assert kernel.call_args.args[5] is True
    assert kernel.call_args.args[6] is cache
    assert kernel.call_args.kwargs["is_drafting"] is True


@pytest.mark.parametrize("with_row_mapping", [False, True])
def test_categorical_sample_forwards_row_mapping_and_rejects_cache_source(monkeypatch, with_row_mapping):
    module = importlib.import_module("vllm_ascend.ops.triton.sample.categorical_sample")
    logits = torch.randn(2, 8)
    idx_mapping = torch.tensor([0, 3], dtype=torch.int32)
    temperature = torch.ones(4)
    seed = torch.arange(4, dtype=torch.int64)
    pos = torch.tensor([5, 6], dtype=torch.int32)
    cache = torch.zeros(2, 2, 8)
    row_mapping = torch.tensor([0, -1, -1, 1], dtype=torch.int32) if with_row_mapping else None
    sampled = torch.tensor([1, 2], dtype=torch.int64)
    kernel = MagicMock(return_value=sampled)
    monkeypatch.setattr(module, "_categorical_sample", kernel)

    out = module.categorical_sample(
        logits,
        idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=cache,
        logits_cache_col=torch.tensor(1, dtype=torch.int32),
        logits_cache_row_mapping=row_mapping,
    )
    assert out is sampled
    kernel.assert_called_once()
    assert kernel.call_args.kwargs["logits_cache_row_mapping"] is row_mapping

    with pytest.raises(NotImplementedError, match="separate draft-logits cache source"):
        module.categorical_sample(
            logits,
            idx_mapping,
            temperature,
            seed,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache,
            logits_cache_source=logits,
        )


@pytest.mark.parametrize(
    "bad_col,match",
    [
        (torch.tensor([0], dtype=torch.int32), "0D or 1D of length 2"),
        (torch.zeros((2, 1), dtype=torch.int32), "0D or 1D of length 2"),
        (torch.tensor(0.5, dtype=torch.float32), "int32 or int64"),
    ],
)
def test_categorical_sample_validates_cache_col_shape_and_dtype(bad_col, match):
    module = importlib.import_module("vllm_ascend.ops.triton.sample.categorical_sample")
    with pytest.raises(ValueError, match=match):
        module._categorical_sample(
            torch.randn(2, 8),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.ones(2),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            True,
            logits_cache=torch.zeros(2, 2, 8),
            logits_cache_col=bad_col,
        )


@pytest.mark.parametrize(
    "bad_mapping,match",
    [
        (torch.zeros((2, 1), dtype=torch.int32), "must be 1D"),
        (torch.zeros(2, dtype=torch.float32), "int32 or int64"),
        (torch.zeros(1, dtype=torch.int32), "must cover request slots"),
    ],
)
def test_categorical_sample_validates_row_mapping(bad_mapping, match):
    module = importlib.import_module("vllm_ascend.ops.triton.sample.categorical_sample")
    with pytest.raises(ValueError, match=match):
        module._categorical_sample(
            torch.randn(2, 8),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.ones(2),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            True,
            logits_cache=torch.zeros(2, 2, 8),
            logits_cache_row_mapping=bad_mapping,
        )


def test_categorical_sample_rejects_non_contiguous_cache_vocab_dim():
    module = importlib.import_module("vllm_ascend.ops.triton.sample.categorical_sample")
    non_contig_cache = torch.zeros(2, 2, 16)[..., ::2]
    assert non_contig_cache.stride(-1) == 2
    with pytest.raises(ValueError, match="vocabulary dimension must be contiguous"):
        module._categorical_sample(
            torch.randn(2, 8),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.ones(2),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int32),
            True,
            logits_cache=non_contig_cache,
        )


def test_categorical_sample_signature_preserves_pr25613_merge_contract():
    module = importlib.import_module("vllm_ascend.ops.triton.sample.categorical_sample")
    params = list(inspect.signature(module._categorical_sample).parameters.values())
    assert [p.name for p in params[:9]] == [
        "logits",
        "expanded_idx_mapping",
        "temperature",
        "seed",
        "pos",
        "apply_temperature",
        "logits_cache",
        "logits_cache_col",
        "use_fp64",
    ]
    kwonly = {p.name: p.kind for p in params[9:]}
    assert kwonly["is_drafting"] == inspect.Parameter.KEYWORD_ONLY
    assert kwonly["logits_cache_row_mapping"] == inspect.Parameter.KEYWORD_ONLY

    main_params = list(inspect.signature(module._categorical_sample_main).parameters.keys())
    assert "logits_cache_row_mapping" in main_params
    assert "bias" in main_params


def test_categorical_sample_empty_batch_returns_empty_int64(monkeypatch):
    module = importlib.import_module("vllm_ascend.ops.triton.sample.categorical_sample")
    fused = MagicMock()
    prepare = MagicMock()
    monkeypatch.setattr(module, "_fused_sample_kernel", fused)
    monkeypatch.setattr(module, "_categorical_prepare_mass_kernel", prepare)

    out = module._categorical_sample(
        torch.empty((0, 8), dtype=torch.float32),
        torch.empty((0,), dtype=torch.int32),
        torch.ones(2),
        torch.zeros(2, dtype=torch.int64),
        torch.empty((0,), dtype=torch.int32),
        True,
        logits_cache=torch.zeros(2, 2, 8),
        logits_cache_col=torch.empty((0,), dtype=torch.int32),
        logits_cache_row_mapping=torch.tensor([0, -1], dtype=torch.int32),
    )
    assert out.shape == (0,)
    assert out.dtype == torch.int64
    fused.assert_not_called()
    prepare.assert_not_called()


@pytest.mark.parametrize("use_fused", [False, True])
def test_categorical_sample_cache_absent_does_not_bind_col_to_rng(monkeypatch, use_fused):
    module = importlib.import_module("vllm_ascend.ops.triton.sample.categorical_sample")
    monkeypatch.setattr(
        module,
        "triton",
        SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda n: 1 << (n - 1).bit_length()),
    )
    monkeypatch.setattr(module, "_get_vectorcore_num", lambda: 8)
    monkeypatch.setattr(
        module,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _: use_fused),
    )
    fused_kernel = MagicMock()
    prepare_kernel = MagicMock()
    sample_kernel = MagicMock()
    monkeypatch.setattr(module, "_fused_sample_kernel", fused_kernel)
    monkeypatch.setattr(module, "_categorical_prepare_mass_kernel", prepare_kernel)
    monkeypatch.setattr(module, "_categorical_sample_kernel", sample_kernel)

    module._categorical_sample(
        torch.randn(2, 8),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.ones(2),
        torch.zeros(2, dtype=torch.int64),
        torch.zeros(2, dtype=torch.int32),
        True,
        logits_cache=None,
        logits_cache_col=torch.tensor([1, 2], dtype=torch.int32),
        logits_cache_row_mapping=torch.tensor([0, -1], dtype=torch.int32),
    )
    if use_fused:
        launch = fused_kernel.__getitem__.return_value
        launch.assert_called_once()
        # draft_step (arg 10) and logits_cache_row_mapping (arg 11) must be None.
        assert launch.call_args.args[10] is None
        assert launch.call_args.args[11] is None
        assert launch.call_args.kwargs["PER_TOKEN_COL"] is False
    else:
        prepare_launch = prepare_kernel.__getitem__.return_value
        sample_launch = sample_kernel.__getitem__.return_value
        prepare_launch.assert_called_once()
        sample_launch.assert_called_once()
        # _categorical_prepare_mass_kernel: draft_step (arg 12), row_mapping (arg 13).
        assert prepare_launch.call_args.args[12] is None
        assert prepare_launch.call_args.args[13] is None
        assert prepare_launch.call_args.kwargs["PER_TOKEN_COL"] is False
        # _categorical_sample_kernel: draft_step (arg 14).
        assert sample_launch.call_args.args[14] is None
        assert sample_launch.call_args.kwargs["PER_TOKEN_COL"] is False


@pytest.mark.parametrize(
    "row_mapping",
    [None, torch.tensor([0, -1, 1, -1], dtype=torch.int32)],
)
def test_dspark_sample_logits_test_double_preserves_row_mapping(monkeypatch, row_mapping):
    speculator = dspark_speculator.DSparkSpeculator.__new__(dspark_speculator.DSparkSpeculator)
    speculator.model = MagicMock()
    speculator._d2t_scatter_index = None
    speculator.acceptance_estimator = None
    speculator.draft_watermarker = None
    speculator.temperature = torch.tensor([0.5, 1.5, 0.8, 1.2])
    speculator.seeds = torch.tensor([3, 7, 11, 13], dtype=torch.int64)
    speculator._step_cols = torch.arange(2, dtype=torch.int32)
    speculator.use_fp64_gumbel = False
    num_rows = 4 if row_mapping is None else 2
    speculator.draft_logits = SimpleNamespace(
        values=torch.zeros(num_rows, 2, 3),
        row_mapping=row_mapping,
    )

    sampled = torch.tensor([2, 1], dtype=torch.int64)
    sample = create_autospec(categorical_sample, return_value=sampled)
    monkeypatch.setattr(dspark_speculator, "gumbel_sample", sample)

    out = speculator._sample_logits(
        torch.tensor([[1.0, 3.0, 2.0], [4.0, 2.0, 1.0]]),
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([8, 12], dtype=torch.int32),
        step=1,
    )
    assert out is sampled
    sample.assert_called_once()
    assert sample.call_args.kwargs["logits_cache"] is speculator.draft_logits.values
    assert sample.call_args.kwargs["logits_cache_row_mapping"] is row_mapping
