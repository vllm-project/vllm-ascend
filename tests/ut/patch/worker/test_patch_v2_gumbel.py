# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark sampling dispatch through the NPU gumbel_sample binding.

The gumbel_sample fan-out used to be installed (and unit-tested) by the
retired patch/worker/patch_triton.py; it is now registered through the
official kernel dispatcher, whose table is covered by
tests/ut/ops/test_triton_kernel_overrides.py.
"""

import importlib
from unittest.mock import MagicMock, create_autospec

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dspark_speculator

from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample


@pytest.mark.parametrize("reduced", [False, True])
def test_dice_uses_target_stream_before_draft_temperature(monkeypatch, reduced):
    from vllm_ascend.worker.v2.sample import gumbel

    draw = MagicMock(return_value=torch.tensor([1]))
    monkeypatch.setattr(gumbel, "gumbel_sample", draw)
    logits = torch.tensor([[1.25, 1.5, -1.5]], dtype=torch.bfloat16)
    bias = torch.tensor([[0.01, 4.0, 0.0]])
    ids = torch.tensor([3, 9, 7]) if reduced else None
    mapping, temp, seeds, pos = torch.tensor([0]), torch.tensor([0.4]), torch.tensor([7]), torch.tensor([12])
    sampled = gumbel.sample_dice_draft(
        logits, mapping, temp, seeds, pos, use_fp64=False, noise_token_ids=ids, bias=bias
    )
    assert sampled is draw.return_value
    draw.assert_called_once()
    args, kwargs = draw.call_args
    torch.testing.assert_close(args[0], (logits.float() + bias).to(logits.dtype), rtol=0, atol=0)
    assert args[1:] == (mapping, temp, seeds, pos)
    assert kwargs["apply_temperature"] is True
    assert kwargs["is_drafting"] is False
    assert kwargs["noise_token_ids"] is ids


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
