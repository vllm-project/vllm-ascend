# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.triton.sample import categorical_sample as mod


class _RecordingKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


@pytest.mark.parametrize("with_cache", [False, True])
def test_two_kernel_sampler_only_allocates_mass_and_max_workspaces(monkeypatch, with_cache):
    profile = SimpleNamespace(supports=lambda _: False)
    monkeypatch.setattr(mod, "get_current_hardware_profile", lambda: profile)
    dtype = torch.bfloat16
    monkeypatch.setattr(mod, "_get_vectorcore_num", lambda: 40)
    monkeypatch.setattr(
        mod,
        "triton",
        SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda x: 1 << (x - 1).bit_length()),
    )
    prepare_kernel = _RecordingKernel()
    sample_kernel = _RecordingKernel()
    monkeypatch.setattr(mod, "_categorical_prepare_mass_kernel", prepare_kernel)
    monkeypatch.setattr(mod, "_categorical_sample_kernel", sample_kernel)

    vocab_size = 16384
    logits = torch.zeros((4, vocab_size), dtype=dtype)
    logits_cache = torch.zeros((4, 2, vocab_size), dtype=dtype) if with_cache else None
    out = mod._categorical_sample(
        logits,
        torch.arange(4, dtype=torch.int32),
        torch.full((4,), 0.7, dtype=torch.float32),
        torch.zeros(4, dtype=torch.int64),
        torch.arange(4, dtype=torch.int64),
        apply_temperature=True,
        logits_cache=logits_cache,
    )

    assert out.shape == (4,)
    assert out.dtype == torch.int64
    assert len(prepare_kernel.calls) == 1
    assert len(sample_kernel.calls) == 1
    # Both launches must share the same three FP32 workspaces. The only
    # integer output is the sampled row, with no per-block argmax allocation.
    prepare_args = prepare_kernel.calls[0][1]
    sample_args = sample_kernel.calls[0][1]
    assert sample_args[0] is out
    for i in (0, 2, 4):
        assert prepare_args[i].dtype == torch.float32
        assert sample_args[i + 1] is prepare_args[i]
    assert prepare_args[7] is logits_cache


def test_categorical_sample_validation_and_empty_batch():
    empty = torch.zeros((0, 64), dtype=torch.bfloat16)
    out = mod._categorical_sample(
        empty,
        torch.zeros(0, dtype=torch.int32),
        torch.zeros(0, dtype=torch.float32),
        torch.zeros(0, dtype=torch.int64),
        torch.zeros(0, dtype=torch.int64),
        apply_temperature=False,
    )
    assert out.shape == (0,)
    assert out.dtype == torch.int64

    with pytest.raises(NotImplementedError, match="FP64"):
        mod._categorical_sample(
            torch.zeros((1, 64), dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.float32),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            apply_temperature=False,
            use_fp64=True,
        )

    with pytest.raises(AssertionError, match="narrower"):
        mod._categorical_sample(
            torch.zeros((1, 64), dtype=torch.bfloat16),
            torch.zeros(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.float32),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            apply_temperature=False,
            logits_cache=torch.zeros((1, 1, 32), dtype=torch.bfloat16),
        )
