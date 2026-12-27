# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tests.e2e.pull_request.one_card.model_runner_v2.test_small_k_filter import (
    assert_same_bits,
    inputs,
)
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p

pytest_plugins = ("tests.e2e.pull_request.one_card.model_runner_v2.test_small_k_filter",)

_A5_PREFIX_LIMIT = 5120


@pytest.mark.parametrize("with_p", [False, True])
@torch.inference_mode()
def test_wide_a5_prefix_boundary(device_ops, with_p):
    logits, k, p = inputs(8)
    k.copy_(torch.tensor([20, 31, 32, 40, 50, 64, 100, 128], dtype=torch.int32))
    p.copy_(torch.tensor([0.95, 1 / 3, 1.0, 0.04, 0.7, 0.5, 0.9, 0.5], dtype=torch.float32))
    probabilities = p if with_p else None
    for count in (_A5_PREFIX_LIMIT, _A5_PREFIX_LIMIT + 1):
        logits.fill_(-torch.inf)
        logits[:, :count] = 0.0
        original = logits.clone()
        ref = apply_top_k_top_p(original.clone(), k=k, p=probabilities)
        out, _ = device_ops._moon_wide(logits, k, probabilities)
        assert_same_bits(out, ref)
        assert_same_bits(logits, original)
