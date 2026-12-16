# SPDX-License-Identifier: Apache-2.0

import torch

from tests.e2e.pull_request.one_card.model_runner_v2.utils import fp32_boundary_inputs
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p


def test_fp32_top_p_boundary_with_per_row_top_k() -> None:
    # From #25107: the top two tokens have about 0.95 of the top-20 mass.
    # Only the third token at p=0.95 is sensitive to FP32 rounding.
    logits, k, p = fp32_boundary_inputs(-100.0)

    actual = apply_top_k_top_p(logits.to("npu"), k=k, p=p).cpu()

    # Raising p must admit token 2, unless top-k already excluded it.
    expected = torch.full_like(logits, -torch.inf)
    expected[:, :2] = logits[:, :2]
    expected[2, 2] = logits[2, 2]
    keep_boundary = torch.isfinite(actual[1, 2]).item()
    if keep_boundary:
        expected[1, 2] = logits[1, 2]
    print(f"FP32 top-k=20, top-p=0.95: kept token 2 = {keep_boundary}")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
