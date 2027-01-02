# SPDX-License-Identifier: Apache-2.0

import torch
import torch_npu

from tests.e2e.pull_request.one_card.model_runner_v2.utils import fp32_boundary_inputs
from vllm_ascend.worker.v2.sample.apply_top_k_top_p import apply_top_k_top_p


def test_fp32_top_p_boundary_with_per_row_top_k() -> None:
    # From #25107: the top two tokens have about 0.95 of the top-20 mass.
    # Only the third token at p=0.95 is sensitive to FP32 rounding.
    logits, k, p = fp32_boundary_inputs(-100.0)

    # Resolve the sensitive ID independently on this CANN version.
    reference = torch_npu.npu_top_k_top_p(logits.npu(), k=k, p=p).cpu()
    actual = apply_top_k_top_p(logits.npu(), k=k, p=p).cpu()

    expected = torch.full_like(logits, -torch.inf)
    expected[:, :2] = logits[:, :2]
    expected[2, 2] = logits[2, 2]
    if torch.isfinite(reference[1, 2]):
        expected[1, 2] = logits[1, 2]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
