# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import _compact_draft_ids, _compact_greedy


@pytest.mark.parametrize("offsets", [[], [1, 2], [0, -1], [0, 3, 0], [0, 8], [[0, 1]]])
def test_fallback_for_unsupported_maps(offsets):
    assert _compact_draft_ids(torch.tensor(offsets), len(offsets), 8) is None


def test_compact_greedy_matches_target_vocab():
    ids = _compact_draft_ids(torch.tensor([0, 2, 5]), 3, 8)
    assert ids is not None
    logits = torch.tensor([[0, 1, 1], [-torch.inf] * 3, [torch.nan, 4, 2], [1, 2, 3]], dtype=torch.bfloat16)
    full = logits.new_full((len(logits), 8), -torch.inf)
    full[:, [0, 3, 7]] = logits
    torch.testing.assert_close(_compact_greedy(logits, ids), greedy_argmax(full))
