# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import fused_add_argmax_to_blk as argmax
from vllm_ascend.ops.triton.spec_decode.xpress_latent_pass import xpress_latent_pass


def test_latent_rejects_mismatched_scratch_on_empty_batch():
    ids = torch.empty(0, 4, dtype=torch.long)
    weight = torch.empty(1, 1)
    scratch = torch.empty(0, 2, 1)  # Three draft slots required.
    mixer = torch.empty(4, 4, 1)
    with pytest.raises(ValueError, match="active block or latent scratch shape"):
        xpress_latent_pass(
            ids, ids.flatten(), torch.empty(0, 4, 1), scratch, weight, weight, mixer, weight, weight, weight
        )


def test_argmax_rejects_undersized_scratch():
    scores = torch.empty(3, 6)
    indices = torch.empty(3, 2, dtype=torch.long)
    block = torch.empty(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="argmax scratch"):
        argmax.fused_add_argmax_to_blk(scores, scores, torch.empty(3, 1), indices, block, block_v=4)
