# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import fused_add_argmax_to_blk as argmax
from vllm_ascend.ops.triton.spec_decode.xpress_latent_pass import xpress_latent_pass


@pytest.mark.parametrize(("block", "slots"), [(4, 3), (1, 0), (5, 4), (4, 2)])
def test_empty_latent_checks_shapes_before_returning(block, slots):
    ids = torch.empty(0, block, dtype=torch.long)
    weight = torch.empty(1, 1)
    args = (
        ids,
        ids.flatten(),
        torch.empty(0, block, 1),
        torch.empty(0, slots, 1),
        weight,
        weight,
        torch.empty(4, 4, 1),
        weight,
        weight,
        weight,
    )
    if (block, slots) == (4, 3):
        assert xpress_latent_pass(*args) is None
    else:
        with pytest.raises(ValueError, match="active block or latent scratch shape"):
            xpress_latent_pass(*args)


def test_empty_argmax_skips_both_launches(monkeypatch):
    monkeypatch.setattr(argmax, "_argmax_partial_kernel", None)
    monkeypatch.setattr(argmax, "_argmax_to_block_kernel", None)
    scores = torch.empty(0, 4)
    values = torch.empty(0, 1)
    ids = torch.empty(0, 4, dtype=torch.long)
    assert argmax.fused_add_argmax_to_blk(scores, scores, values, values.long(), ids) is None


@pytest.mark.parametrize(
    ("arg", "shape"),
    [("bias", (3, 5)), ("blk", (1, 5)), ("out_val", (3, 1)), ("out_idx", (2, 2))],
)
def test_argmax_rejects_incompatible_shapes(arg, shape):
    scores = torch.empty(3, 6)
    scratch = torch.empty(3, 2)
    inputs = dict(base=scores, bias=scores, blk=torch.empty(1, 4), out_val=scratch, out_idx=scratch)
    inputs[arg] = torch.empty(shape)
    with pytest.raises(ValueError, match="XPress"):
        argmax.fused_add_argmax_to_blk(**inputs, block_v=4)
