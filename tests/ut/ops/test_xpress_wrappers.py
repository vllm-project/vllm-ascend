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


@pytest.mark.parametrize(
    ("cores", "rows", "groups"),
    [(48, 9, 5), (48, 10, 2), (48, 24, 2), (48, 25, 1), (64, 12, 5), (64, 13, 2), (64, 32, 2), (64, 33, 1)],
)
def test_argmax_dispatch(monkeypatch, cores, rows, groups):
    from unittest.mock import MagicMock

    scan, merge = MagicMock(), MagicMock()
    monkeypatch.setattr(argmax, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(argmax, "get_vectorcore_num", lambda: cores)
    monkeypatch.setattr(argmax, "_argmax_partial_kernel", scan)
    monkeypatch.setattr(argmax, "_argmax_to_block_kernel", merge)
    scores = torch.empty(rows, 151936, dtype=torch.bfloat16, device="meta")
    values = torch.empty(rows, 38, device="meta")
    indices = torch.empty_like(values, dtype=torch.long)
    block = torch.empty(rows, 2, dtype=torch.long, device="meta")

    argmax.fused_add_argmax_to_blk(scores, scores, values, indices, block)

    scan.__getitem__.assert_called_once_with((groups, rows))
    if groups > 1:
        merge.__getitem__.assert_called_once_with((rows,))
    else:
        merge.__getitem__.assert_not_called()
