# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for AscendTextGatedResidual legacy padding compatibility."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual


@pytest.mark.parametrize("shard_ids", [(0, 1, 2), (0, 1)])
def test_textgr_legacy_padding_shard_and_numel(shard_ids):
    in_features, out_features, pad_size = 8, 16, 10
    valid_rows = out_features - pad_size
    down = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        down.weight.fill_(1.0)
    down.shard_ids = shard_ids  # type: ignore[attr-defined]

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True)
        self.use_combine, self.pad_size = True, pad_size
        self.input_mix_weight_down_block_inject = down
        self.input_mix_weight_up = SimpleNamespace()

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        AscendTextGatedResidual()

    assert getattr(down, "shard_ids", None) == (0, 1)
    if shard_ids == (0, 1, 2):
        assert getattr(down.weight, "weight_loader_numel", None) == valid_rows * in_features
        assert (down.weight[:valid_rows] == 1.0).all() and not down.weight[valid_rows:].any()
    else:
        assert not hasattr(down.weight, "weight_loader_numel")
        assert (down.weight == 1.0).all()
