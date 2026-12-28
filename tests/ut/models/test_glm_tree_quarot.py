# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The original BF16 projection must not absorb the target's final norm."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.models.quarot_utils import TARGET_LM_HEAD_WEIGHT_NAMES, load_target_vocab_shard, process_weight


def test_unrotated_head_reads_only_owned_rows(tmp_path):
    full = torch.arange(28, dtype=torch.bfloat16).reshape(7, 4)
    path = tmp_path / "head.safetensors"
    save_file({"lm_head.weight": full}, path)
    for first, last in ((0, 4), (4, 7)):
        layer = SimpleNamespace(
            org_vocab_size=7,
            weight=torch.full((4, 4), -1.0, dtype=torch.bfloat16),
            shard_indices=SimpleNamespace(org_vocab_start_index=first, org_vocab_end_index=last),
        )
        load_target_vocab_shard(layer, path, TARGET_LM_HEAD_WEIGHT_NAMES, None)
        assert torch.equal(layer.weight[: last - first], full[first:last])
        assert not torch.count_nonzero(layer.weight[last - first :])
        with pytest.raises(ValueError, match="unrotated"):
            load_target_vocab_shard(layer, path, TARGET_LM_HEAD_WEIGHT_NAMES, torch.eye(4))


@pytest.mark.parametrize("fault", ["nonfinite", "precision", "shape"])
def test_reject_invalid_head_before_writing(tmp_path, fault):
    head = torch.arange(28, dtype=torch.bfloat16).reshape(7, 4)
    if fault == "nonfinite":
        head[5, 2] = float("nan")
    elif fault == "shape":
        head = head.T.contiguous()
    else:
        head = head.float()
    path = tmp_path / "wrong.safetensors"
    save_file({"lm_head.weight": head}, path)
    layer = SimpleNamespace(org_vocab_size=7, weight=torch.zeros(7, 4, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="Non-finite|Expected BF16"):
        load_target_vocab_shard(layer, path, TARGET_LM_HEAD_WEIGHT_NAMES, None)
    assert not torch.count_nonzero(layer.weight)


def test_fused_projection_undoes_rotation_per_aux_layer():
    rotation = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
    original = torch.arange(12, dtype=torch.float32).view(1, 6, 2)
    weight = torch.arange(48, dtype=torch.float32).view(4, 12)
    projected = process_weight(weight, rotation)
    assert torch.equal(original.flatten(1) @ weight.T, (original @ rotation).flatten(1) @ projected.T)
