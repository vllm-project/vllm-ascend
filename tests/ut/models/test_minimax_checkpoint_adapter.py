# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import pytest

from vllm_ascend.models.checkpoint_adapters import get_quant_prefix_candidates


@pytest.mark.parametrize("model_type", ["minimax", "minimax_m2"])
@pytest.mark.parametrize(
    ("prefix", "is_moe", "expected"),
    [
        (
            "model.layers.0.mlp.experts.7",
            True,
            ("model.layers.0.mlp.experts", "model.layers.0.block_sparse_moe.experts"),
        ),
        (
            "model.layers.0.mlp.experts.7.w1",
            False,
            ("model.layers.0.mlp.experts.7.w1", "model.layers.0.block_sparse_moe.experts.7.w1"),
        ),
        (
            "model.layers.0.aux_mlp.mlp.gate",
            False,
            ("model.layers.0.aux_mlp.mlp.gate", "model.layers.0.aux_mlp.block_sparse_moe.gate"),
        ),
        ("model.layers.0.block_sparse_moe.experts", True, ("model.layers.0.block_sparse_moe.experts",)),
    ],
)
def test_minimax_checkpoint_candidates_keep_runtime_priority(model_type, prefix, is_moe, expected):
    assert get_quant_prefix_candidates(model_type, prefix, is_moe=is_moe) == expected


def test_other_model_keeps_numbered_mlp_prefix():
    prefix = "model.layers.0.mlp.experts.7"
    assert get_quant_prefix_candidates("qwen3_moe", prefix, is_moe=True) == (prefix,)
