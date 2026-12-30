# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for the MegaTree Triton warmup wrappers."""

from unittest.mock import patch

import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.ops import gdn_tree_triton
from vllm_ascend.ops.triton.spec_decode.tree import mega_tree, tree_conv


def test_best_first_ranked_width_and_lanes_buckets():
    """A parent contributes at most one child per output slot, so the ranked
    width buckets to 32 or 64 instead of tracking every budget."""
    for budget, width, lanes in ((7, 32, 32), (33, 64, 64), (128, 64, 128)):
        keys = mega_tree._BUILD_TREE_BEST_FIRST_KERNEL.get_warmup_keys(
            depth=15,
            candidates=64,
            budget=budget,
            ids_dtype=torch.int64,
            slots_dtype=torch.int64,
        )
        assert [(key.width, key.lanes) for key in keys] == [(width, lanes)]


def test_mega_tree_registration_only_collects_inside_window():
    registry = make_registry()

    mega_tree._PACK_DFLASH2_SCORE_OPERANDS_KERNEL.register_warmup(
        pred_vocab=1024,
        succ_vocab=1024,
        depth=15,
        candidates=64,
        rank=256,
        ids_dtype=torch.int64,
    )
    assert len(registry) == 0

    with registry.activate():
        mega_tree._PACK_DFLASH2_SCORE_OPERANDS_KERNEL.register_warmup(
            pred_vocab=1024,
            succ_vocab=1024,
            depth=15,
            candidates=64,
            rank=256,
            ids_dtype=torch.int64,
        )
    assert len(registry) == 1


def test_tree_recurrent_block_v_variants():
    """Single-request A5 batches select BLOCK_V=32 while other batches use 64,
    so both tiles must be warmed when the shape admits both."""
    kwargs = dict(
        heads=16,
        nv=32,
        dk=128,
        dv=128,
        slots=33,
        state_page_stride=32 * 128 * 128,
        dtype=torch.bfloat16,
        state_dtype=torch.bfloat16,
    )
    with patch.object(gdn_tree_triton._build_info, "__device_type__", "A5"):
        keys = gdn_tree_triton._TREE_RECURRENT_KERNEL.get_warmup_keys(**kwargs)
    assert sorted(key.block_v for key in keys) == [32, 64]

    with patch.object(gdn_tree_triton._build_info, "__device_type__", "A3"):
        keys = gdn_tree_triton._TREE_RECURRENT_KERNEL.get_warmup_keys(**kwargs)
    assert [key.block_v for key in keys] == [64]


def test_tree_conv_warmup_key_follows_state_layout():
    with patch.object(tree_conv, "is_conv_state_dim_first", lambda: True):
        keys = tree_conv._TREE_CONV_KERNEL.get_warmup_keys(
            conv_dim=2048,
            width=4,
            columns=36,
            slots=33,
            has_bias=True,
            with_activation=True,
            dtype=torch.bfloat16,
        )
    assert [key.dim_first for key in keys] == [True]
    assert keys[0].block == tree_conv._channels_per_program(2048)
