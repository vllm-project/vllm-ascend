# SPDX-License-Identifier: Apache-2.0
"""Check tree RecoverSSM opt-in and verification width independently of DFlash depth."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config
from vllm_ascend.models.qwen_gdn_recoverssm import _uses_gdn_recoverssm
from vllm_ascend.patch.platform.patch_replayssm_config import validate_mamba_cached_kernel
from vllm_ascend.worker.v2.spec_decode.tree_utils.tree import AscendTreeState


def make_config(**options):
    return NS(
        additional_config={"tree_spec_config": options},
        model_config=NS(
            architectures=["Qwen3_5ForConditionalGeneration"],
            dtype=torch.bfloat16,
            hf_text_config=NS(linear_conv_kernel_dim=4, model_type="qwen3_5_text"),
        ),
        speculative_config=NS(
            method="dflash",
            draft_model_config=NS(architectures=["DFlash2DraftModel"]),
            num_speculative_tokens=15,
            enable_adaptive_verification=False,
            uses_dynamic_speculative_decoding=lambda: False,
            prefill_context_kv_only=False,
            draft_decode_context_parallel_size=None,
        ),
        parallel_config=NS(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=NS(enable_prefix_caching=False, use_replayssm=False),
        scheduler_config=NS(max_num_seqs=3, max_num_batched_tokens=256),
    )


def test_normal_tree_retains_large_budget_without_recovery():
    cfg = make_config(budget=128)
    options = get_tree_spec_config(cfg)
    assert options is not None
    options.validate_runtime(cfg)
    assert not options.gdn_recoverssm
    assert AscendTreeState(cfg, "cpu", 129).recover is None


def test_single_page_does_not_reduce_tree_width():
    cfg = make_config(budget=32)
    cfg.cache_config.use_replayssm = True
    validate_mamba_cached_kernel(cfg)
    options = get_tree_spec_config(cfg)
    assert options is not None
    options.validate_runtime(cfg)
    tree = AscendTreeState(cfg, "cpu", 33)
    assert tree.recover is not None
    assert tree.recover.single_page
    assert tree.recover.columns is tree.columns
    assert tree.columns.shape == (3, 33)
    assert cfg.speculative_config.num_speculative_tokens == 15


def test_unsupported_recovery_budget():
    cfg = make_config(budget=33)
    cfg.cache_config.use_replayssm = True
    validate_mamba_cached_kernel(cfg)
    parsed = get_tree_spec_config(cfg)
    assert parsed is not None
    with pytest.raises(ValueError, match="at most 32 draft nodes"):
        parsed.validate_runtime(cfg)


@pytest.mark.parametrize("tree", [False, True])
@pytest.mark.parametrize("replay", [False, True])
def test_recovery_routing(tree, replay):
    cfg = make_config(budget=32)
    if not tree:
        cfg.additional_config.clear()
    cfg.cache_config.use_replayssm = replay
    assert _uses_gdn_recoverssm(cfg) == (replay and not tree)
    if tree:
        original = cfg.cache_config
        validate_mamba_cached_kernel(cfg)
        assert original.use_replayssm == replay
        assert not cfg.cache_config.use_replayssm
        assert not cfg.cache_config.use_kda_recoverssm
        assert not _uses_gdn_recoverssm(cfg)
        state = AscendTreeState(cfg, "cpu", 33)
        assert (state.recover is not None) == replay
        if replay:
            assert state.recover is not None and state.recover.single_page
    else:
        assert get_tree_spec_config(cfg) is None
