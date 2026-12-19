# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for hybrid (attention + recurrent-state) block-size resolution.

Post-#14340 contract:

- Generic hybrid models (no sparse index-kpool) must NOT have their block
  size silently overridden on the Ascend side; the resolved value comes from
  the upstream cache planner.
- ``refresh_block_size`` must not touch hybrid models (hybrid page padding is
  handled by the upstream cache planner).

Regression context: PR #6887 sized hybrid block sizes from the ssm state
page via a K-only exact-divisibility assert, silently resolving 1536 for
Qwen3.8-27B. PR #14340 removed that override (the upstream planner resolves
896). The silent change altered prefix-cache hit structure — e.g. a
prefix-1546 workload's hit rate dropped from 99.4% to 58.0% — and offset the
PR's own optimization gains, with no test noticing.

If one of these tests fails, the Ascend-side block-size behavior changed.
Update the golden values AND document the prefix-cache hit-rate impact in
your PR description.
"""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from pydantic import ValidationError
from vllm.config import CacheConfig
from vllm.model_executor.models.config import HybridAttentionMambaModelConfig, MambaModelConfig
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration

from vllm_ascend import utils


def _hybrid_cache_config(block_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        block_size=block_size,
        cache_dtype="auto",
        user_specified_block_size=False,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        kv_cache_dtype_skip_layers=[],
        skip_page_size_padded=None,
        mamba_page_size_padded=None,
        mamba_block_size=None,
        mamba_cache_mode=None,
    )


def _hybrid_vllm_config(block_size: int) -> SimpleNamespace:
    model = MagicMock()
    model.hf_config.architectures = ["Qwen3_5ForConditionalGeneration"]
    model.hf_config.model_type = "qwen3_5"
    # MagicMock auto-creates attributes; pin the sparse-indexer fields to None
    # so the model is recognized as a generic hybrid (no index-kpool).
    model.hf_text_config.index_topk = None
    model.hf_config.index_topk = None
    model.is_hybrid = True
    model.dtype = torch.bfloat16
    return SimpleNamespace(
        model_config=model,
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False,
            enable_chunked_prefill=True,
        ),
        speculative_config=None,
        kv_transfer_config=None,
        cache_config=_hybrid_cache_config(block_size),
    )


@pytest.mark.parametrize("block_size", [128, 896])
def test_refresh_block_size_hybrid_is_noop(block_size):
    """refresh_block_size must leave hybrid block sizes untouched."""
    config = _hybrid_vllm_config(block_size)
    utils.refresh_block_size(config)
    assert config.cache_config.block_size == block_size


@pytest.mark.parametrize("block_size", [128, 896])
def test_generic_hybrid_config_does_not_override_block_size(block_size, monkeypatch):
    """verify_and_update_config must not override block size for generic
    hybrid models (no sparse index-kpool). This is the contract whose
    violation in #6887 silently resolved 1536 for Qwen3.8-27B."""
    config = _hybrid_vllm_config(block_size)
    # Stub the upstream vLLM hook so this test exercises only the model
    # configuration path.
    monkeypatch.setattr(
        MambaModelConfig,
        "verify_and_update_config",
        lambda vllm_config: None,
    )

    HybridAttentionMambaModelConfig.verify_and_update_config(config)

    assert config.cache_config.block_size == block_size


def _qwen38_like_mamba_config(tp: int) -> SimpleNamespace:
    """Qwen3.5/Qwen3.8-27B hybrid geometry (48 GDN layers + 16 full attention)."""
    hf_text_config = SimpleNamespace(
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        mamba_ssm_cache_dtype="float32",
        mamba_ssm_dtype="float32",
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=hf_text_config,
            dtype=torch.bfloat16,
        ),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
            use_replayssm=False,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        speculative_config=None,
    )


# Golden mamba-state page size for Qwen3.5/Qwen3.8-27B (the input that the
# upstream cache planner converts into the resolved block size):
#   conv state = divide(conv_dim, tp) x (kernel - 1) x 2B,  conv_dim = 128*16*2 + 128*48 = 10240
#   ssm  state = divide(48, tp) x 128 x 128 x 4B
#   TP=1: 10240x3x2B + 48x128x128x4B =   61,440 + 3,145,728 = 3,207,168 B
#   TP=2:  5120x3x2B + 24x128x128x4B =   30,720 + 1,572,864 = 1,603,584 B
# If this value changes, the resolved block size changes with it — update the
# golden values and document the prefix-cache hit-rate impact.
@pytest.mark.parametrize(
    "tp,expected_bytes",
    [
        (1, 3_207_168),
        (2, 1_603_584),
    ],
)
def test_qwen38_27b_mamba_state_page_size(tp, expected_bytes):
    config = _qwen38_like_mamba_config(tp)
    shapes = Qwen3_5ForConditionalGeneration.get_mamba_state_shape_from_config(config)
    dtypes = Qwen3_5ForConditionalGeneration.get_mamba_state_dtype_from_config(config)
    assert len(shapes) == len(dtypes)
    total = sum(math.prod(shape) * dtype.itemsize for shape, dtype in zip(shapes, dtypes))
    assert total == expected_bytes


def test_qwen38_27b_mamba_state_page_tp_invariance_ratio():
    """The mamba-page / attention-page ratio must be TP-invariant (both sides
    are sharded by TP), which is what keeps the resolved block size stable
    across TP settings."""
    per_tp_ratio = []
    for tp in (1, 2):
        config = _qwen38_like_mamba_config(tp)
        shapes = Qwen3_5ForConditionalGeneration.get_mamba_state_shape_from_config(config)
        dtypes = Qwen3_5ForConditionalGeneration.get_mamba_state_dtype_from_config(config)
        mamba_page = sum(math.prod(shape) * dtype.itemsize for shape, dtype in zip(shapes, dtypes))
        attn_page_per_token = 2 * 256 * (4 // tp) * 2  # kv-heads/TP x (head_dim K+V) x bf16
        per_tp_ratio.append(mamba_page / (128 * attn_page_per_token))
    assert per_tp_ratio[0] == pytest.approx(per_tp_ratio[1])


@pytest.mark.parametrize("legacy_mode", ["none", "align", "all"])
def test_cache_config_rejects_removed_mamba_cache_mode(legacy_mode):
    with pytest.raises(ValidationError, match="mamba_cache_mode"):
        CacheConfig(**{"mamba_cache_mode": legacy_mode})
