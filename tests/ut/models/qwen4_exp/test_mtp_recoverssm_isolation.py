# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS

import pytest

from vllm_ascend.models.qwen4_exp.recoverssm_config import isolate_qwen4_exp_mtp_cache_config


@pytest.mark.parametrize("internal_draft", [False, True])
def test_only_internal_mtp_detaches_shared_target_cache(internal_draft):
    target_cache = NS(use_replayssm=True, use_kda_recoverssm=True, block_size=1024)
    model = NS(architecture="Qwen4ExpMTP")
    config = NS(
        model_config=model,
        cache_config=target_cache,
        speculative_config=NS(draft_model_config=model if internal_draft else object()),
    )
    isolate_qwen4_exp_mtp_cache_config(config)
    assert target_cache.use_replayssm and target_cache.use_kda_recoverssm
    assert (config.cache_config is target_cache) is not internal_draft
    assert config.cache_config.use_replayssm is not internal_draft
    assert config.cache_config.use_kda_recoverssm is not internal_draft
    assert config.cache_config.block_size == 1024
