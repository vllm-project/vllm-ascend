# mypy: disable-error-code="annotation-unchecked, arg-type, attr-defined, method-assign"
# SPDX-License-Identifier: Apache-2.0
"""A dense EAGLE draft must not inherit the target's EPLB redundant experts.

``ParallelConfig`` rejects a non-zero ``num_redundant_experts`` once ``enable_eplb``
is off, so ``AscendEagleSpeculator._create_draft_vllm_config`` has to zero the count
when it turns EPLB off for the draft.
"""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import vllm.config.parallel as parallel_config_module
from vllm.config import ModelConfig, ParallelConfig, VllmConfig, replace
from vllm.config.parallel import EPLBConfig

import vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator as tdar
from vllm_ascend.patch.platform.patch_eplb import _CudaAlikeEplbPlatformProxy
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator

# Stamped on the target's EPLBConfig by Ascend's platform hook; not a dataclass field.
AUTO_SELECTED_ATTR = "_vllm_ascend_eplb_auto_selected"


@pytest.fixture
def speculator(tmp_path):
    """A bare speculator whose target is an MoE model with EPLB and 16 redundant experts."""
    # Minimal MoE config: expert parallelism requires at least one expert.
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MixtralForCausalLM"],
                "model_type": "mixtral",
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 8,
                "intermediate_size": 64,
                "vocab_size": 32,
                "num_local_experts": 8,
            }
        ),
        encoding="utf-8",
    )
    speculator = object.__new__(AscendEagleSpeculator)
    # ``vllm.config.replace`` re-validates the VllmConfig, so a real ModelConfig is needed.
    speculator.vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, max_model_len=32),
        parallel_config=ParallelConfig(
            tensor_parallel_size=8,
            enable_expert_parallel=True,
            enable_eplb=True,
            is_moe_model=True,
            eplb_config=EPLBConfig(num_redundant_experts=16),
        ),
    )
    speculator.draft_model_config = SimpleNamespace(is_moe=False)
    return speculator


def _create_draft_config(speculator):
    """Run the real draft-config builder without NPU buffers or a model load.

    The Ascend platform proxy lets ``enable_eplb=True`` pass validation without a device.
    """
    with (
        patch.object(
            parallel_config_module,
            "current_platform",
            _CudaAlikeEplbPlatformProxy(parallel_config_module.current_platform),
        ),
        patch.object(tdar, "model_supports_dcp", return_value=False),
        patch.object(tdar, "draft_config_context", lambda: nullcontext()),
    ):
        return speculator._create_draft_vllm_config().parallel_config


def test_draft_config_disables_eplb_and_zeroes_redundant_experts(speculator):
    """The draft turns EPLB off and zeroes the count without touching the target."""
    target_eplb_config = speculator.vllm_config.parallel_config.eplb_config
    assert AUTO_SELECTED_ATTR in target_eplb_config.__dict__

    draft = _create_draft_config(speculator)

    assert draft.enable_eplb is False
    assert draft.eplb_config.num_redundant_experts == 0
    assert AUTO_SELECTED_ATTR not in draft.eplb_config.__dict__
    assert target_eplb_config.num_redundant_experts == 16


def test_disabling_eplb_without_zeroing_redundant_experts_raises(speculator):
    """The failure this PR fixes: EPLB cannot be turned off while the count is non-zero."""
    target_parallel = speculator.vllm_config.parallel_config

    with (
        patch.object(
            parallel_config_module,
            "current_platform",
            _CudaAlikeEplbPlatformProxy(parallel_config_module.current_platform),
        ),
        pytest.raises(Exception, match="num_redundant_experts is set to 16"),
    ):
        replace(target_parallel, enable_expert_parallel=False, enable_eplb=False)
