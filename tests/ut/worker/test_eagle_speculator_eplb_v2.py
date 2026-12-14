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

import vllm.config.parallel as parallel_config_module
from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.config.parallel import EPLBConfig

import vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator as tdar
from vllm_ascend.patch.platform.patch_eplb import _CudaAlikeEplbPlatformProxy
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator

# Stamped on the target's EPLBConfig by Ascend's platform hook; not a dataclass field.
AUTO_SELECTED_ATTR = "_vllm_ascend_eplb_auto_selected"


def test_draft_config_disables_eplb_and_zeroes_redundant_experts(tmp_path):
    """The draft turns EPLB off and zeroes the count without touching the target."""
    # A minimal MoE target: expert parallelism requires at least one expert, and
    # ``vllm.config.replace`` re-validates the VllmConfig, so a real ModelConfig is needed.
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
    target_eplb_config = speculator.vllm_config.parallel_config.eplb_config
    assert AUTO_SELECTED_ATTR in target_eplb_config.__dict__

    # Run the real draft-config builder; the Ascend platform proxy lets
    # ``enable_eplb=True`` pass validation without a device.
    with (
        patch.object(
            parallel_config_module,
            "current_platform",
            _CudaAlikeEplbPlatformProxy(parallel_config_module.current_platform),
        ),
        patch.object(tdar, "model_supports_dcp", return_value=False),
        patch.object(tdar, "draft_config_context", lambda: nullcontext()),
    ):
        draft = speculator._create_draft_vllm_config().parallel_config

    assert draft.enable_eplb is False
    assert draft.eplb_config.num_redundant_experts == 0
    assert AUTO_SELECTED_ATTR not in draft.eplb_config.__dict__
    assert target_eplb_config.num_redundant_experts == 16
