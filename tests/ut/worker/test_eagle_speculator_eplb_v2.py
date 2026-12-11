# mypy: disable-error-code="annotation-unchecked, arg-type, attr-defined, method-assign"
# SPDX-License-Identifier: Apache-2.0
"""A dense EAGLE draft must not inherit the target's EPLB redundant experts.

``ParallelConfig`` rejects a non-zero ``num_redundant_experts`` once ``enable_eplb``
is off, so ``AscendEagleSpeculator._create_draft_vllm_config`` has to zero the count
when it turns EPLB off for the draft. The draft ``EPLBConfig`` is copied with
``dataclasses.replace``, which carries the declared fields only.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import vllm.config.parallel as parallel_config_module
from vllm.config import CacheConfig, ParallelConfig, VllmConfig, replace
from vllm.config.parallel import EPLBConfig

import vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator as tdar
from vllm_ascend.patch.platform.patch_eplb import _CudaAlikeEplbPlatformProxy
from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator

AUTO_SELECTED_ATTR = "_vllm_ascend_eplb_auto_selected"
# ``vllm.config.replace`` re-runs ``ParallelConfig`` validation, which only allows
# EPLB on CUDA-like platforms; this proxy makes the check pass without a device.
_ASCEND_PLATFORM = lambda: _CudaAlikeEplbPlatformProxy(parallel_config_module.current_platform)  # noqa: E731


def _make_speculator(num_redundant_experts=16, **eplb_overrides):
    """A bare speculator whose target is MoE with EPLB on.

    Only the fields ``_create_draft_vllm_config`` reads are set; the platform proxy
    lets ``enable_eplb=True`` pass validation without a device.
    """
    if num_redundant_experts is None:
        # ``EPLBConfig`` rejects an explicit None; the unset case is the field default.
        eplb_config = EPLBConfig(**eplb_overrides)
    else:
        eplb_config = EPLBConfig(num_redundant_experts=num_redundant_experts, **eplb_overrides)
    parallel_config = ParallelConfig(
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        enable_eplb=True,
        is_moe_model=True,
        eplb_config=eplb_config,
    )
    vllm_config = VllmConfig.__new__(VllmConfig)
    vllm_config.parallel_config = parallel_config
    vllm_config.cache_config = CacheConfig()
    speculator = object.__new__(AscendEagleSpeculator)
    speculator.vllm_config = vllm_config
    speculator.draft_model_config = SimpleNamespace(is_moe=False)
    return speculator


def _draft_parallel_config(speculator):
    """Run the real draft-config builder without NPU buffers or a model load."""
    with (
        patch.object(parallel_config_module, "current_platform", _ASCEND_PLATFORM()),
        patch.object(tdar, "model_supports_dcp", return_value=False),
        patch.object(tdar, "draft_config_context", lambda: nullcontext()),
    ):
        return speculator._create_draft_vllm_config().parallel_config


def test_draft_config_zeroes_redundant_experts():
    target = _make_speculator(num_redundant_experts=16)

    draft = _draft_parallel_config(target)

    assert draft.enable_eplb is False
    assert draft.enable_expert_parallel is False
    assert draft.eplb_config.num_redundant_experts == 0


def test_draft_config_preserves_the_other_eplb_fields():
    """Every field but the count is carried over from the target."""
    overrides = {
        "window_size": 777,
        "step_interval": 888,
        "log_balancedness": True,
        "log_balancedness_interval": 7,
        "use_async": False,
        "communicator": "torch_gloo",
        "enable_migration_batching": True,
    }
    target = _make_speculator(num_redundant_experts=16, **overrides)

    draft = _draft_parallel_config(target)

    assert draft.eplb_config == EPLBConfig(num_redundant_experts=0, **overrides)


def test_target_config_is_not_mutated():
    target = _make_speculator(num_redundant_experts=16, window_size=777)
    target_eplb_config = target.vllm_config.parallel_config.eplb_config

    _draft_parallel_config(target)

    assert target.vllm_config.parallel_config.enable_eplb is True
    assert target.vllm_config.parallel_config.eplb_config is target_eplb_config
    assert target_eplb_config.num_redundant_experts == 16


def test_draft_config_drops_the_communicator_selection_marker():
    """Building the target config stamps a non-field marker on ``EPLBConfig``.

    ``vllm.config.replace`` walks ``__dict__`` and rejects such keys, so the copy
    must not go through it.
    """
    target = _make_speculator(num_redundant_experts=16)
    assert AUTO_SELECTED_ATTR in target.vllm_config.parallel_config.eplb_config.__dict__

    draft = _draft_parallel_config(target)

    assert draft.eplb_config.num_redundant_experts == 0
    assert AUTO_SELECTED_ATTR not in draft.eplb_config.__dict__


def test_disabling_eplb_without_zeroing_redundant_experts_raises():
    """The failure this PR fixes: EPLB cannot be turned off while the count is non-zero."""
    target_parallel = _make_speculator(num_redundant_experts=16).vllm_config.parallel_config

    with (
        patch.object(parallel_config_module, "current_platform", _ASCEND_PLATFORM()),
        pytest.raises(Exception, match="num_redundant_experts is set to 16"),
    ):
        replace(target_parallel, enable_expert_parallel=False, enable_eplb=False)


@pytest.mark.parametrize("num_redundant_experts", [0, None])
def test_draft_config_is_valid_without_target_redundancy(num_redundant_experts):
    """A target with no redundant experts still yields a valid draft config."""
    target = _make_speculator(num_redundant_experts=num_redundant_experts)

    draft = _draft_parallel_config(target)

    assert draft.eplb_config.num_redundant_experts == 0
