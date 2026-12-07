# mypy: disable-error-code="annotation-unchecked, arg-type, attr-defined, method-assign"
# SPDX-License-Identifier: Apache-2.0
"""MoE targets with EPLB must not leak redundant experts into the EAGLE draft.

``ParallelConfig`` validation rejects a non-zero ``num_redundant_experts`` once
``enable_eplb`` is off, so the dense EAGLE draft has to zero the count when it
turns EPLB off. The draft config is rebuilt with ``vllm.config.replace``, which
feeds every current value back through ``ParallelConfig.__post_init__``, and
``replace`` also walks ``__dict__`` and raises for keys that are not dataclass
fields. The helper under test therefore copies only the dataclass fields.

These tests drive the real ``_create_draft_vllm_config`` path and compare the
resulting draft config against the target, rather than re-deriving the copy in
the test body.
"""

import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.config import (
    DeviceConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
    replace,
)
from vllm.config.parallel import EPLBConfig

from vllm_ascend.worker.v2.spec_decode.eagle.speculator import AscendEagleSpeculator

AUTO_SELECTED_ATTR = "_vllm_ascend_eplb_auto_selected"

# Static capabilities keep the test off the model registry's NPU probe.
MODEL_INFO = SimpleNamespace(
    architecture="DeepseekV3ForCausalLM",
    is_text_generation_model=True,
    is_pooling_model=False,
    attn_type="decoder",
    default_seq_pooling_type=None,
    default_tok_pooling_type=None,
    score_type=None,
    supports_multimodal=False,
    supports_multimodal_raw_input_only=False,
    requires_raw_input_tokens=False,
    supports_multimodal_encoder_tp_data=False,
    supports_pp=True,
    has_inner_state=False,
    is_attention_free=False,
    is_hybrid=False,
    has_noops=False,
    supports_mamba_prefix_caching=False,
    supports_replayssm=False,
    supports_transcription=False,
    supports_transcription_only=False,
    supported_video_pruning_methods=(),
)


def _eplb_field_names():
    return [f.name for f in dataclasses.fields(EPLBConfig)]


def _target_parallel_config(*, num_redundant_experts, **eplb_overrides):
    """A MoE target whose EPLB resolved to ``num_redundant_experts``.

    ``ParallelConfig`` rejects ``enable_eplb=True`` off CUDA/XPU, so the object
    is built with EP on and then given the EPLB state the target path produces
    after validation: ``compute_eplb_num_redundant_experts`` mutates
    ``eplb_config.num_redundant_experts`` in place.
    """
    parallel_config = ParallelConfig(
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        is_moe_model=True,
    )
    # ``EPLBConfig`` defaults the count to None but rejects an explicit None,
    # so the unset case must come from the field default.
    if num_redundant_experts is None:
        eplb_config = EPLBConfig(**eplb_overrides)
    else:
        eplb_config = EPLBConfig(
            num_redundant_experts=num_redundant_experts, **eplb_overrides
        )
    parallel_config.eplb_config = eplb_config
    parallel_config.enable_eplb = True
    return parallel_config


def _target_vllm_config(tmp_path, parallel_config):
    """Minimal validated ``VllmConfig`` for an EAGLE target."""
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )
    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=128,
    )
    return VllmConfig(
        model_config=model_config,
        parallel_config=parallel_config,
        scheduler_config=SchedulerConfig(
            max_model_len=128,
            max_num_batched_tokens=128,
            max_num_seqs=4,
            is_encoder_decoder=False,
        ),
        device_config=DeviceConfig(device="cpu"),
    )


def _build_draft_config(speculator):
    """Call the draft-config helper on a bare speculator instance.

    ``__init__`` allocates NPU buffers and needs a real device; the helper only
    reads ``self.vllm_config`` and ``self.draft_model_config``.
    """
    with patch(
        "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.model_supports_dcp",
        return_value=False,
    ):
        return speculator._create_draft_vllm_config()


@pytest.fixture
def make_speculator(tmp_path):
    def _make(*, num_redundant_experts=16, **eplb_overrides):
        parallel_config = _target_parallel_config(
            num_redundant_experts=num_redundant_experts, **eplb_overrides
        )
        with patch(
            "vllm.model_executor.models.ModelRegistry.inspect_model_cls",
            return_value=(MODEL_INFO, MODEL_INFO.architecture),
        ):
            vllm_config = _target_vllm_config(tmp_path, parallel_config)
        speculator = object.__new__(AscendEagleSpeculator)
        speculator.vllm_config = vllm_config
        speculator.draft_model_config = vllm_config.model_config
        return speculator

    return _make


def _with_auto_selected(speculator):
    """Mirror the config-stage tag that dynamic EPLB leaves on ``EPLBConfig``."""
    speculator.vllm_config.parallel_config.eplb_config.__dict__[
        AUTO_SELECTED_ATTR
    ] = True
    return speculator


def test_draft_parallel_config_zeroes_redundant_experts(make_speculator):
    """EPLB is off for the dense draft and no redundant experts survive."""
    speculator = make_speculator(num_redundant_experts=16)

    draft_parallel = _build_draft_config(speculator).parallel_config

    assert draft_parallel.enable_eplb is False
    assert draft_parallel.enable_expert_parallel is False
    assert draft_parallel.eplb_config.num_redundant_experts == 0


def test_target_parallel_config_is_not_mutated(make_speculator):
    """The fix must not reach back into the shared target config."""
    speculator = make_speculator(num_redundant_experts=16, window_size=777)
    target_parallel = speculator.vllm_config.parallel_config
    target_eplb_config = target_parallel.eplb_config

    draft_parallel = _build_draft_config(speculator).parallel_config

    assert target_parallel.enable_eplb is True
    assert target_parallel.enable_expert_parallel is True
    assert target_parallel.eplb_config is target_eplb_config
    assert target_eplb_config.num_redundant_experts == 16
    assert draft_parallel.eplb_config is not target_eplb_config


def test_disabling_eplb_without_zeroing_redundant_experts_raises(make_speculator):
    """Guard the regression: this is what the draft config used to do."""
    target_parallel = make_speculator(
        num_redundant_experts=16
    ).vllm_config.parallel_config

    with pytest.raises(Exception, match="num_redundant_experts is set to 16"):
        replace(
            target_parallel,
            enable_expert_parallel=False,
            enable_eplb=False,
        )


@pytest.mark.parametrize("num_redundant_experts", [0, None])
def test_draft_config_is_valid_when_target_has_no_redundancy(
    make_speculator, num_redundant_experts
):
    """A target without redundancy still yields a clean draft config."""
    speculator = make_speculator(num_redundant_experts=num_redundant_experts)

    draft_parallel = _build_draft_config(speculator).parallel_config

    assert draft_parallel.enable_eplb is False
    assert draft_parallel.eplb_config.num_redundant_experts == 0


def test_draft_config_survives_bookkeeping_attribute_on_eplb_config(
    make_speculator,
):
    """A non-field attribute on ``EPLBConfig`` must not break the zeroing.

    Ascend's ``ParallelConfig`` post-init hook stamps
    ``_vllm_ascend_eplb_auto_selected`` onto the shared ``EPLBConfig`` when the
    target has dynamic EPLB, and ``vllm.config.replace`` rejects such keys.
    """
    speculator = _with_auto_selected(make_speculator(num_redundant_experts=16))

    draft_parallel = _build_draft_config(speculator).parallel_config

    assert draft_parallel.enable_eplb is False
    assert draft_parallel.eplb_config.num_redundant_experts == 0
    # The marker must not leak onto the draft's config.
    assert AUTO_SELECTED_ATTR not in draft_parallel.eplb_config.__dict__


def test_draft_eplb_config_preserves_every_other_field(make_speculator):
    """Compare the real draft config against the target, field by field.

    Driving ``_build_draft_config`` here (rather than rebuilding the copy
    inside the test) means a setting dropped by the draft builder fails this
    test instead of passing silently.
    """
    speculator = make_speculator(
        num_redundant_experts=16,
        window_size=777,
        step_interval=888,
        log_balancedness=True,
        policy="default",
    )
    target_eplb_config = speculator.vllm_config.parallel_config.eplb_config
    # Pin every field away from its default so a dropped setting is visible.
    target_eplb_config.log_balancedness_interval = 7
    target_eplb_config.use_async = False
    target_eplb_config.communicator = "torch_gloo"
    target_eplb_config.enable_migration_batching = True
    before = {
        name: getattr(target_eplb_config, name) for name in _eplb_field_names()
    }

    draft_eplb_config = _build_draft_config(speculator).parallel_config.eplb_config

    after = {
        name: getattr(draft_eplb_config, name) for name in _eplb_field_names()
    }
    before["num_redundant_experts"] = 0
    assert after == before
    # The target keeps its own count; only the draft copy was zeroed.
    assert target_eplb_config.num_redundant_experts == 16
    assert AUTO_SELECTED_ATTR not in draft_eplb_config.__dict__
