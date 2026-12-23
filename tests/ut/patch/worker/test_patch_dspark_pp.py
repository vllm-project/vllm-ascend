# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import vllm.envs as vllm_envs
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.ascend_config import is_draft_config_context
from vllm_ascend.patch.worker import patch_dspark


@pytest.mark.parametrize("architecture", ["GlmMoeDsaForCausalLM", "KimiK31ForConditionalGeneration"])
# inherits_quant follows from the draft architecture and whether it shares the
# target checkpoint, so it travels with them rather than crossing them.
@pytest.mark.parametrize(
    ("draft_architecture", "same_checkpoint", "inherits_quant"),
    [
        ("Glm5DSparkForCausalLM", True, True),
        ("Qwen3DSparkModel", False, False),
        ("MistralLarge4DSparkModel", True, False),
    ],
)
@pytest.mark.parametrize("pp_size", [1, 2])
@pytest.mark.parametrize("fail", [True, False])
def test_dspark_draft_partition_isolation(
    monkeypatch, architecture, draft_architecture, same_checkpoint, inherits_quant, pp_size, fail
):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
        model_config=SimpleNamespace(model="target", architecture=architecture),
        speculative_config=SimpleNamespace(
            method="dspark",
            draft_model_config=SimpleNamespace(
                model="target" if same_checkpoint else "draft",
                architectures=[draft_architecture],
            ),
        ),
        quant_config=object(),
    )
    get_pp_group = lambda: SimpleNamespace(world_size=pp_size)
    monkeypatch.setattr(patch_dspark.dspark_utils, "get_pp_group", get_pp_group, raising=False)
    monkeypatch.setattr(vllm_envs, "VLLM_PP_LAYER_PARTITION", "42,36")
    should_share = eagle_utils._should_share
    get_quant_config = patch_dspark.model_utils.get_draft_quant_config
    assert "_should_share" not in vars(patch_dspark.dspark_utils)

    def load(target, received_config):
        assert received_config is config
        assert is_draft_config_context()
        assert config.parallel_config.pipeline_parallel_size == pp_size
        expected_partition = None if pp_size > 1 else "42,36"
        assert expected_partition == vllm_envs.VLLM_PP_LAYER_PARTITION
        assert patch_dspark.dspark_utils.get_pp_group().world_size == pp_size
        # Native PP loading and sharing are not overridden.
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import _should_share

        assert _should_share is should_share
        assert "_should_share" not in vars(patch_dspark.dspark_utils)
        if inherits_quant:
            assert patch_dspark.model_utils.get_draft_quant_config(config) is config.quant_config
        else:
            assert patch_dspark.model_utils.get_draft_quant_config is get_quant_config
        if fail:
            raise RuntimeError("draft load failed")
        return target

    monkeypatch.setattr(patch_dspark, "_original_load_dspark_model", load)
    target = object()
    if fail:
        with pytest.raises(RuntimeError, match="draft load failed"):
            patch_dspark._load_dspark_model_with_target_quant(target, config)
    else:
        assert patch_dspark._load_dspark_model_with_target_quant(target, config) is target
    assert config.parallel_config.pipeline_parallel_size == pp_size
    assert not is_draft_config_context()
    assert vllm_envs.VLLM_PP_LAYER_PARTITION == "42,36"
    assert eagle_utils._should_share is should_share
    assert patch_dspark.model_utils.get_draft_quant_config is get_quant_config
    assert patch_dspark.dspark_utils.get_pp_group is get_pp_group
    assert "_should_share" not in vars(patch_dspark.dspark_utils)


@pytest.mark.parametrize(
    "model_quant_type",
    [
        "W4A4_HIFP4",
        "W4A4_HIF4",
        "W4A8_HIF4",
        "W4A8_HIF4_MXFP8",
        "W4A8_HIFP4_MXFP8",
    ],
)
def test_hif4_draft_quant_config_drops_only_target_group_size(model_quant_type):
    target_quant_config = SimpleNamespace(
        quant_description={
            "model_quant_type": model_quant_type,
            "group_size": 64,
            "mtp.0.ffn.experts.0.w1.group_size": 32,
        },
        packed_modules_mapping={"experts": ["experts.0.w1"]},
    )

    draft_quant_config = patch_dspark._get_inherited_quant_config(target_quant_config)

    assert draft_quant_config is not target_quant_config
    assert draft_quant_config.quant_description is not target_quant_config.quant_description
    assert "group_size" not in draft_quant_config.quant_description
    assert draft_quant_config.quant_description["mtp.0.ffn.experts.0.w1.group_size"] == 32
    assert draft_quant_config.packed_modules_mapping == target_quant_config.packed_modules_mapping
    assert target_quant_config.quant_description["group_size"] == 64


@pytest.mark.parametrize(
    "quant_description",
    [
        {"model_quant_type": "W4A8_MXFP", "group_size": 64},
        {"model_quant_type": "W4A4_HIFP4"},
    ],
)
def test_non_hif4_or_non_global_group_size_config_is_unchanged(quant_description):
    target_quant_config = SimpleNamespace(quant_description=quant_description)
    assert patch_dspark._get_inherited_quant_config(target_quant_config) is target_quant_config


def test_hif4_same_checkpoint_draft_uses_stripped_quant_config(monkeypatch):
    target_quant_config = SimpleNamespace(
        quant_description={
            "model_quant_type": "W4A4_HIFP4",
            "group_size": 64,
            "mtp.0.ffn.experts.0.w1.group_size": 32,
        },
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        model_config=SimpleNamespace(model="target", architecture="GlmMoeDsaForCausalLM"),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(model="target", architectures=["Glm5DSparkForCausalLM"])
        ),
        quant_config=target_quant_config,
    )
    seen = {}

    def load(target, received_config):
        seen["draft"] = patch_dspark.model_utils.get_draft_quant_config(received_config)
        return target

    monkeypatch.setattr(patch_dspark, "_original_load_dspark_model", load)
    target = object()
    assert patch_dspark._load_dspark_model_with_target_quant(target, config) is target
    assert seen["draft"] is not target_quant_config
    assert "group_size" not in seen["draft"].quant_description
    assert target_quant_config.quant_description["group_size"] == 64
    assert patch_dspark.model_utils.get_draft_quant_config is patch_dspark._original_get_draft_quant_config
