# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

import pytest

from vllm_ascend.models.mtp_layers import MtpDraftLayers, get_mtp_draft_layers


def _model_config(hf_config, hf_text_config=None):
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_text_config if hf_text_config is not None else hf_config,
    )


# One row per rule the model adapters follow at the pinned Core revision. Every
# row is a config a checkpoint can ship, and the count and field it must yield.
_CASES = (
    # Qwen4Exp reads the text config, and the first field it declares decides.
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="qwen4_exp"),
            SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
        ),
        MtpDraftLayers(1, "mtp_num_hidden_layers"),
        id="qwen4-exp-reads-mtp-num-hidden-layers-from-the-text-config",
    ),
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="qwen4_exp"),
            SimpleNamespace(model_type="qwen4_exp_text", num_nextn_predict_layers=2),
        ),
        MtpDraftLayers(2, "num_nextn_predict_layers"),
        id="qwen4-exp-falls-back-to-num-nextn-predict-layers",
    ),
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="qwen4_exp"),
            SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=0, num_nextn_predict_layers=2),
        ),
        MtpDraftLayers(0, "mtp_num_hidden_layers"),
        id="qwen4-exp-first-declared-field-decides",
    ),
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="qwen4_exp", num_nextn_predict_layers=3),
            SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
        ),
        MtpDraftLayers(1, "mtp_num_hidden_layers"),
        id="qwen4-exp-does-not-consult-the-top-level-config",
    ),
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="qwen4_exp"),
            SimpleNamespace(model_type="qwen4_exp_text"),
        ),
        MtpDraftLayers(0, None),
        id="qwen4-exp-without-any-declared-field",
    ),
    # Qwen3.5 reads the top level first and falls back only when it declares nothing.
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="qwen3_5_moe", mtp_num_hidden_layers=1),
            SimpleNamespace(model_type="qwen3_5_moe_text", mtp_num_hidden_layers=2),
        ),
        MtpDraftLayers(1, "mtp_num_hidden_layers"),
        id="qwen3-5-reads-the-top-level-field-first",
    ),
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="qwen3_5"),
            SimpleNamespace(model_type="qwen3_5_text", mtp_num_hidden_layers=2),
        ),
        MtpDraftLayers(2, "mtp_num_hidden_layers"),
        id="qwen3-5-falls-back-to-the-text-config",
    ),
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="qwen3_5", mtp_num_hidden_layers=None),
            SimpleNamespace(model_type="qwen3_5_text", mtp_num_hidden_layers=2),
        ),
        MtpDraftLayers(2, "mtp_num_hidden_layers"),
        id="qwen3-5-top-level-none-falls-back-to-the-text-config",
    ),
    # InternS2 reads the text config.
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="intern_s2_preview"),
            SimpleNamespace(model_type="qwen3_5_text", mtp_num_hidden_layers=1),
        ),
        MtpDraftLayers(1, "mtp_num_hidden_layers"),
        id="intern-s2-reads-the-text-config",
    ),
    # Every other MTP family declares num_nextn_predict_layers in the text config.
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="glm5_next"),
            SimpleNamespace(model_type="glm5_next", num_nextn_predict_layers=1),
        ),
        MtpDraftLayers(1, "num_nextn_predict_layers"),
        id="other-families-read-num-nextn-predict-layers-from-the-text-config",
    ),
    pytest.param(
        _model_config(SimpleNamespace(model_type="deepseek_v4", mtp_num_hidden_layers=2)),
        MtpDraftLayers(0, None),
        id="other-families-ignore-mtp-num-hidden-layers",
    ),
    # Where the checkpoint keeps the config, and what it leaves undeclared.
    pytest.param(
        _model_config(
            SimpleNamespace(model_type="deepseek_v4_vision"),
            SimpleNamespace(model_type="deepseek_v4", num_nextn_predict_layers=1),
        ),
        MtpDraftLayers(1, "num_nextn_predict_layers"),
        id="multimodal-checkpoint-reads-the-text-config",
    ),
    pytest.param(
        SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3", num_nextn_predict_layers=1)),
        MtpDraftLayers(1, "num_nextn_predict_layers"),
        id="text-only-checkpoint-without-hf-text-config",
    ),
    pytest.param(
        SimpleNamespace(
            hf_config=None,
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
        ),
        MtpDraftLayers(1, "mtp_num_hidden_layers"),
        id="config-that-only-populates-hf-text-config",
    ),
    pytest.param(
        _model_config(SimpleNamespace(model_type="qwen3_dense")),
        MtpDraftLayers(0, None),
        id="model-without-draft-layers",
    ),
    # A field declared with a value that is not a layer count declares no layers,
    # whatever the other field says.
    *(
        pytest.param(
            _model_config(
                SimpleNamespace(model_type="qwen4_exp"),
                SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=value, num_nextn_predict_layers=1),
            ),
            MtpDraftLayers(0, "mtp_num_hidden_layers"),
            id=f"declared-value-{value!r}-is-not-a-layer-count",
        )
        for value in (None, True, "1", 1.5)
    ),
)


@pytest.mark.parametrize(("model_config", "expected"), _CASES)
def test_get_mtp_draft_layers(model_config, expected):
    assert get_mtp_draft_layers(model_config) == expected


def test_accessor_does_not_mutate_the_configs():
    hf_config = SimpleNamespace(model_type="qwen3_5", mtp_num_hidden_layers=1)
    hf_text_config = SimpleNamespace(model_type="qwen3_5_text", mtp_num_hidden_layers=2)

    get_mtp_draft_layers(_model_config(hf_config, hf_text_config))

    assert vars(hf_config) == {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1}
    assert vars(hf_text_config) == {"model_type": "qwen3_5_text", "mtp_num_hidden_layers": 2}
