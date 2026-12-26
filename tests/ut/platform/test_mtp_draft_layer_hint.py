# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_ascend.platform import _warn_if_mtp_draft_layers_unused


def _vllm_config(hf_config, hf_text_config=None, speculative_config=None, model_config=True):
    model = None
    if model_config:
        model = SimpleNamespace(
            hf_config=hf_config,
            hf_text_config=hf_text_config if hf_text_config is not None else hf_config,
        )
    return SimpleNamespace(speculative_config=speculative_config, model_config=model)


def _warned_messages(logger_mock):
    return [call.args[0] % call.args[1:] for call in logger_mock.warning_once.call_args_list]


# One row per startup situation: the fragments the single warning must contain,
# and the ones it must not. A row without expected fragments logs nothing.
_CASES = (
    pytest.param(
        _vllm_config(SimpleNamespace(model_type="glm5_next", num_nextn_predict_layers=1)),
        ("--speculative-config", "1 MTP draft layer(s)", "num_nextn_predict_layers", "glm5_next"),
        (),
        id="mtp-draft-layers-without-speculative-config-are-reported",
    ),
    pytest.param(
        _vllm_config(
            SimpleNamespace(model_type="glm5_next", num_nextn_predict_layers=1),
            speculative_config=SimpleNamespace(method="mtp"),
        ),
        (),
        (),
        id="speculative-config-suppresses-the-report",
    ),
    pytest.param(
        _vllm_config(SimpleNamespace(model_type="qwen3_dense")),
        (),
        (),
        id="model-without-a-declared-field-is-not-reported",
    ),
    pytest.param(
        _vllm_config(SimpleNamespace(model_type="qwen3_dense", num_nextn_predict_layers=0)),
        (),
        (),
        id="model-without-mtp-draft-layers-is-not-reported",
    ),
    # The text config declares the draft layers and names the model; the outer
    # model_type only names the multimodal wrapper.
    pytest.param(
        _vllm_config(
            SimpleNamespace(model_type="deepseek_v4_vision"),
            hf_text_config=SimpleNamespace(model_type="deepseek_v4", num_nextn_predict_layers=1),
        ),
        ("deepseek_v4",),
        ("deepseek_v4_vision",),
        id="multimodal-text-config-draft-layers-are-reported",
    ),
    # Qwen4Exp declares its draft layers in mtp_num_hidden_layers only.
    pytest.param(
        _vllm_config(
            SimpleNamespace(model_type="qwen4_exp"),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
        ),
        ("1 MTP draft layer(s)", "mtp_num_hidden_layers", "qwen4_exp_text"),
        ("num_nextn_predict_layers",),
        id="qwen4-exp-mtp-num-hidden-layers-are-reported",
    ),
    # Qwen3.5 declares the count at the top level, which wins over the text config.
    pytest.param(
        _vllm_config(
            SimpleNamespace(model_type="qwen3_5_moe", mtp_num_hidden_layers=1),
            hf_text_config=SimpleNamespace(model_type="qwen3_5_moe_text", mtp_num_hidden_layers=2),
        ),
        ("1 MTP draft layer(s)", "mtp_num_hidden_layers", "qwen3_5_moe_text"),
        (),
        id="qwen3-5-top-level-count-is-reported",
    ),
    # A model config that only populates hf_text_config is named by it.
    pytest.param(
        _vllm_config(
            None,
            hf_text_config=SimpleNamespace(model_type="glm5_next_text", num_nextn_predict_layers=1),
        ),
        ("glm5_next_text",),
        ("unknown",),
        id="text-config-only-model-type-is-reported",
    ),
    # The outer config names the model when the text config declares no model_type.
    pytest.param(
        _vllm_config(
            SimpleNamespace(model_type="deepseek_v4_vision"),
            hf_text_config=SimpleNamespace(num_nextn_predict_layers=1),
        ),
        ("deepseek_v4_vision",),
        (),
        id="text-config-without-model-type-falls-back-to-the-outer-config",
    ),
    pytest.param(
        _vllm_config(SimpleNamespace(num_nextn_predict_layers=1)),
        ("unknown",),
        (),
        id="model-type-declared-by-no-config-is-reported-as-unknown",
    ),
    pytest.param(
        _vllm_config(None, model_config=False),
        (),
        (),
        id="missing-model-config-is-not-reported",
    ),
    # The model adapters own the count; the warning does not add one of its own.
    pytest.param(
        _vllm_config(
            SimpleNamespace(model_type="qwen4_exp", num_nextn_predict_layers=3),
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=0),
        ),
        (),
        (),
        id="count-the-adapters-read-as-zero-is-not-reported",
    ),
)


@pytest.mark.parametrize(("vllm_config", "expected", "unexpected"), _CASES)
def test_warn_if_mtp_draft_layers_unused(vllm_config, expected, unexpected):
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(vllm_config)

    messages = _warned_messages(logger_mock)
    if not expected:
        assert messages == []
        return
    assert len(messages) == 1
    message = messages[0]
    for fragment in expected:
        assert fragment in message
    for fragment in unexpected:
        assert fragment not in message
