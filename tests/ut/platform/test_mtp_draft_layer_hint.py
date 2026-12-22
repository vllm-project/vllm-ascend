# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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


def test_mtp_draft_layers_without_speculative_config_are_reported():
    hf_config = SimpleNamespace(model_type="glm5_next", num_nextn_predict_layers=1)
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(_vllm_config(hf_config))

    assert len(logger_mock.warning_once.call_args_list) == 1
    message = _warned_messages(logger_mock)[0]
    assert "--speculative-config" in message
    assert "1 MTP draft layer(s)" in message
    assert "num_nextn_predict_layers" in message
    assert "glm5_next" in message


def test_speculative_config_suppresses_the_report():
    hf_config = SimpleNamespace(model_type="glm5_next", num_nextn_predict_layers=1)
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(_vllm_config(hf_config, speculative_config=SimpleNamespace(method="mtp")))

    logger_mock.warning_once.assert_not_called()


def test_model_without_mtp_draft_layers_is_not_reported():
    logger_mock = MagicMock()

    for hf_config in (
        SimpleNamespace(model_type="qwen3_dense"),
        SimpleNamespace(model_type="qwen3_dense", num_nextn_predict_layers=0),
    ):
        with patch("vllm_ascend.platform.logger", logger_mock):
            _warn_if_mtp_draft_layers_unused(_vllm_config(hf_config))

    logger_mock.warning_once.assert_not_called()


def test_multimodal_text_config_draft_layers_are_reported():
    hf_config = SimpleNamespace(model_type="deepseek_v4_vision")
    hf_text_config = SimpleNamespace(model_type="deepseek_v4", num_nextn_predict_layers=1)
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(_vllm_config(hf_config, hf_text_config=hf_text_config))

    assert len(logger_mock.warning_once.call_args_list) == 1
    assert "deepseek_v4_vision" in _warned_messages(logger_mock)[0]


def test_qwen4_exp_mtp_num_hidden_layers_are_reported():
    """Qwen4Exp declares its draft layers in ``mtp_num_hidden_layers`` only."""
    hf_config = SimpleNamespace(model_type="qwen4_exp")
    hf_text_config = SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=1)
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(_vllm_config(hf_config, hf_text_config=hf_text_config))

    assert len(logger_mock.warning_once.call_args_list) == 1
    message = _warned_messages(logger_mock)[0]
    assert "1 MTP draft layer(s)" in message
    assert "mtp_num_hidden_layers" in message
    assert "num_nextn_predict_layers" not in message
    assert "qwen4_exp" in message


def test_text_config_only_model_type_is_reported():
    """A model config that only populates ``hf_text_config`` is named by it."""
    hf_text_config = SimpleNamespace(model_type="glm5_next_text", num_nextn_predict_layers=1)
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(_vllm_config(None, hf_text_config=hf_text_config))

    assert len(logger_mock.warning_once.call_args_list) == 1
    message = _warned_messages(logger_mock)[0]
    assert "glm5_next_text" in message
    assert "unknown" not in message


def test_missing_model_config_is_not_reported():
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(_vllm_config(None, model_config=False))

    logger_mock.warning_once.assert_not_called()


def test_count_the_adapters_read_as_zero_is_not_reported():
    """The model adapters own the count; the warning does not add one of its own."""
    hf_config = SimpleNamespace(model_type="qwen4_exp", num_nextn_predict_layers=3)
    hf_text_config = SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=0)
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(_vllm_config(hf_config, hf_text_config=hf_text_config))

    logger_mock.warning_once.assert_not_called()


def test_qwen3_5_top_level_count_is_reported():
    """Qwen3.5 declares the count at the top level, which wins over the text config."""
    hf_config = SimpleNamespace(model_type="qwen3_5_moe", mtp_num_hidden_layers=1)
    hf_text_config = SimpleNamespace(model_type="qwen3_5_moe_text", mtp_num_hidden_layers=2)
    logger_mock = MagicMock()

    with patch("vllm_ascend.platform.logger", logger_mock):
        _warn_if_mtp_draft_layers_unused(_vllm_config(hf_config, hf_text_config=hf_text_config))

    assert len(logger_mock.warning_once.call_args_list) == 1
    message = _warned_messages(logger_mock)[0]
    assert "1 MTP draft layer(s)" in message
    assert "mtp_num_hidden_layers" in message
    assert "qwen3_5_moe" in message
