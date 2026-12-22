# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace

from vllm_ascend.models.mtp_layers import MtpDraftLayers, get_mtp_draft_layers


def _model_config(hf_config, hf_text_config=None):
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_text_config if hf_text_config is not None else hf_config,
    )


def test_qwen4_exp_reads_mtp_num_hidden_layers_from_the_text_config():
    """Qwen4Exp names the count ``mtp_num_hidden_layers`` and reads the text config."""
    model_config = _model_config(
        SimpleNamespace(model_type="qwen4_exp"),
        SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(1, "mtp_num_hidden_layers")


def test_qwen4_exp_falls_back_to_num_nextn_predict_layers():
    model_config = _model_config(
        SimpleNamespace(model_type="qwen4_exp"),
        SimpleNamespace(model_type="qwen4_exp_text", num_nextn_predict_layers=2),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(2, "num_nextn_predict_layers")


def test_qwen4_exp_first_declared_field_decides():
    """A declared ``0`` means no draft layers, whatever the other field says."""
    model_config = _model_config(
        SimpleNamespace(model_type="qwen4_exp"),
        SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=0, num_nextn_predict_layers=2),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(0, "mtp_num_hidden_layers")


def test_qwen4_exp_does_not_consult_the_top_level_config():
    """The adapters read the text config only; the top level must not add a count."""
    model_config = _model_config(
        SimpleNamespace(model_type="qwen4_exp", num_nextn_predict_layers=3),
        SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(1, "mtp_num_hidden_layers")


def test_qwen4_exp_without_any_declared_field():
    model_config = _model_config(
        SimpleNamespace(model_type="qwen4_exp"),
        SimpleNamespace(model_type="qwen4_exp_text"),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(0, None)


def test_qwen3_5_reads_the_top_level_field_first():
    """Qwen3.5 reads ``mtp_num_hidden_layers`` at the top level before the text config."""
    model_config = _model_config(
        SimpleNamespace(model_type="qwen3_5_moe", mtp_num_hidden_layers=1),
        SimpleNamespace(model_type="qwen3_5_moe_text", mtp_num_hidden_layers=2),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(1, "mtp_num_hidden_layers")


def test_qwen3_5_falls_back_to_the_text_config():
    model_config = _model_config(
        SimpleNamespace(model_type="qwen3_5"),
        SimpleNamespace(model_type="qwen3_5_text", mtp_num_hidden_layers=2),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(2, "mtp_num_hidden_layers")


def test_qwen3_5_top_level_none_falls_back_to_the_text_config():
    """Only an absent or ``None`` top-level value falls back, as upstream does."""
    model_config = _model_config(
        SimpleNamespace(model_type="qwen3_5", mtp_num_hidden_layers=None),
        SimpleNamespace(model_type="qwen3_5_text", mtp_num_hidden_layers=2),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(2, "mtp_num_hidden_layers")


def test_intern_s2_reads_the_text_config():
    model_config = _model_config(
        SimpleNamespace(model_type="intern_s2_preview"),
        SimpleNamespace(model_type="qwen3_5_text", mtp_num_hidden_layers=1),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(1, "mtp_num_hidden_layers")


def test_other_families_read_num_nextn_predict_layers_from_the_text_config():
    model_config = _model_config(
        SimpleNamespace(model_type="glm5_next"),
        SimpleNamespace(model_type="glm5_next", num_nextn_predict_layers=1),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(1, "num_nextn_predict_layers")


def test_other_families_ignore_mtp_num_hidden_layers():
    """Only the Qwen families and InternS2 name the count ``mtp_num_hidden_layers``."""
    model_config = _model_config(SimpleNamespace(model_type="deepseek_v4", mtp_num_hidden_layers=2))

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(0, None)


def test_multimodal_checkpoint_reads_the_text_config():
    model_config = _model_config(
        SimpleNamespace(model_type="deepseek_v4_vision"),
        SimpleNamespace(model_type="deepseek_v4", num_nextn_predict_layers=1),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(1, "num_nextn_predict_layers")


def test_text_only_checkpoint_without_hf_text_config():
    model_config = SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3", num_nextn_predict_layers=1))

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(1, "num_nextn_predict_layers")


def test_config_that_only_populates_hf_text_config():
    model_config = SimpleNamespace(
        hf_config=None,
        hf_text_config=SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=1),
    )

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(1, "mtp_num_hidden_layers")


def test_values_that_are_not_layer_counts_declare_nothing():
    """A field declared with a value that is not a layer count reports no layers."""
    for value in (None, True, "1", 1.5):
        model_config = _model_config(
            SimpleNamespace(model_type="qwen4_exp"),
            SimpleNamespace(model_type="qwen4_exp_text", mtp_num_hidden_layers=value, num_nextn_predict_layers=1),
        )

        assert get_mtp_draft_layers(model_config) == MtpDraftLayers(0, "mtp_num_hidden_layers")


def test_model_without_draft_layers():
    model_config = _model_config(SimpleNamespace(model_type="qwen3_dense"))

    assert get_mtp_draft_layers(model_config) == MtpDraftLayers(0, None)


def test_accessor_does_not_mutate_the_configs():
    hf_config = SimpleNamespace(model_type="qwen3_5", mtp_num_hidden_layers=1)
    hf_text_config = SimpleNamespace(model_type="qwen3_5_text", mtp_num_hidden_layers=2)
    model_config = _model_config(hf_config, hf_text_config)

    get_mtp_draft_layers(model_config)

    assert vars(hf_config) == {"model_type": "qwen3_5", "mtp_num_hidden_layers": 1}
    assert vars(hf_text_config) == {"model_type": "qwen3_5_text", "mtp_num_hidden_layers": 2}
