# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from vllm.config import LoadConfig
from vllm.config.speculative import SpeculativeConfig

from vllm_ascend.patch.platform import patch_speculative_config
from vllm_ascend.patch.platform.patch_speculative_config import (
    _checkpoint_has_qwen3_5_mtp_weights,
    _validate_qwen3_5_mtp_checkpoint,
)


def _write_index(checkpoint_dir, weight_map_or_names):
    if isinstance(weight_map_or_names, dict):
        payload = {"metadata": {}, "weight_map": weight_map_or_names}
    else:
        weight_map = {name: "model-00001-of-00001.safetensors" for name in weight_map_or_names}
        payload = {"metadata": {}, "weight_map": weight_map}
    (checkpoint_dir / "model.safetensors.index.json").write_text(json.dumps(payload), encoding="utf-8")


def _make_speculative_config(
    model_path,
    *,
    method="mtp",
    model_type="qwen3_5_mtp",
    draft_load_config=None,
):
    return SimpleNamespace(
        method=method,
        use_dspark=lambda: method == "dspark",
        draft_model_config=SimpleNamespace(
            model=model_path if model_path is None else str(model_path),
            hf_config=SimpleNamespace(model_type=model_type),
        ),
        draft_load_config=draft_load_config,
    )


@pytest.mark.parametrize(
    "layout,expected",
    [
        ("indexed_with_mtp", True),
        ("indexed_without_mtp", False),
        ("single_with_mtp", True),
        ("single_without_mtp", False),
        ("multi_shard_mtp_in_second", True),
        ("multi_shard_without_mtp", False),
        ("index_bad_json", None),
        ("index_non_dict", None),
        ("index_missing_weight_map", None),
        ("index_empty_weight_map", None),
        ("malformed_safetensors", None),
        ("empty_safetensors", None),
        ("no_safetensors", None),
    ],
)
def test_checkpoint_has_qwen3_5_mtp_weights(tmp_path, layout, expected):
    if layout == "indexed_with_mtp":
        _write_index(tmp_path, ["model.layers.0.mlp.down_proj.weight", "mtp.fc.weight"])
    elif layout == "indexed_without_mtp":
        _write_index(tmp_path, ["model.layers.0.mlp.down_proj.weight"])
    elif layout == "single_with_mtp":
        save_file({"mtp.layers.0.input_layernorm.weight": torch.zeros(1)}, tmp_path / "model.safetensors")
    elif layout == "single_without_mtp":
        save_file({"model.layers.0.mlp.down_proj.weight": torch.zeros(1)}, tmp_path / "model.safetensors")
    elif layout == "multi_shard_mtp_in_second":
        save_file(
            {"model.layers.0.mlp.down_proj.weight": torch.zeros(1)},
            tmp_path / "model-00001-of-00002.safetensors",
        )
        save_file({"mtp.fc.weight": torch.zeros(1)}, tmp_path / "model-00002-of-00002.safetensors")
    elif layout == "multi_shard_without_mtp":
        save_file(
            {"model.layers.0.mlp.down_proj.weight": torch.zeros(1)},
            tmp_path / "model-00001-of-00002.safetensors",
        )
        save_file(
            {"model.layers.1.mlp.down_proj.weight": torch.zeros(1)},
            tmp_path / "model-00002-of-00002.safetensors",
        )
    elif layout == "index_bad_json":
        (tmp_path / "model.safetensors.index.json").write_text("{not valid json", encoding="utf-8")
    elif layout == "index_non_dict":
        (tmp_path / "model.safetensors.index.json").write_text("[]", encoding="utf-8")
    elif layout == "index_missing_weight_map":
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}}), encoding="utf-8")
    elif layout == "index_empty_weight_map":
        _write_index(tmp_path, {})
    elif layout == "malformed_safetensors":
        (tmp_path / "model.safetensors").write_text("not a safetensors file", encoding="utf-8")
    elif layout == "empty_safetensors":
        save_file({}, tmp_path / "model.safetensors")

    assert _checkpoint_has_qwen3_5_mtp_weights(tmp_path) is expected


@pytest.mark.parametrize("error", [PermissionError("permission denied"), OSError("io error")])
def test_checkpoint_has_qwen3_5_mtp_weights_glob_oserror_returns_none(tmp_path, error):
    with patch.object(Path, "glob", side_effect=error):
        assert _checkpoint_has_qwen3_5_mtp_weights(tmp_path) is None


@pytest.mark.parametrize("model_path", [None, "", "Qwen/Qwen3.5-9B"])
def test_checkpoint_preflight_skips_remote_or_empty_model_path(model_path):
    assert _checkpoint_has_qwen3_5_mtp_weights(model_path) is None


@pytest.mark.parametrize(
    "method,model_type,draft_load_config,should_raise",
    [
        # Upstream vLLM v0.36.0 and main normalize method="qwen3_5_mtp" to "mtp".
        ("mtp", "qwen3_5_mtp", None, True),
        ("mtp", "qwen3_5_mtp", LoadConfig(load_format="auto"), True),
        # Older vLLM / direct callers may still keep method="qwen3_5_mtp".
        ("qwen3_5_mtp", "qwen3_5_text", None, True),
        ("mtp", "qwen3_5_mtp", LoadConfig(load_format="dummy"), False),
        ("mtp", "deepseek_mtp", None, False),
        ("dspark", "qwen3_5_mtp", None, False),
        ("draft_model", "qwen3_5_mtp", None, False),
    ],
)
def test_validate_qwen3_5_mtp_checkpoint_filters_by_config(
    tmp_path, method, model_type, draft_load_config, should_raise
):
    _write_index(tmp_path, ["model.layers.0.mlp.down_proj.weight"])
    config = _make_speculative_config(
        tmp_path,
        method=method,
        model_type=model_type,
        draft_load_config=draft_load_config,
    )

    if should_raise:
        with pytest.raises(ValueError, match=r"does not contain any 'mtp\.\*' tensors"):
            _validate_qwen3_5_mtp_checkpoint(config)
    else:
        _validate_qwen3_5_mtp_checkpoint(config)


@pytest.mark.parametrize("method,model_type", [("mtp", "qwen3_5_mtp"), ("qwen3_5_mtp", "qwen3_5")])
def test_speculative_config_post_init_fails_fast_without_mtp_weights(monkeypatch, tmp_path, method, model_type):
    _write_index(tmp_path, ["model.layers.0.mlp.down_proj.weight"])
    monkeypatch.setattr(patch_speculative_config, "_orig_post_init", lambda self: None)
    config = _make_speculative_config(tmp_path, method=method, model_type=model_type)

    with pytest.raises(ValueError, match=r"does not contain any 'mtp\.\*' tensors"):
        SpeculativeConfig.__post_init__(config)
