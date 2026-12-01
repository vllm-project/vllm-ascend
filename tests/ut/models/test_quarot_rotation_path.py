# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

import vllm_ascend.utils as ascend_utils
from vllm_ascend.models import quarot_utils, qwen3_dflash2
from vllm_ascend.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM

# Substring every defective-checkpoint error must carry so operators can grep it.
DEFECTIVE_WEIGHTS_MESSAGE = "quantized weights are defective"


@pytest.fixture(autouse=True)
def reset_quarot_globals(monkeypatch):
    # is_rot_weight_used() memoizes its result in a module-level global.
    monkeypatch.setattr(ascend_utils, "_IS_ROT_WEIGHT_USED", None)


def make_config(model_dir, *, is_rot_used=None, declare_rotation=False, hidden_size=8):
    quant_description = {} if is_rot_used is None else {"is_rot_used": is_rot_used}
    if declare_rotation:
        quant_description["optional"] = {"quarot": {"rotation_map": {"global_rotation": "declared/quarot.safetensors"}}}
    return SimpleNamespace(
        quant_config=SimpleNamespace(quant_description=quant_description),
        model_config=SimpleNamespace(model=str(model_dir), hf_text_config=SimpleNamespace(hidden_size=hidden_size)),
    )


def write_rotation_file(model_dir, relative_path, hidden_size=8):
    path = model_dir / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"global_rotation": torch.eye(hidden_size, dtype=torch.float32)}, path)
    return path


def make_dflash2_draft():
    draft = DFlash2Qwen3ForCausalLM.__new__(DFlash2Qwen3ForCausalLM)
    torch.nn.Module.__init__(draft)
    draft.model = torch.nn.Module()
    draft.model.use_aux_hidden_state = True
    draft.model.fc = torch.nn.Linear(4, 2, bias=False)
    return draft


# ---------------------------------------------------------------------------------------------
# resolve_rotation_path
# ---------------------------------------------------------------------------------------------


def test_declared_rotation_path_returned_unchanged(tmp_path):
    config = make_config(tmp_path, is_rot_used=True, declare_rotation=True)
    declared = tmp_path / "declared" / "quarot.safetensors"
    assert quarot_utils.resolve_rotation_path(config) == declared


def test_config_without_quant_config_returns_none(tmp_path):
    config = SimpleNamespace(
        quant_config=None,
        model_config=SimpleNamespace(model=str(tmp_path), hf_text_config=SimpleNamespace(hidden_size=8)),
    )
    assert quarot_utils.resolve_rotation_path(config) is None


def test_non_rotated_target_returns_none(tmp_path):
    # A conventional optional/quarot.safetensors next to a non-QuaRot checkpoint
    # must never be picked up.
    write_rotation_file(tmp_path, "optional/quarot.safetensors")
    config = make_config(tmp_path, is_rot_used=False)
    assert quarot_utils.resolve_rotation_path(config) is None


def test_missing_rotation_map_raises_for_rotated_target(tmp_path):
    config = make_config(tmp_path, is_rot_used=True)
    with pytest.raises(ValueError, match=DEFECTIVE_WEIGHTS_MESSAGE) as excinfo:
        quarot_utils.resolve_rotation_path(config)
    message = str(excinfo.value)
    assert str(tmp_path) in message
    assert "optional.quarot.rotation_map.global_rotation" in message
    assert "Re-export or re-download" in message


def test_conventional_file_does_not_rescue_missing_rotation_map(tmp_path):
    # The root cause is a defective target checkpoint; even if a conventional
    # optional/quarot.safetensors happens to exist, we must not guess it.
    write_rotation_file(tmp_path, "optional/quarot.safetensors")
    config = make_config(tmp_path, is_rot_used=True)
    with pytest.raises(ValueError, match=DEFECTIVE_WEIGHTS_MESSAGE):
        quarot_utils.resolve_rotation_path(config)


@pytest.mark.parametrize("shape", [(8, 4), (8, 16), (4, 8), (4, 4)])
def test_mismatched_conventional_file_does_not_rescue_missing_rotation_map(tmp_path, shape):
    path = tmp_path / "optional" / "quarot.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"global_rotation": torch.zeros(shape, dtype=torch.float32)}, path)
    config = make_config(tmp_path, is_rot_used=True, hidden_size=8)
    with pytest.raises(ValueError, match=DEFECTIVE_WEIGHTS_MESSAGE):
        quarot_utils.resolve_rotation_path(config)


def test_error_names_unknown_model_when_model_config_missing():
    config = SimpleNamespace(quant_config=SimpleNamespace(quant_description={"is_rot_used": True}))
    with pytest.raises(ValueError, match=DEFECTIVE_WEIGHTS_MESSAGE) as excinfo:
        quarot_utils.resolve_rotation_path(config)
    assert "<unknown>" in str(excinfo.value)


# ---------------------------------------------------------------------------------------------
# align_draft_weights
# ---------------------------------------------------------------------------------------------


def test_align_draft_weights_propagates_defective_weights_error(tmp_path, monkeypatch):
    config = make_config(tmp_path, is_rot_used=True)
    monkeypatch.setattr(quarot_utils, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    projection = torch.nn.Linear(2, 2, bias=False)
    with pytest.raises(ValueError, match=DEFECTIVE_WEIGHTS_MESSAGE):
        quarot_utils.align_draft_weights(SimpleNamespace(), projection, config)


def test_align_draft_weights_applies_declared_rotation(tmp_path, monkeypatch):
    """Drafts sharing this entry (Qwen3/GLM5/Kimi DSpark) align with the declared map."""
    rotation_path = write_rotation_file(tmp_path, "declared/quarot.safetensors")
    config = make_config(tmp_path, is_rot_used=True, declare_rotation=True)
    projection = torch.nn.Linear(8, 4, bias=False, dtype=torch.float32)
    with torch.no_grad():
        projection.weight.copy_(torch.ones_like(projection.weight))
    draft = SimpleNamespace(model=SimpleNamespace(), has_own_embed_tokens=True, has_own_lm_head=True)
    monkeypatch.setattr(quarot_utils, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(quarot_utils, "get_rotation_matrix", lambda path: 2 * torch.eye(8))
    quarot_utils.align_draft_weights(draft, projection, config)
    assert rotation_path.is_file()
    torch.testing.assert_close(projection.weight, 2 * torch.ones_like(projection.weight))


def test_align_draft_weights_skips_non_rotated_target(tmp_path, monkeypatch):
    config = make_config(tmp_path, is_rot_used=False)
    monkeypatch.setattr(quarot_utils, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    projection = torch.nn.Linear(8, 4, bias=False, dtype=torch.float32)
    with torch.no_grad():
        projection.weight.copy_(torch.ones_like(projection.weight))
    quarot_utils.align_draft_weights(SimpleNamespace(), projection, config)
    torch.testing.assert_close(projection.weight, torch.ones_like(projection.weight))


# ---------------------------------------------------------------------------------------------
# DFlash2 post_process
# ---------------------------------------------------------------------------------------------


def test_dflash2_post_process_aligns_with_declared_rotation(tmp_path, monkeypatch):
    rotation_path = write_rotation_file(tmp_path, "declared/quarot.safetensors")
    config = make_config(tmp_path, is_rot_used=True, declare_rotation=True)
    align = MagicMock()
    monkeypatch.setattr(qwen3_dflash2, "align_draft_weights", align)
    draft = make_dflash2_draft()
    draft.post_process(config)
    assert rotation_path.is_file()
    align.assert_called_once_with(draft, draft.model.fc, config)


def test_dflash2_post_process_raises_on_defective_target(tmp_path, monkeypatch):
    config = make_config(tmp_path, is_rot_used=True)
    align = MagicMock()
    monkeypatch.setattr(qwen3_dflash2, "align_draft_weights", align)
    draft = make_dflash2_draft()
    with pytest.raises(ValueError, match=DEFECTIVE_WEIGHTS_MESSAGE):
        draft.post_process(config)
    align.assert_not_called()


def test_dflash2_post_process_skips_non_rotated_target(monkeypatch):
    config = make_config(None, is_rot_used=False)
    align = MagicMock()
    monkeypatch.setattr(qwen3_dflash2, "align_draft_weights", align)
    draft = make_dflash2_draft()
    draft.post_process(config)
    align.assert_not_called()
