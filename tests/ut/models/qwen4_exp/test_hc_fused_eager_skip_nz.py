# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for skipping unused TextGR FRACTAL_NZ copies under enforce_eager."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch.nn as nn

from vllm_ascend.models.qwen4_exp import hc_fused


class _DummyTextGR(hc_fused.AscendTextGatedResidual):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self._textgr_nz_down = object()
        self._textgr_nz_up = object()
        self.prepare_weights_calls = 0
        self.prepare_nz_calls = 0

    def prepare_textgr_weights(self) -> None:
        self.prepare_weights_calls += 1

    def prepare_textgr_nz_weights(self) -> bool:
        self.prepare_nz_calls += 1
        fake = MagicMock()
        fake.untyped_storage.return_value.nbytes.return_value = 1024
        self._textgr_nz_down = fake
        self._textgr_nz_up = fake
        return True


def test_prepare_model_textgr_weights_skips_nz_under_enforce_eager() -> None:
    mod = _DummyTextGR()
    cfg = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True))
    with patch.object(hc_fused, "get_current_vllm_config", return_value=cfg):
        hc_fused.prepare_model_textgr_weights(mod)
    assert mod.prepare_weights_calls == 1
    assert mod.prepare_nz_calls == 0
    assert mod._textgr_nz_down is None
    assert mod._textgr_nz_up is None


def test_prepare_model_textgr_weights_prepares_nz_when_not_eager() -> None:
    mod = _DummyTextGR()
    cfg = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=False))
    with patch.object(hc_fused, "get_current_vllm_config", return_value=cfg):
        hc_fused.prepare_model_textgr_weights(mod)
    assert mod.prepare_weights_calls == 1
    assert mod.prepare_nz_calls == 1
    assert mod._textgr_nz_down is not None
    assert mod._textgr_nz_up is not None


def test_prepare_model_textgr_weights_falls_back_when_no_active_config() -> None:
    mod = _DummyTextGR()
    with patch.object(hc_fused, "get_current_vllm_config", side_effect=AssertionError("no config")):
        hc_fused.prepare_model_textgr_weights(mod)
    assert mod.prepare_weights_calls == 1
    assert mod.prepare_nz_calls == 1
