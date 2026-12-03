# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Regression coverage for the minimal Ascend dummy-weight wrapper."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import dummy_loader, weight_utils

PATCH_PATH = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_dummy_weight.py"


@pytest.fixture
def patch_mod():
    orig = (
        weight_utils.initialize_single_dummy_weight,
        dummy_loader.initialize_single_dummy_weight,
    )
    patch_mod = sys.modules.get("vllm_ascend.patch.worker.patch_dummy_weight")
    if patch_mod is None:
        spec = importlib.util.spec_from_file_location("test_patch_dummy_weight_mod", PATCH_PATH)
        assert spec is not None and spec.loader is not None
        patch_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patch_mod)
    try:
        yield patch_mod
    finally:
        (
            weight_utils.initialize_single_dummy_weight,
            dummy_loader.initialize_single_dummy_weight,
        ) = orig  # type: ignore[misc]


def test_dummy_loader_delegates_scales_and_preserves_initialized_weights(patch_mod, monkeypatch):
    upstream = Mock(wraps=patch_mod._orig_initialize_single_dummy_weight)
    monkeypatch.setattr(patch_mod, "_orig_initialize_single_dummy_weight", upstream)
    model = torch.nn.Module()
    model.weight_scale = torch.nn.Parameter(torch.zeros(16, dtype=torch.uint8), requires_grad=False)
    model.engram_weight = torch.nn.Parameter(torch.full((16,), 7, dtype=torch.int8), requires_grad=False)
    model.engram_weight.dummy_weight_value = 0
    setattr(model.engram_weight, patch_mod._SKIP_DUMMY_INIT_ATTR, True)

    dummy_loader.DummyModelLoader(LoadConfig(load_format="dummy")).load_weights(model, model_config=None)  # type: ignore[arg-type]

    assert (model.weight_scale == 120).all()
    assert (model.engram_weight == 7).all()
    upstream.assert_called_once_with(model.weight_scale, low=None, high=None, seed=1234, name="weight_scale")


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fp8_codes_finite_and_deterministic(patch_mod, dtype):
    first = torch.empty(4096, dtype=dtype)
    second = torch.empty_like(first)
    for param in (first, second):
        patch_mod._fill_random_fp8_codes(param, torch.Generator(device="cpu").manual_seed(42))
    assert first.float().isfinite().all()
    assert torch.equal(first.view(torch.uint8), second.view(torch.uint8))
    assert first.float().abs().max() > 1
