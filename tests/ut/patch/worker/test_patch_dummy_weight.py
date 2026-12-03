# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Regression coverage for the minimal Ascend dummy-weight wrapper."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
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
        dummy_loader.DummyModelLoader.load_weights,
        dummy_loader.DummyModelLoader._process_online_quant_layer,
    )
    spec = importlib.util.spec_from_file_location("test_patch_dummy_weight_mod", PATCH_PATH)
    assert spec is not None and spec.loader is not None
    patch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch_mod)
    try:
        assert dummy_loader.DummyModelLoader.load_weights is orig[2]
        assert dummy_loader.DummyModelLoader._process_online_quant_layer is orig[3]
        yield patch_mod
    finally:
        (
            weight_utils.initialize_single_dummy_weight,
            dummy_loader.initialize_single_dummy_weight,
            dummy_loader.DummyModelLoader.load_weights,
            dummy_loader.DummyModelLoader._process_online_quant_layer,
        ) = orig  # type: ignore[misc]


def test_dummy_model_loader_sub16bit_and_skip_attrs(patch_mod):
    upstream = Mock(wraps=patch_mod._orig_initialize_single_dummy_weight)
    patch_mod._orig_initialize_single_dummy_weight = upstream
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.empty((64, 64), dtype=torch.float8_e4m3fn), requires_grad=False)
    model.weight_scale = torch.nn.Parameter(torch.zeros(4096, dtype=torch.uint8), requires_grad=False)
    model.e8m0_scale = torch.nn.Parameter(torch.empty(64, dtype=torch.float8_e8m0fnu), requires_grad=False)
    model.fp4 = torch.nn.Parameter(
        torch.zeros(4096, dtype=torch.uint8).view(torch.float4_e2m1fn_x2), requires_grad=False
    )
    model.tid2eid = torch.nn.Parameter(torch.arange(16, dtype=torch.int32), requires_grad=False)
    model.engram_weight = torch.nn.Parameter(torch.full((16,), 7, dtype=torch.int8), requires_grad=False)
    setattr(model.engram_weight, patch_mod._SKIP_DUMMY_INIT_ATTR, True)

    with torch.device("meta"):
        dummy_loader.DummyModelLoader(LoadConfig(load_format="dummy")).load_weights(model, model_config=None)  # type: ignore[arg-type]

    assert model.weight.float().isfinite().all()
    assert (model.weight_scale == 120).all()
    assert (model.e8m0_scale.view(torch.uint8) == 120).all()
    assert model.fp4.view(torch.uint8).unique().numel() > 250
    assert torch.equal(model.tid2eid, torch.arange(16, dtype=torch.int32))
    assert (model.engram_weight == 7).all()
    assert {call.kwargs["name"] for call in upstream.call_args_list} == {
        "weight",
        "weight_scale",
        "e8m0_scale",
        "fp4",
        "tid2eid",
    }


@pytest.mark.parametrize("device_type", ["cpu", "npu"])
@pytest.mark.parametrize(
    "dtype,name,value",
    [
        (torch.float8_e8m0fnu, "weight_scale", None),
        (torch.uint8, "weight_scale", None),
        (torch.uint8, "weight", None),
        (torch.int8, "weight", None),
        (torch.float4_e2m1fn_x2, "weight", None),
        (torch.bfloat16, "weight", None),
        (torch.float32, "weight", 1.0),
    ],
)
def test_supported_paths_delegate_to_upstream(patch_mod, device_type, dtype, name, value):
    # No accelerator allocation: only the dispatch decision belongs to this patch.
    param = SimpleNamespace(device=SimpleNamespace(type=device_type), dtype=dtype, dummy_weight_value=value)
    upstream = Mock()
    patch_mod._orig_initialize_single_dummy_weight = upstream
    patch_mod.ascend_initialize_single_dummy_weight(param, low=-0.5, high=0.5, seed=42, name=name)
    upstream.assert_called_once_with(param, low=-0.5, high=0.5, seed=42, name=name)


@pytest.mark.parametrize(
    "dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz, torch.float8_e5m2fnuz]
)
def test_fp8_codes_finite_and_deterministic(patch_mod, dtype):
    first = torch.empty(4096, dtype=dtype)
    second = torch.empty_like(first)
    for param in (first, second):
        patch_mod._fill_random_fp8_codes(param, torch.Generator(device="cpu").manual_seed(42))
    assert first.float().isfinite().all()
    assert torch.equal(first.view(torch.uint8), second.view(torch.uint8))
    assert first.float().abs().max() > 1
