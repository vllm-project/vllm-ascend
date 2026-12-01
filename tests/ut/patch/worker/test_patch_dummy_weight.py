# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Minimal smoke test for the Ascend dummy-weight initialization worker patch."""

import importlib.util
from pathlib import Path

import torch
from vllm.config.load import LoadConfig
from vllm.model_executor.model_loader import dummy_loader, weight_utils

PATCH_PATH = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_dummy_weight.py"


def test_dummy_model_loader_sub16bit_and_skip_attrs():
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
        assert (model.weight_scale == patch_mod._DUMMY_E8M0_SCALE_BYTE).all()
        assert (model.e8m0_scale.view(torch.uint8) == patch_mod._DUMMY_E8M0_SCALE_BYTE).all()
        assert model.fp4.view(torch.uint8).unique().numel() > 250
        assert torch.equal(model.tid2eid, torch.arange(16, dtype=torch.int32))
        assert (model.engram_weight == 7).all()
    finally:
        (
            weight_utils.initialize_single_dummy_weight,
            dummy_loader.initialize_single_dummy_weight,
            dummy_loader.DummyModelLoader.load_weights,
            dummy_loader.DummyModelLoader._process_online_quant_layer,
        ) = orig  # type: ignore[misc]
