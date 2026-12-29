# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, UnquantizedEmbeddingMethod

from vllm_ascend import utils
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models import qwen3_5_vl


def _make_model(dtype=torch.bfloat16, shape=(32, 16)):
    cls = qwen3_5_vl.AscendQwen3_5ForConditionalGeneration
    model = object.__new__(cls)
    torch.nn.Module.__init__(model)
    weight = torch.nn.Parameter(torch.zeros(shape, dtype=dtype), requires_grad=False)
    model.language_model = SimpleNamespace(
        config=SimpleNamespace(tie_word_embeddings=False),
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.empty_like(weight))),
        lm_head=Mock(spec=ParallelLMHead, weight=weight, quant_method=UnquantizedEmbeddingMethod()),
    )
    return model


@pytest.fixture
def nz_cast(monkeypatch):
    monkeypatch.setattr(utils, "get_ascend_config", lambda: SimpleNamespace(weight_nz_mode=2))
    monkeypatch.setattr(qwen3_5_vl, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    with (
        patch("torch_npu.get_npu_format", return_value=utils.ACL_FORMAT_FRACTAL_ND),
        patch("torch_npu.npu_format_cast", side_effect=lambda weight, fmt: weight.clone()) as cast,
    ):
        yield cast


@pytest.mark.parametrize("device,dtype", [(AscendDeviceType.A3, torch.bfloat16), (AscendDeviceType.A5, torch.float16)])
def test_lm_head_nz_preserves_parameter_and_skips_repacking(monkeypatch, nz_cast, device, dtype):
    model = _make_model(dtype)
    head = model.language_model.lm_head
    weight = head.weight
    original = weight.data
    monkeypatch.setattr(qwen3_5_vl, "get_current_hardware_profile", lambda: get_hardware_profile(device))
    with patch.object(torch.nn.Parameter, "device", SimpleNamespace(type="npu")):
        model.process_weights_after_loading()
        packed_ptr = head.weight.data_ptr()
        assert packed_ptr != original.data_ptr()
        with patch("torch_npu.get_npu_format", return_value=utils.ACL_FORMAT_FRACTAL_NZ):
            model.process_weights_after_loading()
    assert head.weight is weight
    assert head.weight.data_ptr() == packed_ptr
    assert nz_cast.call_count == 1
    assert nz_cast.call_args.args[1] == utils.ACL_FORMAT_FRACTAL_NZ


@pytest.mark.parametrize(
    "case",
    ["disabled", "default", "unsupported", "pp", "tied", "retied", "quantized", "skip", "cpu", "fp32", "rows", "cols"],
)
def test_lm_head_nz_keeps_ineligible_weights(monkeypatch, nz_cast, case):
    shape = {"rows": (17, 16), "cols": (32, 15)}.get(case, (32, 16))
    model = _make_model(torch.float32 if case == "fp32" else torch.bfloat16, shape)
    lm = model.language_model
    weight = lm.lm_head.weight
    original_ptr = weight.data_ptr()
    if case in ("disabled", "default"):
        monkeypatch.setattr(utils, "get_ascend_config", lambda: SimpleNamespace(weight_nz_mode=int(case == "default")))
    elif case == "unsupported":
        monkeypatch.setattr(
            qwen3_5_vl, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2)
        )
    elif case == "pp":
        lm.lm_head = torch.nn.Identity()
    elif case == "tied":
        lm.config.tie_word_embeddings = True
    elif case == "retied":
        lm.model.embed_tokens.weight = weight
    elif case == "quantized":
        lm.lm_head.quant_method = object()
    elif case == "skip":
        lm.lm_head.skip_weight_nz_conversion = True

    with patch.object(torch.nn.Parameter, "device", SimpleNamespace(type="cpu" if case == "cpu" else "npu")):
        model.process_weights_after_loading()
    nz_cast.assert_not_called()
    assert weight.data_ptr() == original_ptr
