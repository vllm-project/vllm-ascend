# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.models.qwen3_dspark import AscendQwen3DSparkForCausalLM, AscendQwen3DSparkModel, Qwen3DSparkModel
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, AscendDeviceType


@pytest.mark.parametrize("fail", [False, True])
@pytest.mark.parametrize(
    "device,dtype,layout,convert",
    [
        ("npu", torch.bfloat16, ACL_FORMAT_FRACTAL_NZ, True),
        ("npu", torch.bfloat16, ACL_FORMAT_FRACTAL_ND, False),
        ("cpu", torch.bfloat16, ACL_FORMAT_FRACTAL_ND, False),
        ("npu", torch.int8, ACL_FORMAT_FRACTAL_NZ, False),
    ],
)
def test_context_build_restores_weight_storage(device, dtype, layout, convert, fail):
    original, dense = object(), object()
    weight = SimpleNamespace(device=SimpleNamespace(type=device), dtype=dtype, data=original)
    attention = SimpleNamespace(qkv_proj=SimpleNamespace(weight=weight))
    model = AscendQwen3DSparkModel.__new__(AscendQwen3DSparkModel)
    torch.nn.Module.__init__(model)

    def build(*args):
        assert weight.data is (dense if convert else original)
        if fail:
            raise RuntimeError("context build failed")

    with (
        patch("vllm_ascend.models.qwen3_dspark.get_ascend_device_type", return_value=AscendDeviceType.A5),
        patch("vllm_ascend.models.qwen3_dspark.torch_npu.get_npu_format", return_value=layout, create=True),
        patch("vllm_ascend.models.qwen3_dspark.torch_npu.npu_format_cast", return_value=dense) as cast,
        patch.object(Qwen3DSparkModel, "_build_context_kv_buffers", side_effect=build) as parent,
    ):
        if fail:
            with pytest.raises(RuntimeError, match="context build failed"):
                model._build_context_kv_buffers([attention], False)
        else:
            model._build_context_kv_buffers([attention], False)
        assert cast.call_count == int(convert)
        parent.assert_called_once_with([attention], False)
    assert weight.data is original


def test_dspark_factory_uses_ascend_context_builder():
    assert AscendQwen3DSparkForCausalLM.model_cls is AscendQwen3DSparkModel
