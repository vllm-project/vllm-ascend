# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Single-card Ascend NPU regressions for shared-expert quantization dispatch.

Verify that ``AscendSharedExperts.forward()`` routes each shared-expert linear
quantization scheme to its expected path (``LINEAR_WRAPPER`` or
``A8_INT_FUSED``) and matches direct registered-linear execution across both
``multistream_overlap=False`` and ``multistream_overlap=True``.
"""

from collections.abc import Iterator
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.activation import SiluAndMul

from vllm_ascend import ascend_config
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertMLPPath, SharedExpertParallelMode
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w4a8 import w4a8
from vllm_ascend.quantization.methods.w8a8 import w8a8_pdmix, w8a8_static
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import ASCEND_QUANTIZATION_METHOD, bootstrap_custom_op_env, enable_custom_op

bootstrap_custom_op_env(include_vendor_lib=True)
import_module("vllm_ascend.vllm_ascend_C")
import_module("vllm_ascend.ops")
enable_custom_op()


@pytest.fixture(autouse=True)
def _ensure_ascend_config() -> Iterator[None]:
    vllm_config = VllmConfig()
    initialized = ascend_config._ASCEND_CONFIG is None
    if initialized:
        ascend_config.init_ascend_config(vllm_config)
    try:
        with set_current_vllm_config(vllm_config):
            yield
    finally:
        if initialized:
            ascend_config.clear_ascend_config()


class _QuantLinear(torch.nn.Module):
    def __init__(self, input_size, output_size, scheme, bias=None, layer_type="column"):
        super().__init__()
        self.output_size_per_partition = output_size
        self.bias = bias
        self.quant_method = AscendLinearMethod(scheme)
        self.params_dtype = torch.bfloat16
        with torch.device("npu"):
            params = {
                **scheme.get_weight(input_size, output_size, self.params_dtype),
                **scheme.get_pertensor_param(self.params_dtype, layer_type=layer_type),
                **scheme.get_perchannel_param(output_size, self.params_dtype),
                **scheme.get_pergroup_param(input_size, output_size, self.params_dtype, layer_type=layer_type),
            }
        scales = {"input_scale": 1 / 64, "weight_scale": 1 / 32, "deq_scale": 1 / 2048}
        for name, param in params.items():
            if not isinstance(param, torch.Tensor):
                continue
            if name == "weight":
                generator = torch.Generator().manual_seed(output_size)
                param.copy_(torch.randint(-3, 4, param.shape, dtype=param.dtype, device="cpu", generator=generator))
            else:
                param.fill_(scales.get(name, 0))
            self.register_parameter(name, torch.nn.Parameter(param, requires_grad=False))
        scheme.process_weights_after_loading(self)

    def forward(self, x):
        return self.quant_method.apply(self, x, self.bias), None


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize("multistream_overlap", (False, True))
@pytest.mark.parametrize(
    "quant_type, scheme_cls, bias_kind, is_kv_consumer, expected_path",
    [
        (QuantType.W4A8, w4a8.AscendW4A8DynamicLinearMethod, None, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.W8A8, w4a8.AscendW4A8DynamicLinearMethod, None, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.W8A8, w8a8_static.AscendW8A8LinearMethod, None, False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.W8A8, AscendW8A8DynamicLinearMethod, "gate_up_bias", False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.W8A8, AscendW8A8DynamicLinearMethod, "down_bias", False, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.W8A8, w8a8_pdmix.AscendW8A8PDMixLinearMethod, None, True, SharedExpertMLPPath.LINEAR_WRAPPER),
        (QuantType.W8A8, w8a8_pdmix.AscendW8A8PDMixLinearMethod, None, False, SharedExpertMLPPath.A8_INT_FUSED),
        (QuantType.W8A8, AscendW8A8DynamicLinearMethod, None, False, SharedExpertMLPPath.A8_INT_FUSED),
        (QuantType.W4A8, AscendW8A8DynamicLinearMethod, None, False, SharedExpertMLPPath.A8_INT_FUSED),
    ],
)
@torch.inference_mode()
def test_shared_expert_quant_dispatch(
    monkeypatch, multistream_overlap, quant_type, scheme_cls, bias_kind, is_kv_consumer, expected_path
):
    config = SimpleNamespace(
        quant_config=SimpleNamespace(get_name=lambda: ASCEND_QUANTIZATION_METHOD, quant_description={}),
        kv_transfer_config=SimpleNamespace(is_kv_consumer=is_kv_consumer),
    )
    for module in (w4a8, w8a8_static, w8a8_pdmix):
        monkeypatch.setattr(module, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(w4a8, "get_tensor_model_parallel_world_size", lambda: 1)

    hidden, intermediate, tokens = 128, 128, 8
    dtype = torch.bfloat16
    gate_up_bias = (
        torch.full((2 * intermediate,), 0.125, dtype=dtype, device="npu") if bias_kind == "gate_up_bias" else None
    )
    down_bias = torch.full((hidden,), 0.125, dtype=dtype, device="npu") if bias_kind == "down_bias" else None
    gate_up_proj = _QuantLinear(hidden, 2 * intermediate, scheme_cls(), bias=gate_up_bias)
    down_proj = _QuantLinear(intermediate, hidden, scheme_cls(), bias=down_bias, layer_type="row")
    act_fn = SiluAndMul()
    shared_experts = AscendSharedExperts.__new__(AscendSharedExperts)
    shared_experts.layer = SimpleNamespace(gate_up_proj=gate_up_proj, down_proj=down_proj, act_fn=act_fn)
    monkeypatch.setattr(shared_experts, "parallel_mode", lambda: SharedExpertParallelMode.TENSOR_PARALLEL)
    shared_experts.quant_type = quant_type
    shared_experts.multistream_overlap = multistream_overlap
    shared_experts.enable_block_fp8_swiglu_mx = False
    shared_experts.lora_context = None
    shared_experts.situ_activation = None
    shared_experts.swiglu_limit = 0.0
    shared_experts.swiglu_alpha = 1.0
    shared_experts.swiglu_beta = 0.0
    assert shared_experts._select_mlp_path() is expected_path

    x = torch.rand(tokens, hidden, device="cpu", generator=torch.Generator().manual_seed(0))
    x = (2 * x - 1).to(device="npu", dtype=dtype)
    gate_up, _ = gate_up_proj(x)
    act = act_fn(gate_up)
    expected, _ = down_proj(act)

    milestones = RoutedMoEMilestones()
    if multistream_overlap:
        stream = torch.npu.current_stream()
        milestones = RoutedMoEMilestones(
            shared_input_ready=stream.record_event(),
            router_output_ready=stream.record_event(),
            routed_dispatch_start=stream.record_event(),
            shared_activation_overlap_start=stream.record_event(),
            routed_combine_start=stream.record_event(),
            routed_finalize_done=stream.record_event(),
        )
    actual = shared_experts.forward(PreparedSharedExpertInput(x), milestones)

    if expected_path is SharedExpertMLPPath.LINEAR_WRAPPER:
        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
    else:
        assert torch.isfinite(actual).all()
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        assert F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0) > 0.99
        torch.testing.assert_close(actual, expected, rtol=5e-2, atol=5e-2)
