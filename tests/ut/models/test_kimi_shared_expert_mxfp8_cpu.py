# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of production weight preparation; NPU casts/QMM are mocked.

Run with --confcutdir=tests/ut/models to isolate the NPU-dependent conftest.
These tests check values, views and ownership, not CANN tiling or device math.
"""

import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]


def load_nodes(path, names, scope):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    nodes = [
        n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names
    ]
    assert {n.name for n in nodes} == set(names)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), path, "exec"), scope)


class ColumnParallelLinear(nn.Module):
    pass


class RowParallelLinear(nn.Module):
    pass


@pytest.fixture
def runtime():
    config = SimpleNamespace(weight_nz_mode=1)
    profile = SimpleNamespace(weight_layout_policy="configurable", supports_weight_format=Mock(return_value=True))
    npu = SimpleNamespace(
        float8_e8m0fnu=293,
        npu_format_cast=Mock(side_effect=lambda tensor, fmt, **kwargs: tensor.clone()),
        npu_quant_matmul=Mock(return_value=torch.empty(4, 128, dtype=torch.bfloat16)),
    )
    scope = dict(
        __name__=__name__,
        torch=torch,
        nn=nn,
        F=F,
        Any=Any,
        dataclass=dataclass,
        torch_npu=npu,
        ColumnParallelLinear=ColumnParallelLinear,
        RowParallelLinear=RowParallelLinear,
        LinearMethodBase=object,
        AscendLinearScheme=object,
        QuantType=SimpleNamespace(W8A8MXFP="mxfp8"),
        WeightFormat=SimpleNamespace(MXFP8="mxfp8"),
        WeightSwitchGatherSpec=lambda *a, **kw: None,
        register_scheme=lambda *a: lambda cls: cls,
        require_mx_weight_format=lambda _: None,
        # PreparedLinearInput is not a vLLM fused QuantizedActivation.
        as_quantized_activation=Mock(return_value=None),
        kMxfp8Dynamic=object(),
        get_current_vllm_config=lambda: SimpleNamespace(quant_config=SimpleNamespace(quant_description={})),
        get_dynamic_mx_quant_scale_alg=lambda _: 7,
        get_current_hardware_profile=lambda: profile,
        get_ascend_config=lambda: config,
        WeightLayoutPolicy=SimpleNamespace(FORCE_NZ="force"),
        ACL_FORMAT_FRACTAL_ND=2,
        ACL_FORMAT_FRACTAL_NZ=29,
        MIN_MATMUL_WEIGHT_NDIMS=2,
        SINGLETON_DIM_SIZE=1,
        _MXFP8_GROUP_SIZE=32,
        logger=Mock(),
    )
    exec((ROOT / "vllm_ascend/quantization/prepared_linear_input.py").read_text(encoding="utf-8"), scope)
    load_nodes("vllm_ascend/utils.py", {"_should_trans_nz", "maybe_trans_nz"}, scope)
    load_nodes("vllm_ascend/quantization/nz.py", {"NzCastSpec", "mxfp8_nz"}, scope)
    load_nodes("vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py", {"AscendW8A8MXFP8DynamicLinearMethod"}, scope)
    load_nodes("vllm_ascend/quantization/method_adapters.py", {"AscendLinearMethod"}, scope)
    load_nodes(
        "vllm_ascend/models/kimi_k3/shared_expert.py",
        {"_KimiSharedGateUpMXFP8LinearMethod", "_configure_shared_expert_mxfp8"},
        scope,
    )
    return SimpleNamespace(scope=scope, npu=npu, config=config, profile=profile)


def make_shared(runtime, k=256, n=128, group_size=32):
    layer = ColumnParallelLinear()
    layer.weight = nn.Parameter(torch.randn(n, k).to(torch.float8_e4m3fn), requires_grad=False)
    layer.weight_scale = nn.Parameter(
        torch.randint(0, 255, (n, (k + group_size - 1) // group_size), dtype=torch.uint8), False
    )
    method = runtime.scope["AscendW8A8MXFP8DynamicLinearMethod"]()
    method.group_size = group_size
    layer.quant_method = runtime.scope["AscendLinearMethod"](method)
    # A second ordinary MXFP8 linear must retain the generic implementation.
    down_proj = SimpleNamespace(quant_method=runtime.scope["AscendLinearMethod"](type(method)()))
    return SimpleNamespace(gate_up_proj=layer, down_proj=down_proj)


def test_installs_only_gate_up_and_preserves_adapter_and_configuration(runtime):
    shared = make_shared(runtime)
    adapter = shared.gate_up_proj.quant_method
    original = adapter.quant_method
    original.extra_state = object()
    runtime.scope["_configure_shared_expert_mxfp8"](shared)
    assert shared.gate_up_proj.quant_method is adapter
    method = adapter.quant_method
    assert type(method) is runtime.scope["_KimiSharedGateUpMXFP8LinearMethod"]
    assert vars(method) == vars(original)
    assert type(shared.down_proj.quant_method.quant_method) is type(original)
    runtime.scope["_configure_shared_expert_mxfp8"](shared)
    assert adapter.quant_method is method  # Idempotent; no nested specialization.


@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("supports_mxfp8", [False, True])
def test_kimi_moe_installs_specialization_before_factory(runtime, has_shared, supports_mxfp8):
    runtime.profile.supports_weight_format.return_value = supports_mxfp8
    shared = make_shared(runtime)
    original = shared.gate_up_proj.quant_method.quant_method
    experts = nn.Module()
    experts.moe_config = SimpleNamespace(num_logical_experts=4, num_experts=4, num_local_experts=4)

    def factory(**kwargs):
        assert kwargs["shared_experts"] is (shared if has_shared else None)
        method = shared.gate_up_proj.quant_method.quant_method
        assert (method is not original) == (has_shared and supports_mxfp8)
        return experts

    runtime.scope.update(
        GateLinear=lambda input_size, output_size, **kw: nn.Linear(input_size, output_size),
        KimiMLP=lambda **kw: shared,
        FusedMoEFactory=factory,
    )
    load_nodes("vllm_ascend/models/kimi_k3/kimi_k3.py", {"AscendKimiMoE"}, runtime.scope)
    config = SimpleNamespace(
        hidden_size=256,
        moe_intermediate_size=64,
        num_experts=4,
        num_experts_per_token=2,
        routed_expert_hidden_size=None,
        latent_moe_use_norm=False,
        routed_scaling_factor=1.0,
        num_shared_experts=1 if has_shared else None,
        hidden_act="silu",
        moe_renormalize=True,
        use_grouped_topk=False,
        num_expert_group=1,
        topk_group=1,
        moe_router_activation_func="sigmoid",
    )
    model = runtime.scope["AscendKimiMoE"](
        config=config, vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=False))
    )
    assert model.experts is experts


@pytest.mark.parametrize("case", ["a3", "non_mxfp8", "specialized_mxfp8", "other_adapter", "row_parallel"])
def test_installation_preserves_unsupported_or_specialized_methods(runtime, case):
    shared = make_shared(runtime)
    layer = shared.gate_up_proj
    if case == "a3":
        runtime.profile.supports_weight_format.return_value = False
    elif case == "non_mxfp8":
        layer.quant_method.quant_method = object()
    elif case == "specialized_mxfp8":
        specialized_mxfp8 = type("SpecializedMXFP8", (type(layer.quant_method.quant_method),), {})
        layer.quant_method.quant_method = specialized_mxfp8()
    elif case == "other_adapter":
        layer.quant_method = SimpleNamespace(quant_method=layer.quant_method.quant_method)
    else:
        shared.gate_up_proj = RowParallelLinear()
        shared.gate_up_proj.quant_method = layer.quant_method
    adapter = shared.gate_up_proj.quant_method
    original = adapter.quant_method
    runtime.scope["_configure_shared_expert_mxfp8"](shared)
    assert shared.gate_up_proj.quant_method is adapter
    assert adapter.quant_method is original


@pytest.mark.parametrize("k", [128, 160, 256])
def test_nk_views_reach_inherited_qmm(runtime, k):
    shared = make_shared(runtime, k=k)
    runtime.scope["_configure_shared_expert_mxfp8"](shared)
    layer = shared.gate_up_proj
    adapter = layer.quant_method
    expected_weight = layer.weight.detach().clone()
    expected_scale = layer.weight_scale.detach().clone()
    adapter.process_weights_after_loading(layer)
    captured_weight, captured_scale = layer.weight.detach(), layer.weight_scale.detach()
    assert captured_weight.stride() == (1, k)
    assert captured_scale.stride() == (2, 2 * ((expected_scale.shape[1] + 1) // 2), 1)
    assert layer._mxfp8_weight_buf.shape == (128, k)
    assert layer.mxfp8_tp_padding == (0, 0)
    adapter.process_weights_after_loading(layer)
    runtime.npu.npu_format_cast.assert_called_once()
    cast = runtime.npu.npu_format_cast.call_args
    assert cast.args[0].shape == (128, k)
    assert cast.args[1] == 29
    assert cast.kwargs == {"customize_dtype": torch.float8_e4m3fn}
    prepared = runtime.scope["PreparedLinearInput"](
        torch.empty(4, k, dtype=torch.float8_e4m3fn), torch.empty(4, (k + 63) // 64, 2), torch.bfloat16
    )
    assert adapter.apply(layer, prepared) is runtime.npu.npu_quant_matmul.return_value
    assert runtime.npu.npu_quant_matmul.call_args.args[1] is layer.weight
    assert runtime.npu.npu_quant_matmul.call_args.args[2] is layer.weight_scale
    runtime.npu.npu_format_cast.assert_called_once()  # No hot-path conversion.

    torch.testing.assert_close(captured_weight.float(), expected_weight.T.float(), rtol=0, atol=0)
    padded = F.pad(expected_scale, (0, expected_scale.shape[1] % 2))
    torch.testing.assert_close(captured_scale, padded.reshape(128, -1, 2).transpose(0, 1))


@pytest.mark.parametrize(
    "case",
    [
        "k_lt_n",
        "group64",
        "skip_weight_nz_conversion",
        "_fused_preprocess_managed",
        "_single_group_gmm_nz",
        "nz_disabled",
    ],
)
def test_ineligible_layout_delegates_to_parent(runtime, case):
    shared = make_shared(runtime, k=64 if case == "k_lt_n" else 256, group_size=64 if case == "group64" else 32)
    runtime.scope["_configure_shared_expert_mxfp8"](shared)
    layer = shared.gate_up_proj
    if case == "nz_disabled":
        runtime.config.weight_nz_mode = 0
    elif case.startswith("_") or case == "skip_weight_nz_conversion":
        setattr(layer, case, True)
    weight = layer.weight.detach().clone()
    method = layer.quant_method.quant_method
    method.process_weights_after_loading(layer)
    assert not layer._mxfp8_shared_nk_nz_layout
    assert layer.weight.is_contiguous() and layer.weight_scale.is_contiguous()
    expected_weight = weight.T.unsqueeze(0) if case == "_single_group_gmm_nz" else weight.T
    torch.testing.assert_close(layer.weight.float(), expected_weight.float(), rtol=0, atol=0)

    # For K < N the transposed fallback weight would now look eligible for NK NZ.
    scale = layer.weight_scale.detach().clone()
    method.process_weights_after_loading(layer)
    assert not layer._mxfp8_shared_nk_nz_layout
    torch.testing.assert_close(layer.weight.float(), expected_weight.float(), rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scale, scale)


@pytest.mark.parametrize("k", [128, 160])
@pytest.mark.parametrize("manual_restore", [True, False])
def test_nk_restore_and_reload(runtime, k, manual_restore):
    shared = make_shared(runtime, k=k)
    runtime.scope["_configure_shared_expert_mxfp8"](shared)
    layer = shared.gate_up_proj
    method = layer.quant_method.quant_method
    weight = layer.weight.detach().clone()
    scale = layer.weight_scale.detach().clone()
    method.process_weights_after_loading(layer)
    captured_weight, captured_scale = layer.weight.detach(), layer.weight_scale.detach()

    if manual_restore:
        method.restore_weights_for_rl_loading(layer)
        assert not layer._mxfp8_shared_nk_nz_layout
        assert layer.weight.data_ptr() != captured_weight.data_ptr()
        assert layer.weight_scale.data_ptr() != captured_scale.data_ptr()
        cast = runtime.npu.npu_format_cast.call_args
        assert cast.args[0] is layer._mxfp8_weight_buf
        assert cast.args[1] == runtime.scope["ACL_FORMAT_FRACTAL_ND"]
        torch.testing.assert_close(layer.weight.float(), weight.float(), rtol=0, atol=0)
        torch.testing.assert_close(layer.weight_scale, scale)
    else:
        # vLLM clears the standard post-load guard when it restores checkpoint tensors.
        layer._already_called_process_weights_after_loading = False

    new_weight = (-weight.float()).to(weight.dtype)
    new_scale = scale + 1
    if manual_restore:
        layer.weight.data.copy_(new_weight)
        layer.weight_scale.data.copy_(new_scale)
    else:
        layer.weight.data = new_weight
        layer.weight_scale.data = new_scale
    method.process_weights_after_loading(layer)
    assert layer.weight.data_ptr() == captured_weight.data_ptr()
    assert layer.weight_scale.data_ptr() == captured_scale.data_ptr()
    torch.testing.assert_close(captured_weight.float(), new_weight.T.float(), rtol=0, atol=0)
    expected_scale = F.pad(new_scale, (0, scale.shape[1] % 2))
    torch.testing.assert_close(captured_scale, expected_scale.reshape(weight.shape[0], -1, 2).transpose(0, 1))
