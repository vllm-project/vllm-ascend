# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standard flashinfer grouped operator registration checks, without loading an NPU runtime."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.quantization.methods.w2a8 import w2a8_runtime
from vllm_ascend.quantization.methods.w2a8.w2a8_runtime import (
    OPERATOR_NAME,
    OPERATOR_SCHEMA,
    GroupedFFNRuntime,
    verify_registered_operator,
)


def test_preflight_rejects_missing_flashinfer_operator():
    looked_up = []

    def schema(name, overload):
        looked_up.append(name)
        raise RuntimeError("Operator not registered")

    runtime = SimpleNamespace(
        _C=SimpleNamespace(
            _dispatch_find_schema_or_throw=schema,
            _dispatch_has_kernel_for_dispatch_key=lambda *args: pytest.fail("Missing schema must stop preflight"),
        )
    )
    with pytest.raises(RuntimeError, match="flashinfer.*not registered"):
        verify_registered_operator(runtime)
    assert looked_up == [OPERATOR_NAME]


@pytest.mark.parametrize("fault", [None, "missing", "old_dual_output", "missing_device", "missing_meta"])
def test_grouped_operator_requires_the_complete_schema_and_dispatch(fault):
    calls = []

    def schema(name, overload):
        assert name == OPERATOR_NAME and overload == ""
        if fault == "missing":
            raise RuntimeError("operator missing")
        value = OPERATOR_SCHEMA
        if fault == "old_dual_output":
            value = value.rsplit(" -> ", 1)[0] + " -> (Tensor output, Tensor intermediate_scale)"
        return SimpleNamespace(schema=lambda: value)

    def dispatch(name, key):
        calls.append((name, key))
        return not ((fault == "missing_device" and key == "PrivateUse1") or (fault == "missing_meta" and key == "Meta"))

    torch_double = SimpleNamespace(
        _C=SimpleNamespace(_dispatch_find_schema_or_throw=schema, _dispatch_has_kernel_for_dispatch_key=dispatch)
    )
    if fault:
        with pytest.raises(RuntimeError, match="registered|schema mismatch|implementation"):
            verify_registered_operator(torch_double)
    else:
        assert verify_registered_operator(torch_double) == OPERATOR_SCHEMA
        assert calls == [(OPERATOR_NAME, "PrivateUse1"), (OPERATOR_NAME, "Meta")]


@pytest.mark.parametrize("rows", [1, 64])
def test_framework_adapter_reinterprets_bytes_and_preserves_grouped_tensor_identity(rows):
    from vllm_ascend.ops.fused_moe.w2a8 import _GroupedFullFFNOps

    data = torch.arange(rows * 128).remainder(256).to(torch.uint8).reshape(rows, 128)
    scales = torch.full((rows, 4), 127, dtype=torch.uint8)
    counts = torch.tensor([rows, 0], dtype=torch.int64)
    bank = {
        "fields": {
            "gate_weight": torch.ones(32, dtype=torch.uint8),
            "gate_table": torch.ones(64, dtype=torch.uint8),
            "gate_row_scale": torch.ones((12, 128), dtype=torch.uint8),
            "down_weight": torch.ones(32, dtype=torch.uint8),
            "down_table": None,
            "down_row_scale": torch.ones((8, 64), dtype=torch.uint8),
        },
        "gate_w4": torch.tensor([2], dtype=torch.uint32),
        "down_w4": torch.tensor([3], dtype=torch.uint32),
        "swiglu_variant": 1,
        "activation_type": "swiglu_clamped",
    }
    output = object()

    def operator(*args, **kwargs):
        x, gate_weight, gate_scale, down_weight, down_scale, x_scale, routed, gate_w4, down_w4 = args
        assert x.dtype == torch.float8_e4m3fn and x.data_ptr() == data.data_ptr()
        assert torch.equal(x.view(torch.uint8), data)
        assert x_scale.dtype == torch.float8_e8m0fnu and x_scale.shape == (rows, 2, 2)
        assert x_scale.data_ptr() == scales.data_ptr()
        assert torch.equal(x_scale.view(torch.uint8).reshape_as(scales), scales)
        fields = bank["fields"]
        assert gate_weight is fields["gate_weight"] and gate_scale is fields["gate_row_scale"]
        assert down_weight is fields["down_weight"] and down_scale is fields["down_row_scale"]
        assert routed is counts and gate_w4 is bank["gate_w4"] and down_w4 is bank["down_w4"]
        assert kwargs == {
            "gate_up_weight_table": fields["gate_table"],
            "down_weight_table": None,
            "activation_type": "swiglu_clamped",
            "group_list_type": 1,
        }
        return output

    adapter = object.__new__(_GroupedFullFFNOps)
    adapter.runtime = operator
    assert adapter.full_ffn(data, scales, counts, bank) is output


@pytest.fixture
def runtime_environment(monkeypatch):
    operator = Mock(return_value=object())
    torch_double = SimpleNamespace(
        npu=SimpleNamespace(device=lambda _: nullcontext(), is_available=lambda: True),
        ops=SimpleNamespace(flashinfer=SimpleNamespace(mixed_quant_group_matmul_activation_quant_down=operator)),
        empty=Mock(side_effect=torch.empty),
        bfloat16=torch.bfloat16,
    )
    validate_attributes = Mock(side_effect=lambda attributes: attributes)
    runner = SimpleNamespace(_native_runner=Mock(), recipe=SimpleNamespace(validate_attributes=validate_attributes))
    descriptor = SimpleNamespace(runner=SimpleNamespace(resolve=Mock(return_value=runner)))
    registry = SimpleNamespace(get=Mock(return_value=descriptor))
    registry_module = SimpleNamespace(get_global_registry=Mock(return_value=registry))
    cases = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "flashinfer.runtime.registry", registry_module)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.operators.gemm.mixed_quant_group_matmul_activation_quant_down",
        SimpleNamespace(cases=cases),
    )
    monkeypatch.setattr(w2a8_runtime, "load_grouped_operator", Mock())
    monkeypatch.setattr(GroupedFFNRuntime, "_nnopbase_primed", True)
    return SimpleNamespace(
        torch=torch_double,
        operator=operator,
        runner=runner,
        descriptor=descriptor,
        registry=registry,
        registry_module=registry_module,
        cases=cases,
        validate_attributes=validate_attributes,
    )


def test_eager_native_runner_preserves_abi_and_caches_attributes(runtime_environment):
    from vllm_ascend.ops.fused_moe.w2a8 import _GroupedFullFFNOps

    adapter = object.__new__(_GroupedFullFFNOps)
    env = runtime_environment
    adapter.runtime = GroupedFFNRuntime(env.torch, "npu:0")
    env.operator.side_effect = AssertionError("Eager prefill must use its resolved native runner")
    scalars = {"activation_type": "swiglu", "group_list_type": 1}
    fields = {
        "gate_weight": torch.empty(32, dtype=torch.uint8),
        "gate_table": torch.empty(0, dtype=torch.uint8),
        "gate_row_scale": torch.empty(2, 128, dtype=torch.uint8),
        "down_weight": torch.empty(32, dtype=torch.uint8),
        "down_table": None,
        "down_row_scale": torch.empty(2, 64, dtype=torch.uint8),
    }
    bank = {
        "fields": fields,
        "gate_w4": torch.tensor([3], dtype=torch.uint32),
        "down_w4": torch.tensor([3], dtype=torch.uint32),
        "activation_type": "swiglu",
    }
    data = torch.empty(4, 128, dtype=torch.float8_e4m3fn)
    scale = torch.empty(4, 4, dtype=torch.uint8)
    counts = torch.tensor([1, 3], dtype=torch.int64)
    first = adapter.full_ffn(data, scale, counts, bank)
    second = adapter.full_ffn(data, scale, counts, bank)
    assert first.shape == second.shape == (4, 64)
    assert first.dtype == torch.bfloat16
    assert first.data_ptr() != second.data_ptr()
    env.validate_attributes.assert_called_once_with(scalars)
    args, passed_scalars = env.runner._native_runner.call_args.args
    assert passed_scalars == scalars
    assert args[0].data_ptr() == data.data_ptr()
    assert args[1] is fields["gate_weight"] and args[2] is None
    assert args[3] is fields["gate_row_scale"] and args[4] is fields["down_weight"]
    assert args[5] is None and args[6] is fields["down_row_scale"]
    assert args[7].data_ptr() == scale.data_ptr() and args[8] is counts
    assert args[9] is bank["gate_w4"] and args[10] is bank["down_w4"]
    assert args[11] is second


def test_nnopbase_is_primed_once_during_worker_weight_loading(monkeypatch, runtime_environment):
    env = runtime_environment
    monkeypatch.setattr(GroupedFFNRuntime, "_nnopbase_primed", False)
    sample_args, sample_options = (object(),) * 9, {"activation_type": "swiglu", "backend": "native"}
    env.cases.sample = Mock(return_value=(sample_args, sample_options, None))
    GroupedFFNRuntime(env.torch, "npu:0")
    GroupedFFNRuntime(env.torch, "npu:0")
    env.operator.assert_called_once_with(*sample_args, **sample_options)
    env.cases.sample.assert_called_once()


@pytest.mark.parametrize(
    "fault",
    [
        "registry_module",
        "get_global_registry",
        "registry_get",
        "descriptor",
        "runner",
        "resolve",
        "resolve_signature",
        "native_runner",
        "native_runner_not_callable",
        "recipe",
        "validate_attributes",
        "validate_attributes_not_callable",
    ],
)
def test_missing_private_eager_api_uses_public_operator(monkeypatch, runtime_environment, fault):
    env = runtime_environment
    if fault == "registry_module":
        monkeypatch.setitem(sys.modules, "flashinfer.runtime.registry", None)
    elif fault == "get_global_registry":
        del env.registry_module.get_global_registry
    elif fault == "registry_get":
        del env.registry.get
    elif fault == "descriptor":
        env.registry.get.side_effect = KeyError("Kernel no longer exposed by private registry")
    elif fault == "runner":
        del env.descriptor.runner
    elif fault == "resolve":
        del env.descriptor.runner.resolve
    elif fault == "resolve_signature":
        env.descriptor.runner.resolve.side_effect = TypeError("New resolver signature")
    elif fault == "native_runner":
        del env.runner._native_runner
    elif fault == "native_runner_not_callable":
        env.runner._native_runner = object()
    elif fault == "recipe":
        del env.runner.recipe
    elif fault == "validate_attributes":
        del env.runner.recipe.validate_attributes
    elif fault == "validate_attributes_not_callable":
        env.runner.recipe.validate_attributes = object()
    # Package activation uses the same optional registry boundary.
    w2a8_runtime._eager_activate_flashinfer_package(env.torch)
    runtime = GroupedFFNRuntime(env.torch, "npu:0")
    args = (object(),) * 9
    assert runtime(*args) is env.operator.return_value
    assert env.operator.call_args.args == args
    env.torch.empty.assert_not_called()


@pytest.mark.parametrize("error_type", [None, AttributeError, KeyError, TypeError, ValueError])
def test_changed_private_recipe_falls_back_without_native_execution(runtime_environment, error_type):
    env = runtime_environment
    env.validate_attributes.side_effect = error_type("Changed private recipe") if error_type else lambda _: None
    runtime = GroupedFFNRuntime(env.torch, "npu:0")
    for _ in range(2):
        assert runtime(*((object(),) * 9)) is env.operator.return_value
    env.validate_attributes.assert_called_once()
    env.runner._native_runner.assert_not_called()
    env.torch.empty.assert_not_called()
    assert env.operator.call_count == 2


@pytest.mark.parametrize(
    "fault",
    ["torch_npu", "module", "cases", "sample", "sample_not_callable", "signature", "return_shape", "operator_options"],
)
def test_missing_or_changed_private_sample_keeps_public_path(monkeypatch, runtime_environment, fault):
    env = runtime_environment
    monkeypatch.setattr(GroupedFFNRuntime, "_nnopbase_primed", False)
    package = "flashinfer.operators.gemm.mixed_quant_group_matmul_activation_quant_down"
    if fault == "torch_npu":
        monkeypatch.setitem(sys.modules, "torch_npu", None)
    elif fault == "module":
        monkeypatch.setitem(sys.modules, package, None)
    elif fault == "cases":
        monkeypatch.setitem(sys.modules, package, SimpleNamespace())
    elif fault == "sample_not_callable":
        env.cases.sample = object()
    elif fault == "signature":
        env.cases.sample = Mock(side_effect=TypeError("New sample signature"))
    elif fault == "return_shape":
        env.cases.sample = Mock(return_value=((object(),) * 9, {}))
    elif fault == "operator_options":
        env.cases.sample = Mock(return_value=((object(),) * 9, {"new_unsupported_option": True}, None))
    runtime = GroupedFFNRuntime(env.torch, "npu:0")
    env.operator.assert_not_called()
    assert not GroupedFFNRuntime._nnopbase_primed
    assert runtime(*((object(),) * 9)) is env.operator.return_value
    env.runner._native_runner.assert_not_called()


@pytest.mark.parametrize("options", [{"graph_enabled": True}, {"backend": "native"}, {"kernel_id": "explicit"}])
def test_graph_and_explicit_dispatch_keep_public_operator_with_native_runner_available(runtime_environment, options):
    env = runtime_environment
    runtime = GroupedFFNRuntime(env.torch, "npu:0", graph_enabled=options.get("graph_enabled", False))
    dispatch = {key: value for key, value in options.items() if key != "graph_enabled"}
    assert runtime(*((object(),) * 9), **dispatch) is env.operator.return_value
    for key, value in dispatch.items():
        assert env.operator.call_args.kwargs[key] == value
    env.runner._native_runner.assert_not_called()
    env.validate_attributes.assert_not_called()
    env.torch.empty.assert_not_called()


@pytest.mark.parametrize("error_type", [RuntimeError, TypeError])
def test_priming_operator_failures_propagate_and_do_not_mark_success(monkeypatch, runtime_environment, error_type):
    env = runtime_environment
    monkeypatch.setattr(GroupedFFNRuntime, "_nnopbase_primed", False)
    env.cases.sample = Mock(return_value=((object(),) * 9, {}, None))
    env.operator.side_effect = error_type("Priming device execution failed")
    with pytest.raises(error_type, match="Priming device execution failed"):
        GroupedFFNRuntime(env.torch, "npu:0")
    assert not GroupedFFNRuntime._nnopbase_primed
    env.operator.assert_called_once()


@pytest.mark.parametrize("source", ["native", "allocation", "public", "sample"])
def test_device_failures_never_retry_through_public_operator(monkeypatch, runtime_environment, source):
    env = runtime_environment
    error = RuntimeError("Device execution failed")
    if source == "sample":
        monkeypatch.setattr(GroupedFFNRuntime, "_nnopbase_primed", False)
        env.cases.sample = Mock(side_effect=error)
        with pytest.raises(RuntimeError, match="Device execution failed"):
            GroupedFFNRuntime(env.torch, "npu:0")
        env.operator.assert_not_called()
        return
    runtime = GroupedFFNRuntime(env.torch, "npu:0", graph_enabled=source == "public")
    args = (torch.empty(4, 128), object(), object(), object(), torch.empty(2, 64), *(object(),) * 4)
    if source == "native":
        env.runner._native_runner.side_effect = error
    elif source == "allocation":
        env.torch.empty.side_effect = error
    else:
        env.operator.side_effect = error
    with pytest.raises(RuntimeError, match="Device execution failed"):
        runtime(*args)
    assert env.operator.call_count == (1 if source == "public" else 0)
    assert env.runner._native_runner.call_count == (1 if source == "native" else 0)
