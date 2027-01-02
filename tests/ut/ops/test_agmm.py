# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.ops import agmm
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.ops.linear_op import get_parallel_op
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.utils import AscendDeviceType


@pytest.fixture
def layer():
    with (
        patch.object(agmm, "get_ascend_device_type", return_value=AscendDeviceType.A3),
        patch.object(agmm.torch_npu, "npu_all_gather_base_mm", create=True),
        patch.object(torch.ops.npu, "npu_add_rms_norm_dynamic_quant", create=True),
    ):
        yield SimpleNamespace(
            custom_op=None,
            bias=None,
            gather_output=False,
            tp_size=2,
            input_size_per_partition=256,
            quant_method=SimpleNamespace(quant_method=AscendW8A8DynamicLinearMethod()),
        )


@pytest.mark.parametrize("tp", [1, 2, 3, 4, 8, 16, 32])
def test_supported_tp(layer, tp):
    layer.tp_size = tp
    assert agmm.is_agmm_supported(layer) == (tp in (2, 4, 8))
    with patch.object(torch.ops.npu, "npu_add_rms_norm_dynamic_quant", None):
        assert not agmm.is_agmm_supported(layer)
        layer.quant_method = AscendUnquantizedLinearMethod()
        layer.weight = torch.empty(32, 256, dtype=torch.bfloat16)
        assert agmm.is_agmm_supported(layer) == (tp in (2, 4, 8))


def test_disabled_tp_resolves_to_single_rank(layer):
    layer.custom_op, _, layer.tp_size = get_parallel_op(True, "model.layers.0.self_attn.qkv_proj", layer, "column")
    assert layer.tp_size == 1
    assert not agmm.is_agmm_supported(layer)


@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A5, AscendDeviceType._310P])
def test_unsupported_device(layer, device):
    with patch.object(agmm, "get_ascend_device_type", return_value=device):
        assert not agmm.is_agmm_supported(layer)


def test_projection_requirements(layer):
    layer.weight = torch.empty(32, 256, dtype=torch.float32)
    assert agmm.is_agmm_supported(layer)
    for attr, value in (
        ("input_size_per_partition", 255),
        ("input_size_per_partition", 65535),
        ("custom_op", object()),
        ("gather_output", True),
        ("bias", object()),
        ("requires_unquantized_input", True),
        ("quant_method", AscendUnquantizedLinearMethod()),
    ):
        with patch.object(layer, attr, value, create=True):
            assert not agmm.is_agmm_supported(layer), attr
    with patch.object(agmm.torch_npu, "npu_all_gather_base_mm", None):
        assert not agmm.is_agmm_supported(layer)


def test_only_dynamic_int8_projection(layer):
    class OtherScheme(AscendW8A8DynamicLinearMethod):
        pass

    layer.quant_method.quant_method.act_quant_type = torch.bfloat16
    assert not agmm.is_agmm_supported(layer)
    layer.quant_method.quant_method = OtherScheme()
    assert not agmm.is_agmm_supported(layer)


@pytest.fixture
def mx_layer():
    scheme = SimpleNamespace(input_quant_key=agmm.kMxfp8Dynamic, group_size=32)
    with patch.object(agmm, "all_gather_quant_matmul"):
        yield SimpleNamespace(
            custom_op=None,
            bias=None,
            tp_size=4,
            input_size_per_partition=256,
            quant_method=SimpleNamespace(quant_method=scheme),
        )


@pytest.mark.parametrize("tp", [1, 2, 3, 4, 8, 16, 32])
def test_agmm_v3_supported(mx_layer, tp):
    mx_layer.tp_size = tp
    assert agmm.is_agmm_v3_supported(mx_layer) == (tp in (2, 4, 8, 16))


def test_agmm_v3_projection_requirements(mx_layer):
    scheme = mx_layer.quant_method.quant_method
    with patch.object(agmm, "all_gather_quant_matmul", None):
        assert not agmm.is_agmm_v3_supported(mx_layer)
    for k in (192, 256, 6176, 65472, 65536):
        with patch.object(mx_layer, "input_size_per_partition", k):
            assert agmm.is_agmm_v3_supported(mx_layer) == (k in (256, 65472))
    for obj, attr, value in (
        (mx_layer, "bias", object()),
        (mx_layer, "custom_op", object()),
        (scheme, "group_size", 64),
        (scheme, "input_quant_key", None),
    ):
        with patch.object(obj, attr, value):
            assert not agmm.is_agmm_v3_supported(mx_layer), attr


@pytest.mark.parametrize("rows,expected", [(511, None), (512, 512), (5213, 5213)])
def test_init_agmm_v3_context(rows, expected):
    group = Mock(world_size=4, rank_in_group=1)
    get_comm = group.device_group._get_backend.return_value.get_hccl_comm_name
    get_comm.return_value = "group_name_3"
    with (
        patch.object(agmm, "get_tp_group", return_value=group),
        patch.object(agmm, "CommChannelBuilderManager", create=True) as builder,
    ):
        manager = builder.return_value
        manager.get_hccl_buffer_size.return_value = 2 * 1024**2 + 4 * rows * (6144 + 192)
        assert agmm.init_agmm_v3_context(6144, 512) == expected
        get_comm.assert_called_once_with(1)
        builder.assert_called_once_with(get_comm.return_value)
        if expected is None:
            manager.create_context.assert_not_called()
        else:
            manager.create_context.assert_called_once_with("group_name_3all_gather_matmul")


def test_all_gather_matmul_v3():
    group = Mock()
    x, weight, x_scale, weight_scale, output = (object() for _ in range(5))
    with (
        patch.object(agmm, "get_tp_group", return_value=group),
        patch.object(agmm, "all_gather_quant_matmul", return_value=(output, None, None)) as mm,
    ):
        assert agmm.all_gather_matmul_v3(x, weight, x_scale, weight_scale) is output
        mm.assert_called_once_with(
            x,
            weight,
            group.device_group,
            x1_scale=x_scale,
            x2_scale=weight_scale,
            group_sizes=[1, 1, 32],
            x1_scale_dtype=293,
            x2_scale_dtype=293,
            y_dtype=15,
            comm_mode="aiv_urma",
        )


def test_agmm_with_residual_dispatches_by_layer_name():
    layers = {"first": Mock(), "second": Mock()}
    x, residual, positions = torch.ones(2, 8), torch.zeros(2, 8), torch.arange(3)
    with patch.object(agmm, "get_forward_context") as context:
        context.return_value.no_compile_layers = layers
        for name, layer in layers.items():
            result = agmm.agmm_with_residual(x, residual, positions, name, 4)
            assert result is layer.agmm_with_residual.return_value
            layer.agmm_with_residual.assert_called_once_with(x, residual, positions)


def test_agmm_fake_returns_unpadded_projection_and_local_residual():
    x = torch.empty((512, 16), dtype=torch.bfloat16, device="meta")
    residual = torch.empty_like(x, dtype=torch.float32)
    positions = torch.empty(2047, dtype=torch.long, device="meta")

    output, updated_residual = torch.ops.vllm.agmm_with_residual(x, residual, positions, "attn", 7)

    assert output.shape == (2047, 7)
    assert output.dtype == x.dtype
    assert updated_residual.shape == residual.shape
    assert updated_residual.dtype == residual.dtype


def test_all_gather_matmul():
    group = Mock(world_size=2, rank_in_group=1)
    get_comm = group.device_group._get_backend.return_value.get_hccl_comm_name
    get_comm.side_effect = ["original", "restored"]
    x = torch.ones(4, 256, dtype=torch.int8)
    scale = torch.ones(4)
    output = torch.zeros(8, 8, dtype=torch.bfloat16)
    with (
        patch.object(agmm, "get_tp_group", return_value=group),
        patch.object(agmm.torch_npu, "npu_all_gather_base_mm", return_value=(output, None), create=True) as mm,
    ):
        for value, comm in enumerate(("original", "restored"), start=1):
            weight = torch.full((256, 8), value, dtype=torch.int8)
            weight_scale = torch.full((8,), float(value))
            assert agmm.all_gather_matmul(x, weight, scale, weight_scale) is output
            get_comm.assert_called_with(1)
            assert mm.call_args.args == (x, weight, comm, 2)
            kwargs = mm.call_args.kwargs
            torch.testing.assert_close(kwargs["x1_scale"], scale[:, None])
            torch.testing.assert_close(kwargs["x2_scale"], weight_scale[None, :])
            assert kwargs["gather_output"] and kwargs["comm_mode"] == "aiv"
            assert kwargs["output_dtype"] == torch.bfloat16


def test_agmm_with_input_uses_active_group():
    group = Mock(world_size=4, rank_in_group=2)
    get_comm = group.device_group._get_backend.return_value.get_hccl_comm_name
    get_comm.side_effect = ["first", "restored"]
    x = torch.arange(12, dtype=torch.bfloat16).view(2, 6)[:, ::2]
    weight = torch.ones(3, 5, dtype=x.dtype)
    gathered = x.repeat(group.world_size, 1)
    projected = gathered @ weight
    with patch.object(agmm.torch_npu, "npu_all_gather_quant_mm", create=True) as op:
        op.return_value = projected, gathered, None
        for comm in ("first", "restored"):
            output, inputs = agmm.all_gather_matmul_with_input(x, weight, group)
            assert output is projected and inputs is gathered
            get_comm.assert_called_with(group.rank_in_group)
            local, matrix, name, size = op.call_args.args
            assert local.is_contiguous() and matrix is weight
            torch.testing.assert_close(local, x)
            assert (name, size) == (comm, group.world_size)
            assert op.call_args.kwargs == {"gather_output": True, "comm_mode": "ai_cpu"}
        assert op.call_count == 2


def test_agmm_with_input_capability():
    with patch.object(agmm.torch_npu, "npu_all_gather_quant_mm", create=True):
        assert all(agmm.supports_agmm_with_input(size) for size in (2, 4, 8, 64))
        assert not any(agmm.supports_agmm_with_input(size) for size in (1, 3, 128))
    with patch.object(agmm.torch_npu, "npu_all_gather_quant_mm", None, create=True):
        assert not agmm.supports_agmm_with_input(2)
