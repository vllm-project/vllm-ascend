# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import mega_mhc as adapter
from vllm_ascend.third_party import deepgemm


def inputs(device):
    tokens, routes, hidden = 2, 4, 1024
    return (
        torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device),
        torch.empty((tokens, routes, hidden), dtype=torch.bfloat16, device=device),
        torch.empty((tokens, routes), device=device),
        torch.empty((tokens, routes), device=device),
        torch.empty((tokens, routes, routes), device=device),
        torch.empty((24, routes * hidden), device=device),
        torch.empty((3,), device=device),
        torch.empty((24,), device=device),
        torch.empty((hidden,), dtype=torch.bfloat16, device=device),
        1e-6,
        1e-6,
        20,
    )


def test_meta_outputs_do_not_load_the_extension():
    args = inputs("meta")
    with patch.object(adapter, "load_deepgemm") as load:
        outputs = adapter.mega_mhc(*args)
    assert len(outputs) == 5
    for result, reference in zip(outputs, (args[1], args[0], args[3], args[4], args[2]), strict=True):
        assert result.shape == reference.shape
        assert result.dtype == reference.dtype
        assert result.device == reference.device
    load.assert_not_called()


def test_bf16_outputs_share_the_native_destination_buffers():
    args = inputs("cpu")
    dependency = MagicMock()
    with patch.object(adapter, "load_deepgemm", return_value=dependency):
        residual, y, post, comb, pre = adapter.mega_mhc(*args)
    dependency.mega_mhc.assert_called_once()
    call = dependency.mega_mhc.call_args
    new_residual, new_pre, new_post, new_comb = call.args[-4:]
    assert new_residual is residual
    assert new_pre.data_ptr() == pre.data_ptr()
    assert new_post.data_ptr() == post.data_ptr()
    assert new_comb is comb
    assert call.kwargs["y_bf16"] is y
    assert call.kwargs["y_fp8"] is None
    assert call.kwargs["y_routed_sf"] is None
    assert call.kwargs["y_gemm_sf"] is None


@pytest.mark.parametrize("gemm_layout", [False, True], ids=["routed", "gemm"])
def test_direct_fp8_outputs_use_caller_destinations(gemm_layout):
    args = inputs("cpu")
    activation = torch.empty(args[0].shape, dtype=torch.float8_e4m3fn)
    rows, hidden = args[0].shape
    shape = (rows, hidden // 64)
    if gemm_layout:
        scale = torch.empty_strided(shape, (1, 4), dtype=torch.int16)
        destinations = {"out_gemm_scale": scale}
    else:
        scale = torch.empty(shape, dtype=torch.int16)
        destinations = {"out_scale": scale}
    dependency = MagicMock()
    with patch.object(adapter, "load_deepgemm", return_value=dependency):
        _, y, _, _, _ = adapter.mega_mhc_into(*args, out_fp8=activation, **destinations)
    call = dependency.mega_mhc.call_args
    assert call.kwargs["y_bf16"] is y
    assert call.kwargs["y_fp8"] is activation
    assert call.kwargs["y_routed_sf"] is (None if gemm_layout else scale)
    assert call.kwargs["y_gemm_sf"] is (scale if gemm_layout else None)


def test_direct_fp8_outputs_require_both_destinations():
    args = inputs("cpu")
    activation = torch.empty(args[0].shape, dtype=torch.float8_e4m3fn)
    with (
        patch.object(adapter, "load_deepgemm") as load,
        pytest.raises(ValueError, match="both activation and scale"),
    ):
        adapter.mega_mhc_into(*args, out_fp8=activation)
    load.assert_not_called()


def test_direct_fp8_outputs_reject_two_scale_layouts():
    args = inputs("cpu")
    activation = torch.empty(args[0].shape, dtype=torch.float8_e4m3fn)
    rows, hidden = args[0].shape
    shape = (rows, hidden // 64)
    routed_scale = torch.empty(shape, dtype=torch.int16)
    gemm_scale = torch.empty_strided(shape, (1, 4), dtype=torch.int16)
    with (
        patch.object(adapter, "load_deepgemm") as load,
        pytest.raises(ValueError, match="only one scale destination"),
    ):
        adapter.mega_mhc_into(*args, out_fp8=activation, out_scale=routed_scale, out_gemm_scale=gemm_scale)
    load.assert_not_called()


def test_standard_fp8_and_fp4_outputs_use_caller_destinations():
    args = inputs("cpu")
    rows, hidden = args[0].shape
    activation = torch.empty(args[0].shape, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, hidden // 64), dtype=torch.int16)
    fp4 = torch.empty((rows, hidden // 2), dtype=torch.int8)
    fp4_scale = torch.empty((rows, hidden // 64), dtype=torch.int16)
    dependency = MagicMock()
    with (
        patch.object(adapter, "load_deepgemm", return_value=dependency),
        patch.object(adapter, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
    ):
        _, y, _, _, _ = adapter.mega_mhc_into(
            *args, out_fp8=activation, out_scale=scale, out_fp4=fp4, out_fp4_scale=fp4_scale
        )
    call = dependency.mega_mhc.call_args
    assert call.kwargs["y_bf16"] is y
    assert call.kwargs["y_fp8"] is activation
    assert call.kwargs["y_routed_sf"] is scale
    assert call.kwargs["y_gemm_sf"] is None
    assert call.kwargs["y_fp4"] is fp4
    assert call.kwargs["y_fp4_routed_sf"] is fp4_scale
    assert "fp8_scale_alg" not in call.kwargs


def test_standard_fp8_and_fp4_forwards_fp8_scale_alg():
    args = inputs("cpu")
    rows, hidden = args[0].shape
    activation = torch.empty(args[0].shape, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, hidden // 64), dtype=torch.int16)
    fp4 = torch.empty((rows, hidden // 2), dtype=torch.int8)
    fp4_scale = torch.empty((rows, hidden // 64), dtype=torch.int16)
    dependency = MagicMock()
    with (
        patch.object(adapter, "load_deepgemm", return_value=dependency),
        patch.object(adapter, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
    ):
        adapter.mega_mhc_into(
            *args,
            out_fp8=activation,
            out_scale=scale,
            out_fp4=fp4,
            out_fp4_scale=fp4_scale,
            fp8_scale_alg=0,
        )
    call = dependency.mega_mhc.call_args
    assert call.kwargs["fp8_scale_alg"] == 0


def test_standard_fp4_only_output_allows_missing_fp8():
    args = inputs("cpu")
    rows, hidden = args[0].shape
    fp4 = torch.empty((rows, hidden // 2), dtype=torch.int8)
    fp4_scale = torch.empty((rows, hidden // 64), dtype=torch.int16)
    dependency = MagicMock()
    with (
        patch.object(adapter, "load_deepgemm", return_value=dependency),
        patch.object(adapter, "is_optimized_deepgemm_mega_moe_requested", return_value=False),
    ):
        adapter.mega_mhc_into(*args, out_fp4=fp4, out_fp4_scale=fp4_scale, fp8_scale_alg=0)
    call = dependency.mega_mhc.call_args
    assert call.kwargs["y_fp8"] is None
    assert call.kwargs["y_routed_sf"] is None
    assert call.kwargs["y_gemm_sf"] is None
    assert call.kwargs["y_fp4"] is fp4
    assert call.kwargs["y_fp4_routed_sf"] is fp4_scale
    assert "fp8_scale_alg" not in call.kwargs


def test_pod_fp4_outputs_keep_pod_argument_names():
    args = inputs("cpu")
    rows, hidden = args[0].shape
    activation = torch.empty(args[0].shape, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows, hidden // 64), dtype=torch.int16)
    fp4 = torch.empty((rows, hidden // 2), dtype=torch.int8)
    fp4_scale = torch.empty((rows, hidden // 64), dtype=torch.int16)
    pod = MagicMock()
    with (
        patch.object(adapter, "load_deepgemm") as standard,
        patch.object(adapter, "_load_deepgemm_pod", return_value=pod),
        patch.object(adapter, "is_optimized_deepgemm_mega_moe_requested", return_value=True),
    ):
        adapter.mega_mhc_into(
            *args,
            out_fp8=activation,
            out_scale=scale,
            out_fp4=fp4,
            out_fp4_scale=fp4_scale,
            fp8_scale_alg=0,
        )
    standard.assert_not_called()
    call = pod.mega_mhc.call_args
    assert call.kwargs["y_fp8"] is activation
    assert call.kwargs["y_fp8_routed_sf"] is scale
    assert call.kwargs["y_fp8_gemm_sf"] is None
    assert call.kwargs["y_fp4"] is fp4
    assert call.kwargs["y_routed_sf"] is fp4_scale
    assert "fp8_scale_alg" not in call.kwargs


@pytest.mark.parametrize("missing", ["fp4", "fp4_scale"])
def test_fp4_outputs_require_both_destinations(missing):
    args = inputs("cpu")
    rows, hidden = args[0].shape
    fp4 = torch.empty((rows, hidden // 2), dtype=torch.int8)
    fp4_scale = torch.empty((rows, hidden // 64), dtype=torch.int16)
    if missing == "fp4":
        fp4 = None
    else:
        fp4_scale = None
    with (
        patch.object(adapter, "load_deepgemm") as load,
        pytest.raises(ValueError, match="both activation and scale"),
    ):
        adapter.mega_mhc_into(*args, out_fp4=fp4, out_fp4_scale=fp4_scale)
    load.assert_not_called()


@pytest.fixture
def clear_deepgemm_cache():
    deepgemm._get_deepgemm.cache_clear()
    yield
    deepgemm._get_deepgemm.cache_clear()


@pytest.fixture
def a5_npu():
    with (
        patch.object(deepgemm, "get_current_hardware_profile") as profile,
        patch.object(torch, "npu", create=True) as npu,
    ):
        profile.return_value.supports.return_value = True
        npu.current_device.return_value = 3
        npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=32)
        yield npu


@pytest.mark.parametrize("cube_core_num", [32, 36])
def test_external_megamhc_package_is_loaded_once(clear_deepgemm_cache, a5_npu, cube_core_num):
    a5_npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=cube_core_num)
    module = SimpleNamespace(mega_mhc=MagicMock())
    with patch.object(deepgemm, "import_module", return_value=module) as load:
        assert deepgemm.supports_deepgemm_mega_mhc()
        assert deepgemm.load_deepgemm() is module
    load.assert_called_once_with("deep_gemm")
    a5_npu.get_device_properties.assert_called_once_with(3)


def test_megamhc_skips_non_a5_before_query_or_import():
    with (
        patch.object(deepgemm, "get_current_hardware_profile") as profile,
        patch.object(torch, "npu", create=True) as npu,
        patch.object(deepgemm, "import_module") as load,
    ):
        profile.return_value.supports.return_value = False
        assert not deepgemm.supports_deepgemm_mega_mhc()
    profile.return_value.supports.assert_called_once_with(deepgemm.HardwareCapability.DEEPGEMM_MEGA_MHC)
    npu.get_device_properties.assert_not_called()
    load.assert_not_called()


@pytest.mark.parametrize("properties", [SimpleNamespace(cube_core_num=24), SimpleNamespace()])
def test_megamhc_skips_incompatible_a5_before_import(clear_deepgemm_cache, a5_npu, properties):
    a5_npu.get_device_properties.return_value = properties
    with patch.object(deepgemm, "import_module") as load:
        assert not deepgemm.supports_deepgemm_mega_mhc()
    load.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError(name="deep_gemm"),
        ModuleNotFoundError(name="tilelang"),
        ImportError("undefined symbol"),
        OSError("missing shared library"),
        RuntimeError("extension initialization failed"),
    ],
)
def test_megamhc_unavailable_when_package_import_fails(clear_deepgemm_cache, a5_npu, error):
    with patch.object(deepgemm, "import_module", side_effect=error) as load:
        assert not deepgemm.supports_deepgemm_mega_mhc()
        with pytest.raises(RuntimeError, match="requires an installed DeepGEMM-Ascend package"):
            deepgemm.load_deepgemm()
    load.assert_called_once_with("deep_gemm")


def test_megamhc_unavailable_when_package_lacks_kernel(clear_deepgemm_cache, a5_npu):
    with patch.object(deepgemm, "import_module", return_value=ModuleType("deep_gemm")):
        assert not deepgemm.supports_deepgemm_mega_mhc()
