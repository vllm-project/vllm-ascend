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


@pytest.mark.parametrize("cube_core_num", [28, 32, 36])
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
    with (
        patch.object(deepgemm, "import_module", side_effect=error) as load,
        patch.object(deepgemm, "supports_flashinfer_mega_mhc", return_value=False),
    ):
        assert not deepgemm.supports_deepgemm_mega_mhc()
        with pytest.raises(RuntimeError, match="requires an installed DeepGEMM-Ascend package"):
            deepgemm.load_deepgemm()
    load.assert_called_once_with("deep_gemm")


def test_megamhc_unavailable_when_package_lacks_kernel(clear_deepgemm_cache, a5_npu):
    with (
        patch.object(deepgemm, "import_module", return_value=ModuleType("deep_gemm")),
        patch.object(deepgemm, "supports_flashinfer_mega_mhc", return_value=False),
    ):
        assert not deepgemm.supports_deepgemm_mega_mhc()


@pytest.mark.parametrize("has_flashinfer", [False, True])
def test_megamhc_28core_falls_back_to_flashinfer_when_deepgemm_is_32core_only(
    clear_deepgemm_cache, a5_npu, has_flashinfer
):
    a5_npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=28)
    module = SimpleNamespace(mega_mhc=MagicMock(), _C=SimpleNamespace(_mega_mhc_supported_ai_cores=(32,)))
    with (
        patch.object(deepgemm, "import_module", return_value=module),
        patch.object(deepgemm, "supports_flashinfer_mega_mhc", return_value=has_flashinfer),
    ):
        assert deepgemm.supports_deepgemm_mega_mhc() is has_flashinfer


@pytest.mark.parametrize(("rows", "expected_col_stride"), [(1, 4), (4, 4), (5, 8), (12, 12), (72, 72)])
def test_new_qkv_inputs_uses_4_aligned_col_stride_and_row_scale(rows, expected_col_stride):
    x = torch.empty((rows, 2048), dtype=torch.bfloat16)
    activation, gemm_scale = adapter._new_qkv_inputs(x)
    assert activation.shape == (rows, 2048)
    assert gemm_scale.shape == (rows, 32)
    assert gemm_scale.stride() == (1, expected_col_stride)

    row_act, row_scale = adapter._new_qkv_inputs(x, row_scale=True)
    assert row_act.shape == (rows, 2048)
    assert row_scale.shape == (rows, 32)
    assert row_scale.is_contiguous()


@pytest.mark.parametrize(("rows", "expect_zero_copy"), [(12, True), (5, False)])
def test_flashinfer_megamhc_zero_copy_col_sf_and_non_aligned_fallback(rows, expect_zero_copy):
    hidden = 2048
    args = (
        torch.empty((rows, hidden), dtype=torch.bfloat16),
        torch.empty((rows, 4, hidden), dtype=torch.bfloat16),
        torch.empty((rows, 4)),
        torch.empty((rows, 4)),
        torch.empty((rows, 4, 4)),
        torch.empty((24, 4 * hidden)),
        torch.empty((3,)),
        torch.empty((24,)),
        torch.empty((hidden,), dtype=torch.bfloat16),
        1e-6,
        1e-6,
        20,
    )
    activation, gemm_scale = adapter._new_qkv_inputs(args[0])
    gemm_scale.zero_()
    captured = {}

    def fake_launch(*launch_args):
        outputs = launch_args[-1]
        sf_storage = outputs[-1]
        captured["sf_layout"] = launch_args[-4]
        captured["sf_storage"] = sf_storage
        sf_storage.copy_(torch.arange(sf_storage.numel(), dtype=torch.int16).view_as(sf_storage))

    ext = SimpleNamespace(launch=MagicMock(side_effect=fake_launch))
    with (
        patch.object(adapter, "supports_flashinfer_mega_mhc", return_value=True),
        patch.object(adapter, "get_npu_cube_core_num", return_value=28),
        patch.object(adapter, "_load_flashinfer_mega_mhc", return_value=ext),
    ):
        adapter.mega_mhc_into(*args, out_fp8=activation, out_gemm_scale=gemm_scale)

    ext.launch.assert_called_once()
    assert captured["sf_layout"] == "col"
    sf_storage = captured["sf_storage"]
    assert sf_storage.is_contiguous()
    if expect_zero_copy:
        assert sf_storage.data_ptr() == gemm_scale.data_ptr()
    else:
        assert sf_storage.data_ptr() != gemm_scale.data_ptr()
    expected = sf_storage[:, :rows].transpose(0, 1)
    assert torch.equal(gemm_scale, expected)


def test_mega_mhc_qkv_row_scale_forwards_contiguous_out_scale():
    args = inputs("cpu")
    dependency = MagicMock()
    with patch.object(adapter, "load_deepgemm", return_value=dependency):
        *_, activation, scale = adapter.mega_mhc_qkv(*args, row_scale=True)
    call = dependency.mega_mhc.call_args
    assert call.kwargs["y_fp8"] is activation
    assert call.kwargs["y_routed_sf"] is scale
    assert call.kwargs["y_gemm_sf"] is None
    assert scale.is_contiguous()
