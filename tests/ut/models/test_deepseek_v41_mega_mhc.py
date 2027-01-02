# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import mega_mhc as adapter
from vllm_ascend.third_party import deepgemm


def inputs(device, *, tokens=2, hidden=1024):
    routes = 4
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
    with (
        patch.object(adapter, "use_flashinfer_mega_mhc", return_value=False),
        patch.object(adapter, "load_deepgemm", return_value=dependency),
    ):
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
    with (
        patch.object(adapter, "use_flashinfer_mega_mhc", return_value=False),
        patch.object(adapter, "load_deepgemm", return_value=dependency),
    ):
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
    caches = (
        deepgemm._deepgemm_module_name,
        deepgemm._get_deepgemm,
        deepgemm.load_deepgemm_for_flashmla,
        adapter._get_flashinfer_mega_mhc,
        adapter._resolve_mega_mhc_backend,
    )
    for fn in caches:
        fn.cache_clear()
    yield
    for fn in caches:
        fn.cache_clear()


@pytest.fixture
def a5_npu():
    with (
        patch.object(deepgemm, "get_current_hardware_profile") as dg_profile,
        patch.object(adapter, "get_current_hardware_profile") as mhc_profile,
        patch.object(torch, "npu", create=True) as npu,
    ):
        dg_profile.return_value.supports.return_value = True
        mhc_profile.return_value.supports.return_value = True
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
    assert a5_npu.get_device_properties.call_args_list[0].args == (3,)


def test_megamhc_skips_non_a5_before_query_or_import(clear_deepgemm_cache):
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


@pytest.mark.parametrize("error", [AttributeError("no npu"), RuntimeError("no device")])
def test_megamhc_returns_false_when_device_properties_fail(clear_deepgemm_cache, a5_npu, error):
    a5_npu.get_device_properties.side_effect = error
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


@pytest.mark.parametrize(
    ("deepep", "has_fi", "has_dg", "expected"),
    [
        (True, True, True, "flashinfer"),
        (True, True, False, "flashinfer"),
        (True, False, True, None),
        (False, True, True, "deepgemm"),
        (False, True, False, None),
        (False, False, False, None),
    ],
)
def test_resolve_mega_mhc_backend_by_moe_backend(clear_deepgemm_cache, a5_npu, deepep, has_fi, has_dg, expected):
    with (
        patch.object(adapter, "is_deepep_mega_moe_requested", return_value=deepep),
        patch.object(adapter, "_get_flashinfer_mega_mhc", return_value=MagicMock() if has_fi else None),
        patch.object(adapter, "supports_deepgemm_mega_mhc", return_value=has_dg),
    ):
        assert adapter.resolve_mega_mhc_backend() == expected
        assert adapter.supports_mega_mhc() is (expected is not None)
        assert adapter.use_flashinfer_mega_mhc() is (expected == "flashinfer")
    a5_npu.get_device_properties.assert_not_called()


@pytest.mark.parametrize("supports_mhc_cap", [True, False])
def test_resolve_mega_mhc_flashinfer_checks_a5_capability(clear_deepgemm_cache, supports_mhc_cap):
    profile = MagicMock()
    profile.supports.return_value = supports_mhc_cap
    with (
        patch.object(adapter, "get_current_hardware_profile", return_value=profile),
        patch.object(adapter, "is_deepep_mega_moe_requested", return_value=True),
        patch.object(adapter, "_get_flashinfer_mega_mhc", return_value=MagicMock()) as get_fi,
        patch.object(adapter, "supports_deepgemm_mega_mhc") as has_dg,
    ):
        expected = "flashinfer" if supports_mhc_cap else None
        assert adapter.resolve_mega_mhc_backend() == expected
    profile.supports.assert_called_once_with(adapter.HardwareCapability.DEEPGEMM_MEGA_MHC)
    has_dg.assert_not_called()
    if supports_mhc_cap:
        get_fi.assert_called_once_with()
    else:
        get_fi.assert_not_called()


def test_resolve_mega_mhc_backend_tracks_deepep_config_changes(clear_deepgemm_cache, a5_npu):
    requested = [False]
    with (
        patch.object(adapter, "is_deepep_mega_moe_requested", side_effect=lambda: requested[0]),
        patch.object(adapter, "_get_flashinfer_mega_mhc", return_value=MagicMock()),
        patch.object(adapter, "supports_deepgemm_mega_mhc", return_value=True),
    ):
        assert adapter.resolve_mega_mhc_backend() == "deepgemm"
        requested[0] = True
        assert adapter.resolve_mega_mhc_backend() == "flashinfer"


def test_flashinfer_probe_skips_import_when_package_missing(clear_deepgemm_cache):
    with (
        patch.object(adapter, "find_spec", return_value=None) as find_spec,
        patch.object(adapter, "import_module") as load,
    ):
        assert adapter._get_flashinfer_mega_mhc() is None
        with pytest.raises(RuntimeError, match="flashinfer.deepseek_v4_1.mega_mhc"):
            adapter.load_flashinfer_mega_mhc()
    find_spec.assert_called_once_with("flashinfer")
    load.assert_not_called()


@pytest.mark.parametrize(
    "import_kwargs",
    [
        {"side_effect": ModuleNotFoundError(name="flashinfer.deepseek_v4_1")},
        {"side_effect": OSError("missing shared library")},
        {"return_value": ModuleType("flashinfer.deepseek_v4_1")},
    ],
)
def test_flashinfer_probe_returns_none_when_kernel_unavailable(clear_deepgemm_cache, import_kwargs):
    with (
        patch.object(adapter, "find_spec", return_value=object()),
        patch.object(adapter, "import_module", **import_kwargs) as load,
    ):
        assert adapter._get_flashinfer_mega_mhc() is None
    load.assert_called_once_with("flashinfer.deepseek_v4_1")


@pytest.fixture
def flashinfer_op():
    op = MagicMock()
    with (
        patch.object(adapter, "use_flashinfer_mega_mhc", return_value=True),
        patch.object(adapter, "load_flashinfer_mega_mhc", return_value=op),
        patch.object(adapter, "load_deepgemm") as deep_gemm,
        patch.object(adapter, "_load_deepgemm_pod") as pod,
    ):
        yield op
        deep_gemm.assert_not_called()
        pod.assert_not_called()


@pytest.mark.parametrize("mode", ["bf16", "fp8", "fp4"])
def test_flashinfer_direct_outputs(flashinfer_op, mode):
    rows, hidden = 5, 2048
    args = (*inputs("cpu", tokens=rows, hidden=hidden)[:9], 1e-6, 2e-6, 17)
    destinations: dict[str, torch.Tensor] = {}
    if mode != "bf16":
        destinations["out_fp8"] = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn)
        destinations["out_scale"] = torch.empty((rows, hidden // 64), dtype=torch.int16)
    emit_fp4 = mode == "fp4"
    if emit_fp4:
        packed = torch.empty((rows, hidden // 2), dtype=torch.int8)
        scales = torch.empty((rows, hidden // 64), dtype=torch.int16)
        destinations["out_fp4"] = packed
        destinations["out_fp4_scale"] = scales

    residual, y, post, comb, pre = adapter.mega_mhc_into(*args, **destinations)
    flashinfer_op.assert_called_once()
    kwargs = flashinfer_op.call_args.kwargs
    out = kwargs["out"]
    assert kwargs["y_bf16"] is True
    assert kwargs["y_fp8"] is (mode != "bf16")
    assert kwargs["y_fp4"] is emit_fp4
    assert kwargs["y_sf_layout"] == kwargs["y_fp4_sf_layout"] == "row"
    assert len(out) == (9 if emit_fp4 else 7)
    assert out[0] is residual and out[2] is comb and out[3] is y and out[4] is pre
    assert out[1].data_ptr() == post.data_ptr() and out[1].shape == (rows, 4, 1)
    if emit_fp4:
        assert out[7].dtype == torch.int8 and out[7].data_ptr() == packed.data_ptr()
        assert out[8].dtype == torch.int16 and out[8].data_ptr() == scales.data_ptr()


def test_flashinfer_qkv_scale_view_matches_fake(flashinfer_op):
    args = inputs("cpu", tokens=5, hidden=2048)
    *_, activation, scale = adapter.mega_mhc_qkv(*args)
    *_, fake_scale = adapter.mega_mhc_qkv(*inputs("meta", tokens=5, hidden=2048))
    kwargs = flashinfer_op.call_args.kwargs
    storage = kwargs["out"][6]
    assert kwargs["y_sf_layout"] == "col" and kwargs["out"][5] is activation
    assert storage.is_contiguous() and storage.shape == (8, 32) and storage.data_ptr() == scale.data_ptr()
    assert scale.shape == fake_scale.shape == (5, 32) and scale.stride() == fake_scale.stride() == (1, 8)
    storage.view(-1)[25] = 7
    assert scale[1, 3].item() == 7


def test_flashinfer_qkv_scale_rejects_mismatched_stride(flashinfer_op):
    args = inputs("cpu", tokens=5, hidden=2048)
    activation = torch.empty((5, 2048), dtype=torch.float8_e4m3fn)
    bad_scale = torch.empty_strided((5, 32), (1, 32), dtype=torch.int16)
    with pytest.raises(ValueError, match="stride"):
        adapter.mega_mhc_into(*args, out_fp8=activation, out_gemm_scale=bad_scale)
    flashinfer_op.assert_not_called()


def test_non_flashinfer_path_keeps_deepgemm_pod_and_gemm_alignment():
    args = inputs("cpu", tokens=5, hidden=2048)
    packed, scales = torch.empty((5, 1024), dtype=torch.int8), torch.empty((5, 32), dtype=torch.int16)
    with (
        patch.object(adapter, "use_flashinfer_mega_mhc", return_value=False),
        patch.object(adapter, "load_flashinfer_mega_mhc") as fi_load,
        patch.object(adapter, "_load_deepgemm_pod") as pod,
    ):
        fp8, gemm_scale = adapter._new_qkv_inputs(args[0])
        assert gemm_scale.stride() == (1, 32)
        adapter.mega_mhc_into(*args, out_fp8=fp8, out_gemm_scale=gemm_scale, out_fp4=packed, out_fp4_scale=scales)
    fi_load.assert_not_called()
    assert pod.return_value.mega_mhc.call_args.kwargs["y_fp4"] is packed


@pytest.mark.parametrize("use_fi", [False, True], ids=["deepgemm", "flashinfer"])
def test_mega_mhc_qkv_resolves_backend_once(use_fi):
    args = inputs("cpu", tokens=5, hidden=2048)
    op = MagicMock()
    dependency = MagicMock()
    with (
        patch.object(adapter, "use_flashinfer_mega_mhc", return_value=use_fi) as resolve,
        patch.object(adapter, "load_flashinfer_mega_mhc", return_value=op),
        patch.object(adapter, "load_deepgemm", return_value=dependency),
    ):
        adapter.mega_mhc_qkv(*args)
    resolve.assert_called_once_with()
    if use_fi:
        op.assert_called_once()
        dependency.mega_mhc.assert_not_called()
    else:
        dependency.mega_mhc.assert_called_once()
        op.assert_not_called()
