# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import mega_mhc as adapter
from vllm_ascend.third_party import deepgemm, flashinfer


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
        deepgemm._get_deepgemm,
        deepgemm._load_external_deepgemm,
        deepgemm.load_deepgemm_for_flashmla,
        deepgemm.load_deepgemm_mega_gate,
        deepgemm.load_flashinfer_mega_mhc,
    )
    for fn in caches:
        fn.cache_clear()
    yield
    for fn in caches:
        fn.cache_clear()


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
    with (
        patch("vllm_ascend.ascend_config.is_deepep_mega_moe_requested", return_value=False),
        patch.object(deepgemm, "import_module", return_value=module) as load,
    ):
        assert deepgemm.resolve_mega_mhc_backend() == "deepgemm"
        assert deepgemm.supports_deepgemm_mega_mhc()
        assert deepgemm.load_deepgemm() is module
    load.assert_called_once_with("deep_gemm")
    assert a5_npu.get_device_properties.call_args_list[0].args == (3,)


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
        patch("vllm_ascend.ascend_config.is_deepep_mega_moe_requested", return_value=False),
        patch.object(deepgemm, "_has_flashinfer_mega_mhc", return_value=False),
        patch.object(deepgemm, "import_module", side_effect=error) as load,
    ):
        assert not deepgemm.supports_deepgemm_mega_mhc()
        with pytest.raises(RuntimeError, match="requires an installed DeepGEMM-Ascend package"):
            deepgemm.load_deepgemm()
    load.assert_called_once_with("deep_gemm")


def test_megamhc_unavailable_when_package_lacks_kernel(clear_deepgemm_cache, a5_npu):
    with (
        patch("vllm_ascend.ascend_config.is_deepep_mega_moe_requested", return_value=False),
        patch.object(deepgemm, "_has_flashinfer_mega_mhc", return_value=False),
        patch.object(deepgemm, "import_module", return_value=ModuleType("deep_gemm")),
    ):
        assert not deepgemm.supports_deepgemm_mega_mhc()


@pytest.mark.parametrize("cube_core_num", [32, 36])
@pytest.mark.parametrize(
    ("deepep_requested", "has_flashinfer", "has_deepgemm", "expected"),
    [
        (True, True, True, "flashinfer"),
        (True, True, False, "flashinfer"),
        (True, False, True, "deepgemm"),
        (True, False, False, None),
        (False, True, True, "deepgemm"),
        (False, True, False, "flashinfer"),
        (False, False, True, "deepgemm"),
        (False, False, False, None),
    ],
)
def test_resolve_mega_mhc_backend_32_36_core_peer_selection(
    clear_deepgemm_cache, a5_npu, cube_core_num, deepep_requested, has_flashinfer, has_deepgemm, expected
):
    a5_npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=cube_core_num)
    dg_mod = SimpleNamespace(mega_mhc=MagicMock()) if has_deepgemm else None
    with (
        patch("vllm_ascend.ascend_config.is_deepep_mega_moe_requested", return_value=deepep_requested),
        patch.object(deepgemm, "_has_flashinfer_mega_mhc", return_value=has_flashinfer),
        patch.object(deepgemm, "_get_deepgemm", return_value=dg_mod),
    ):
        assert deepgemm.resolve_mega_mhc_backend() == expected
        assert deepgemm.use_flashinfer_mega_mhc() is (expected == "flashinfer")
        assert deepgemm.supports_deepgemm_mega_mhc() is (expected is not None)


@pytest.mark.parametrize(
    ("allow_alias", "shadowed", "expected"),
    [(True, False, "deep_gemm"), (True, True, None), (False, False, None)],
)
def test_legacy_ascend_distribution_alias_is_opt_in(a5_npu, allow_alias, shadowed, expected):
    wheel = MagicMock()
    wheel.locate_file.return_value = "wheel/deep_gemm/__init__.py"
    spec = SimpleNamespace(origin="other/deep_gemm/__init__.py" if shadowed else wheel.locate_file.return_value)
    deepgemm._deepgemm_module_name.cache_clear()
    try:
        with (
            patch.object(deepgemm, "find_spec", side_effect=[None, spec]),
            patch.object(deepgemm, "distribution", side_effect=[deepgemm.PackageNotFoundError(), wheel]) as dist,
        ):
            assert deepgemm._deepgemm_module_name(allow_ascend_alias=allow_alias) == expected
            assert dist.call_count == (2 if allow_alias else 1)
            if allow_alias:
                dist.assert_called_with("deep-gemm")
    finally:
        deepgemm._deepgemm_module_name.cache_clear()


@pytest.mark.parametrize("cores", [28, 32, 36])
@pytest.mark.parametrize(
    ("attrs", "ok_on_28", "ok_on_32_36"),
    [
        ({"get_npu_arch": lambda: "950", "bf16_mega_gate": lambda *a, **kw: None}, True, True),
        ({"get_npu_arch": lambda: "950"}, False, False),
        ({"bf16_mega_gate": lambda *a, **kw: None}, False, True),
    ],
    ids=["ascend-gate-only", "missing-gate", "missing-npu-arch"],
)
def test_mega_gate_loads_ascend_deepgemm_without_flashmla_coupling(
    clear_deepgemm_cache, a5_npu, cores, attrs, ok_on_28, ok_on_32_36
):
    a5_npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=cores)
    module = SimpleNamespace(**attrs)
    expected_ok = ok_on_28 if cores == 28 else ok_on_32_36
    with patch.object(deepgemm, "_load_external_deepgemm", return_value=module) as load:
        if expected_ok:
            assert deepgemm.load_deepgemm_mega_gate() is attrs["bf16_mega_gate"]
            load.assert_called_once_with(allow_ascend_alias=True, include_flashmla_cache=False)
            assert deepgemm.load_deepgemm_for_flashmla() is module
            load.assert_called_with(allow_ascend_alias=False, include_flashmla_cache=True)
        else:
            with pytest.raises(RuntimeError, match="bf16_mega_gate"):
                deepgemm.load_deepgemm_mega_gate()
            load.assert_called_once_with(allow_ascend_alias=True, include_flashmla_cache=False)


def test_28core_requires_public_flashinfer_even_if_deepgemm_is_installed(clear_deepgemm_cache, a5_npu):
    a5_npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=28)

    def mega_mhc(
        *args,
        sinkhorn_iters,
        rmsnorm_eps,
        hc_norm_eps,
        hc_pre_eps,
        hc_post_scale,
        sinkhorn_eps,
        rmsnorm_scale,
        y_sf_layout,
        y_bf16,
        y_fp8,
        y_fp4,
        y_fp4_sf_layout,
        out,
    ):
        pass

    with patch.object(flashinfer, "import_module", return_value=SimpleNamespace(mega_mhc=mega_mhc)) as load:
        assert deepgemm.supports_deepgemm_mega_mhc()
        assert deepgemm.load_flashinfer_mega_mhc() is mega_mhc
    load.assert_called_once_with("flashinfer.deepseek_v4_1")


@pytest.mark.parametrize("missing", [False, True], ids=["pre-mxfp4", "missing"])
def test_28core_fails_early_without_flashinfer_mxfp4(clear_deepgemm_cache, a5_npu, missing):
    a5_npu.get_device_properties.return_value = SimpleNamespace(cube_core_num=28)
    old_module = SimpleNamespace(mega_mhc=lambda *args, out=None: None)
    with (
        patch.object(
            flashinfer, "import_module", return_value=old_module, side_effect=ImportError if missing else None
        ),
        pytest.raises(RuntimeError, match="mega_mhc" if missing else "y_fp4"),
    ):
        deepgemm.supports_deepgemm_mega_mhc()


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


@pytest.mark.parametrize("mode", ["bf16", "fp8", "fp4", "fp4_bytes", "fp4_e8m0"])
def test_flashinfer_direct_outputs(flashinfer_op, mode):
    if mode == "fp4_e8m0" and not hasattr(torch, "float8_e8m0fnu"):
        pytest.skip("torch.float8_e8m0fnu is unavailable in this PyTorch build")
    rows, hidden = 5, 2048
    args = (*inputs("cpu", tokens=rows, hidden=hidden)[:9], 1e-6, 2e-6, 17)
    destinations = {}
    if mode != "bf16":
        destinations["out_fp8"] = torch.empty((rows, hidden), dtype=torch.float8_e4m3fn)
        destinations["out_scale"] = torch.empty((rows, hidden // 64), dtype=torch.int16)
    emit_fp4 = mode.startswith("fp4")
    if emit_fp4:
        packed = torch.empty((rows, hidden // 2), dtype=torch.int8)
        scales = torch.empty((rows, hidden // 64), dtype=torch.int16)
        destinations["out_fp4"] = packed if mode == "fp4" else packed.view(torch.uint8)
        if mode == "fp4":
            destinations["out_fp4_scale"] = scales
        elif mode == "fp4_bytes":
            destinations["out_fp4_scale"] = scales.view(torch.uint8)
        else:
            destinations["out_fp4_scale"] = scales.view(torch.uint8).view(torch.float8_e8m0fnu)

    residual, y, post, comb, pre = adapter.mega_mhc_into(*args, **destinations)
    flashinfer_op.assert_called_once()
    call = flashinfer_op.call_args
    assert len(call.args) == 9
    assert call.args[2] is args[2]
    assert call.args[3].shape == (rows, 4, 1)
    assert call.args[3].data_ptr() == args[3].data_ptr()
    assert call.kwargs["sinkhorn_iters"] == 17
    assert call.kwargs["rmsnorm_eps"] == call.kwargs["hc_norm_eps"] == 1e-6
    assert call.kwargs["hc_pre_eps"] == call.kwargs["sinkhorn_eps"] == 2e-6
    assert call.kwargs["hc_post_scale"] == 2.0
    assert call.kwargs["y_bf16"]
    assert call.kwargs["y_fp8"] == (mode != "bf16")
    assert call.kwargs["y_fp4"] == emit_fp4
    assert call.kwargs["y_sf_layout"] == call.kwargs["y_fp4_sf_layout"] == "row"
    out = call.kwargs["out"]
    assert len(out) == (9 if emit_fp4 else 7)
    assert all(t.is_contiguous() for t in out)
    assert out[0] is residual and out[2] is comb and out[3] is y and out[4] is pre
    assert out[1].data_ptr() == post.data_ptr() and out[1].shape == (rows, 4, 1)
    if mode != "bf16":
        assert out[5] is destinations["out_fp8"] and out[6] is destinations["out_scale"]
    if emit_fp4:
        assert out[7].dtype == torch.int8 and out[7].shape == packed.shape
        assert out[8].dtype == torch.int16 and out[8].shape == scales.shape
        assert out[7].data_ptr() == packed.data_ptr()
        assert out[8].data_ptr() == scales.data_ptr()


def test_direct_fp4_outputs_require_both_destinations():
    args = inputs("cpu")
    packed = torch.empty((args[0].shape[0], args[0].shape[1] // 2), dtype=torch.int8)
    with (
        patch.object(adapter, "load_deepgemm") as load,
        pytest.raises(ValueError, match="FP4 output requires both"),
    ):
        adapter.mega_mhc_into(*args, out_fp4=packed)
    load.assert_not_called()


def test_flashinfer_qkv_scale_view_matches_fake(flashinfer_op):
    args = inputs("cpu", tokens=5, hidden=2048)
    *_, activation, scale = adapter.mega_mhc_qkv(*args)
    *_, fake_scale = adapter.mega_mhc_qkv(*inputs("meta", tokens=5, hidden=2048))
    flashinfer_op.assert_called_once()
    kwargs = flashinfer_op.call_args.kwargs
    assert kwargs["y_sf_layout"] == "col"
    assert kwargs["out"][5] is activation
    storage = kwargs["out"][6]
    assert storage.is_contiguous() and storage.shape == (8, 32)
    assert storage.data_ptr() == scale.data_ptr()
    assert scale.shape == fake_scale.shape == (5, 32)
    assert scale.stride() == fake_scale.stride() == (1, 8)
    storage.view(-1)[25] = 7
    assert scale[1, 3].item() == 7


@pytest.mark.parametrize("stride", [8, 32], ids=["missing-tail-padding", "wrong-column-stride"])
def test_flashinfer_rejects_incompatible_gemm_scale_without_copy(flashinfer_op, stride):
    args = inputs("cpu", tokens=5, hidden=2048)
    fp8 = torch.empty_like(args[0], dtype=torch.float8_e4m3fn)
    scale = torch.empty_strided((5, 32), (1, stride), dtype=torch.int16)
    with pytest.raises(ValueError, match="GEMM scales"):
        adapter.mega_mhc_into(*args, out_fp8=fp8, out_gemm_scale=scale)
    flashinfer_op.assert_not_called()


def test_flashinfer_forwards_10240_tokens_once_and_propagates_operator_limit(flashinfer_op):
    args = inputs("meta", tokens=10240, hidden=5120)
    flashinfer_op.side_effect = ValueError("T must be at most 8192 in this version, got 10240")
    with pytest.raises(ValueError, match="got 10240"):
        adapter.mega_mhc_into(*args)
    flashinfer_op.assert_called_once()
    assert flashinfer_op.call_args.args[0].shape == (10240, 5120)


@pytest.mark.parametrize("cores", [32, 36])
def test_other_cores_keep_deepgemm_pod_and_gemm_alignment(cores):
    args = inputs("cpu", tokens=5, hidden=2048)
    packed = torch.empty((5, 1024), dtype=torch.int8)
    scales = torch.empty((5, 32), dtype=torch.int16)
    with (
        patch.object(adapter, "use_flashinfer_mega_mhc", return_value=False),
        patch.object(adapter, "load_flashinfer_mega_mhc") as fi_load,
        patch.object(adapter, "_load_deepgemm_pod") as pod,
    ):
        fp8, gemm_scale = adapter._new_qkv_inputs(args[0])
        assert gemm_scale.stride() == (1, 32)
        adapter.mega_mhc_into(*args, out_fp8=fp8, out_gemm_scale=gemm_scale, out_fp4=packed, out_fp4_scale=scales)
    fi_load.assert_not_called()
    pod.return_value.mega_mhc.assert_called_once()
    assert pod.return_value.mega_mhc.call_args.kwargs["y_fp4"] is packed


@pytest.mark.parametrize("rows", [552, 8192, 8193, 10240])
def test_flashinfer_uses_one_nine_output_call_without_copy(flashinfer_op, rows):
    hidden = 5120
    args = inputs("meta", tokens=rows, hidden=hidden)
    destinations = dict(
        out_fp8=torch.empty((rows, hidden), dtype=torch.float8_e4m3fn, device="meta"),
        out_scale=torch.empty((rows, hidden // 64), dtype=torch.int16, device="meta"),
        out_fp4=torch.empty((rows, hidden // 2), dtype=torch.int8, device="meta"),
        out_fp4_scale=torch.empty((rows, hidden // 64), dtype=torch.int16, device="meta"),
    )
    with patch.object(torch.Tensor, "copy_", side_effect=AssertionError("Unexpected MegaMHC copy")):
        adapter.mega_mhc_into(*args, **destinations)
    flashinfer_op.assert_called_once()
    out = flashinfer_op.call_args.kwargs["out"]
    assert len(out) == 9
    assert all(result is dst for result, dst in zip(out[5:], destinations.values(), strict=True))
