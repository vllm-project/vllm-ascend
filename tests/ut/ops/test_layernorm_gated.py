"""Host checks for gated normalization routing and tile semantics."""

import importlib.util
import sys
import types
import unittest
from itertools import product
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3]
LAYER_NORM = ROOT / "vllm_ascend" / "ops" / "triton" / "layernorm_gated.py"


TOLERANCES = {
    torch.float16: (2**-9, 2**-9, 0.1),
    torch.bfloat16: (2**-6, 2**-6, 1.0),
    torch.float32: (2**-10, 2**-16, 0.01),
}


def assert_reference_accuracy(actual, expected):
    """Apply both contribution-guide bounds using the output tensor's dtype."""
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    rtol, atol, max_error = TOLERANCES[actual.dtype]
    actual = actual.cpu().float()
    expected = expected.cpu().float()
    assert torch.isfinite(actual).all(), "Non-finite actual output"
    assert torch.isfinite(expected).all(), "Non-finite reference output"
    error = (actual - expected).abs()
    within_tolerance = error <= atol + rtol * expected.abs()
    assert within_tolerance.sum().item() >= 0.99 * error.numel()
    assert error.max().item() <= max_error


class ReferenceAccuracyTests(unittest.TestCase):
    def test_reference_accuracy_bounds(self):
        for dtype, (_, atol, max_error) in TOLERANCES.items():
            expected = torch.zeros(100, dtype=dtype)
            actual = expected.clone()
            actual[-1] = 2 * atol
            assert_reference_accuracy(actual, expected)  # Exactly 99% within tolerance.
            actual[-2] = 2 * atol
            with self.assertRaises(AssertionError):
                assert_reference_accuracy(actual, expected)
            actual[-2] = 0
            actual[-1] = 2 * max_error
            with self.assertRaises(AssertionError):
                assert_reference_accuracy(actual, expected)
            for value in (float("nan"), float("inf")):
                actual[-1] = value
                with self.assertRaises(AssertionError):
                    assert_reference_accuracy(actual, expected)
                with self.assertRaises(AssertionError):
                    assert_reference_accuracy(expected, actual)

        # The same error passes for fp16 output but fails for fp32 statistics.
        assert_reference_accuracy(torch.tensor([0.001], dtype=torch.float16), torch.zeros(1, dtype=torch.float16))
        with self.assertRaises(AssertionError):
            assert_reference_accuracy(torch.tensor([0.001], dtype=torch.float32), torch.zeros(1, dtype=torch.float32))


class SelectorTests(unittest.TestCase):
    mod: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        cls.mod, _, _, _ = _load_layernorm_with_fakes()

    def select(self, rows, width=128, *, cores=40, groups=1, **kwargs):
        options = dict(ub_bytes=196608, adaptive_eligible=True)
        return self.mod._select_layernorm_launch(rows, width, groups, cores, **(options | kwargs))

    def test_row_tiles_and_workload_cutpoints(self):
        # One padded-width representative per resource tier, plus narrow/full N128.
        for width, base, hoist, first_hoist in (
            (1, 32, 32, 1281),
            (128, 32, 32, 1281),
            (129, 32, 16, 1281),
            (257, 16, 8, 641),
            (513, 8, 4, 321),
            (1025, 4, 2, 161),
            (2049, 2, 1, 81),
        ):
            with self.subTest(width=width):
                self.assertEqual(self.select(first_hoist - 1, width), ("FT_BASE", base))
                self.assertEqual(self.select(first_hoist, width), ("FT_PERSIST_HOIST", hoist))
        self.assertEqual(self.select(20449, 4097), ("FT_BASE", 1))

    def test_runtime_cores_and_groups_control_execution(self):
        for rows, cores, groups, expected in (
            (80, 40, 1, ("FT_BASE", 8)),
            (81, 40, 1, ("FT_BASE", 16)),
            (160, 40, 1, ("FT_BASE", 16)),
            (161, 40, 1, ("FT_BASE", 32)),
            (1536, 48, 1, ("FT_BASE", 32)),
            (1537, 48, 1, ("FT_PERSIST_HOIST", 32)),
            (1, 1, 1, ("FT_BASE", 8)),
            (65536, 40, 2, ("FT_BASE", 16)),
        ):
            with self.subTest(rows=rows, cores=cores, groups=groups):
                self.assertEqual(self.select(rows, cores=cores, groups=groups), expected)

    def test_resource_qualification_and_fixed_budget(self):
        for options in (
            {"cores": None},
            {"ub_bytes": None},
            {"ub_bytes": 196607},
            {"adaptive_eligible": False},
            {"element_size": 8},
        ):
            with self.subTest(options=options):
                self.assertEqual(self.select(639, **options), ("FT_BASE", 64))
        self.assertEqual(self.select(639, 512, ub_bytes=393216), self.select(639, 512))

    def test_mathematical_modes_and_activation_conversion(self):
        # Native FP32 has no conversion tile; bias adds only a parameter vector.
        for bias, kib in ((False, 138), (True, 140)):
            fixed, per_row = self.mod._ub_cost(512, 4, True, bias, False, hoist=False)
            self.assertEqual(fixed + 16 * per_row, kib * 1024)
        # Mode qualification uses the same scheduler, with independently sized BM.
        for width, options, bm in (
            (192, dict(has_bias=True, norm_before_gate=False), 16),
            (1024, dict(norm_before_gate=False), 4),
            (512, dict(has_gate=False, has_bias=True), 8),
        ):
            self.assertEqual(self.select(6400, width, **options), ("FT_PERSIST_HOIST", bm))

    def test_fast_path_fits_both_caps_in_every_mode(self):
        m = self.mod
        for size, gate, bias, post in product((2, 4), (False, True), (False, True), (False, True)):
            for hoist, cap in ((False, m.BASE_BM_CAP), (True, m.HOIST_BM_CAP)):
                bm = m._select_block_m(m._FULL_CAP_BN, size, gate, bias, post, hoist=hoist)
                self.assertEqual(bm, cap, (size, gate, bias, post, hoist))

    def test_resource_negatives_and_light_wide_mode(self):
        for bm, bn, post, hoist in (
            (64, 256, True, False),
            (64, 256, False, False),
            (16, 1024, False, False),
            (32, 256, True, True),
            (1, 8192, True, True),
        ):
            fixed, per_row = self.mod._ub_cost(bn, 2, True, False, post, hoist=hoist)
            self.assertGreater(fixed + bm * per_row, 196608)
        self.assertIsNone(self.mod._select_block_m(8192, 2, True, False, True, hoist=True))
        self.assertIsNone(self.mod._select_block_m(8192, 2, True, True, False, hoist=False))
        self.assertEqual(self.select(639, 8192, has_bias=True, norm_before_gate=False), ("FT_BASE", 64))
        # No BM1 clamp and no blanket BN8192 exclusion: light HOIST1 is feasible.
        self.assertEqual(self.select(40, 8192, has_gate=False), ("FT_BASE", 1))
        self.assertEqual(self.select(41, 8192, has_gate=False), ("FT_PERSIST_HOIST", 1))
        self.assertEqual(self.select(639, 8193, has_gate=False), ("FT_BASE", 64))

    def test_real_row_strides_and_each_candidates_padded_lanes(self):
        m = self.mod
        # BM16 ends at row 6415 but BM32 pads through 6431. Reject both BM32 routes.
        stride = ((1 << 31) - 1 - 127) // 6431 + 1
        for strides in ((128, stride, 128), (128, 128, stride), (stride, 128, 128)):
            self.assertEqual(self.select(6401, row_strides=strides), ("FT_BASE", 16))
        # BASE32 pads to row 671. Limiting BASE to 16 crosses one wave and HOIST16 fits.
        stride = ((1 << 31) - 1 - 255) // 671 + 1
        self.assertEqual(self.select(641, 129, row_strides=(stride, 129, 129)), ("FT_PERSIST_HOIST", 16))
        self.assertEqual(self.select(1, row_strides=(1 << 30, 128, 128)), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, row_strides=(-1, 128, 128)), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(6400, has_gate=False, row_strides=(128, 128)), ("FT_PERSIST_HOIST", 32))
        with self.assertRaises(m.DispatchConfigError):
            self.select(6400, has_gate=False, row_strides=(128, 128, 0))

    def test_i32_statistics_weights_and_wide_limit(self):
        for rows, expected in ((262144, 1), (262145, 64)):
            self.assertEqual(self.select(rows, 8192), ("FT_BASE", expected))
        limit = (1 << 31) - 1
        self.assertEqual(self.select(limit + 2, row_strides=(0, 0, 0)), ("FT_BASE", 64))
        self.assertLess(self.mod._row_limit(1, 1 << 32, (0, 0), 1 << 32, 1), 0)
        groups = (limit - 255) // 192 + 1
        stride = (limit - 255) // 63
        # Cross the int32 boundary for parameters, group-major stats and padded data.
        for rows, width, count, step, bm in (
            (1, 192, groups, 0, 16),
            (1, 192, groups + 1, 0, 64),
            (1 << 30, 1, 2, 0, 16),
            ((1 << 30) + 1, 1, 2, 0, 64),
            (60, 192, 1, stride, 8),
            (60, 192, 2, stride, 64),
        ):
            spec = self.select(rows, width, groups=count, has_gate=False, row_strides=(step, step))
            self.assertEqual(spec, ("FT_BASE", bm), (rows, width, count))
        self.assertEqual(self.select(limit // 384 + 1, 192, groups=2), ("FT_BASE", 64))

    def test_invalid_shape_and_resource_inputs_fail_closed(self):
        m = self.mod
        for bad in (0, -1, True, 1.5):
            with self.subTest(bad=bad), self.assertRaises(m.DispatchConfigError):
                m._select_layernorm_launch(bad, 128, 1, 40)
        with self.assertRaisesRegex(m.DispatchConfigError, "ub_bytes"):
            self.select(65, ub_bytes=0)
        for bad in (0, -1, True, 1.5):
            with self.subTest(runtime_p=bad), self.assertRaisesRegex(m.DispatchConfigError, "runtime_p"):
                m._select_layernorm_launch(65, 128, 1, bad)


class RouteSourceTests(unittest.TestCase):
    def test_poisoned_columns_and_masked_statistic_stores(self):
        # Execute only the real helper's padding/store regression on CPU, not Triton lowering.
        layer, _, _, _ = _load_layernorm_with_fakes()
        statistics = torch.empty(4)

        def store(indices, values, mask):
            statistics[indices[mask]] = values[mask]

        layer.tl = types.SimpleNamespace(
            sigmoid=torch.sigmoid, where=torch.where, sum=lambda x, axis: x.sum(dim=axis), sqrt=torch.sqrt, store=store
        )
        valid = torch.tensor([[1.0, 2.0, 4.0], [3.0, 1.0, 2.0]])
        rows, columns = torch.arange(2), torch.arange(4) < 3
        # Ungated and pre-gated LN both must exclude poisoned columns before mean/variance.
        for gated in (False, True):
            with self.subTest(pre_gate=gated):
                x = torch.full((2, 4), float("nan"))
                x[:, :3] = valid
                z = torch.ones_like(x) if gated else None
                if gated:
                    z[:, 3] = float("nan")
                effective = valid * torch.sigmoid(torch.tensor(1.0)) if gated else valid
                expected_mean = effective.mean(dim=1)
                expected_rstd = torch.rsqrt(effective.var(dim=1, unbiased=False) + 1e-6)
                expected = (effective - expected_mean[:, None]) * expected_rstd[:, None]
                statistics.fill_(123.0)
                actual = layer._layer_norm_fwd_tile(
                    x, z, torch.ones(4), None, rows, rows < 1, columns, 0, 2, 3, 1e-6, False, gated, not gated, False, 0
                )
                torch.testing.assert_close(actual[0, :3], expected[0])
                torch.testing.assert_close(statistics[[0, 2]], torch.stack((expected_mean[0], expected_rstd[0])))
                self.assertTrue(torch.equal(statistics[[1, 3]], torch.full((2,), 123.0)))


class _FakeTensor:
    _ELEMENT_SIZE = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}

    def __init__(self, shape, dtype, device_type="npu", row_stride=None):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.row_stride = row_stride
        self.device = types.SimpleNamespace(type=device_type)

    def stride(self, dim=None):
        row = self.row_stride if self.row_stride is not None else self.shape[-1]
        strides = (row, self.shape[-1], 1) if self.ndim == 3 else (row, 1) if self.ndim == 2 else (1,)
        return strides if dim is None else strides[dim]

    def element_size(self):
        return self._ELEMENT_SIZE[self.dtype]


class _FakeKernel:
    def __init__(self, name, launches):
        self.name = name
        self.launches = launches

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((self.name, grid, args, kwargs))

        return launch


def _load_layernorm_with_fakes(*, real_utils=False, device_properties=None):
    """Import the real wrapper; fake allocation/JIT, never execute a device kernel."""
    launches = []
    state = dict(vector_cores=40, ub_size=196608, getter_calls=0, ub_getter_calls=0, init_calls=0, property_queries=0)

    def jit(function=None, **_):
        def decorate(fn):
            return fn if fn.__name__ == "_layer_norm_fwd_tile" else _FakeKernel(fn.__name__, launches)

        return decorate if function is None else decorate(function)

    triton = types.SimpleNamespace(
        jit=jit,
        heuristics=lambda _: lambda fn: fn,
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (n - 1).bit_length(),
    )
    tl = types.SimpleNamespace(
        float32="float32",
        int64=object,
        constexpr=object,
        insert_slice=object(),
        extract_slice=object(),
        get_element=object(),
    )
    fake_torch = types.SimpleNamespace(
        float16="float16",
        bfloat16="bfloat16",
        float32="float32",
        npu=types.SimpleNamespace(current_device=lambda: 0),
        empty_like=lambda x: _FakeTensor(x.shape, x.dtype, x.device.type),
        empty=lambda shape, dtype, device: _FakeTensor(shape, dtype, device.type),
    )

    def get_cores():
        state["getter_calls"] += 1
        assert state["vector_cores"] is not None, "Device properties not initialized."
        return state["vector_cores"]

    def get_ub():
        state["ub_getter_calls"] += 1
        return state["ub_size"]

    def initialize():
        state["init_calls"] += 1

    utils_name = "vllm_ascend.ops.triton.triton_utils"
    utils = types.SimpleNamespace(
        init_device_properties_triton=initialize, get_vectorcore_num=get_cores, get_ub_size_bytes=get_ub
    )
    if real_utils:

        def properties(_):
            state["property_queries"] += 1
            return dict(device_properties or {})

        triton.runtime = types.SimpleNamespace(
            driver=types.SimpleNamespace(
                active=types.SimpleNamespace(utils=types.SimpleNamespace(get_device_properties=properties))
            )
        )
        spec = importlib.util.spec_from_file_location(utils_name, LAYER_NORM.with_name("triton_utils.py"))
        utils = importlib.util.module_from_spec(spec)
    name = "vllm_ascend.ops.triton.layernorm_gated"
    layer_spec = importlib.util.spec_from_file_location(name, LAYER_NORM)
    layer = importlib.util.module_from_spec(layer_spec)
    with patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "vllm.triton_utils": types.SimpleNamespace(HAS_TRITON=True, tl=tl, triton=triton),
            utils_name: utils,
            name: layer,
        },
    ):
        if real_utils:
            spec.loader.exec_module(utils)
        layer_spec.loader.exec_module(layer)
    return layer, state, launches, utils


class WrapperRouteTests(unittest.TestCase):
    def setUp(self):
        self.layer, self.state, self.launches, _ = _load_layernorm_with_fakes()

    def test_packed_gate_forwards_separate_token_stride(self):
        select = self.layer._select_layernorm_launch
        for tokens, heads, stride, bm, grid, needs_full in (
            (3, 24, 8192, 8, (9, 1), False),
            (16, 32, 12288, 32, (16, 1), False),
            (40, 32, 12288, 32, (40, 1), False),
            (41, 32, 12288, 32, (40,), False),
            # Raw token stride fails the shortcut, but per-row offsets fit.
            (41, 32, 1 << 22, 32, (40,), True),
            (16, 32, 1 << 28, 64, (8, 1), True),
        ):
            x = _FakeTensor((tokens * heads, 128), "bfloat16")
            z = _FakeTensor((tokens, heads, 128), x.dtype, row_stride=stride)
            out = _FakeTensor(x.shape, x.dtype)
            with patch.object(self.layer, "_select_layernorm_launch", wraps=select) as full:
                self.layer.layer_norm_fwd_npu(x, _FakeTensor((128,), x.dtype), None, 1e-6, z=z, out=out)
                self.assertEqual(full.called, needs_full)
            name, actual_grid, args, kw = self.launches[-1]
            self.assertEqual((actual_grid, kw["BLOCK_M"], kw["Z_HEADS"]), (grid, bm, heads))
            self.assertEqual("hoist" in name, len(grid) == 1)
            self.assertEqual(args[7:14], (128, 128, 128, stride, tokens * heads, 128, 1e-6))
            self.assertIs(args[4], z)
            self.assertIs(args[1], out)

    def test_hoist_forwards_strides_parameters_and_caller_output(self):
        x = _FakeTensor((6400, 127), "float32", row_stride=144)
        out = _FakeTensor(x.shape, x.dtype, row_stride=160)
        z = _FakeTensor(x.shape, x.dtype, row_stride=176)
        weight = _FakeTensor((127,), x.dtype)
        for gate, stride in ((z, 176), (None, 0)):
            result = self.layer.layer_norm_fwd_npu(x, weight, weight, 1e-6, z=gate, out=out)
            name, grid, args, _ = self.launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(grid, (40,))
            self.assertEqual(args[7:10], (144, 160, stride))
            self.assertIs(args[2], weight)
            self.assertIs(args[3], weight)
            self.assertIs(result[0], out)
            self.assertEqual(result[1].shape, (6400,))

    def test_full_cap_boundary_with_bias_and_gate_before_norm(self):
        # BN256 still fits BASE32 but needs HOIST16. Both use the BASE cutpoint.
        for rows, width, bm in ((1280, 128, 32), (1280, 129, 32), (1281, 128, 32), (1281, 129, 16)):
            x = _FakeTensor((rows, width), "bfloat16")
            w = _FakeTensor((width,), "float32")
            self.layer.layer_norm_fwd_npu(x, w, w, 1e-6, z=x, norm_before_gate=False)
            name, grid, _, kw = self.launches[-1]
            self.assertEqual("hoist" in name, rows > 1280)
            self.assertEqual((grid, kw["BLOCK_M"]), ((40,) if rows > 1280 else (40, 1), bm))

        self.state["ub_size"] = 131072
        x = _FakeTensor((1281, 128), "bfloat16")
        self.layer.layer_norm_fwd_npu(x, _FakeTensor((128,), x.dtype), None, 1e-6, z=x)
        self.assertEqual(self.launches[-1][3]["BLOCK_M"], 64)

    def test_parameter_precision_uses_activation_resource_size(self):
        for dtype, w_dtype, b_dtype in (
            ("bfloat16", "float32", "bfloat16"),
            ("bfloat16", "bfloat16", "float32"),
            ("float16", "float32", "float32"),
            ("float16", "float16", None),
            ("bfloat16", "float16", "bfloat16"),
        ):
            with self.subTest(dtype=dtype, weight=w_dtype, bias=b_dtype):
                # At BN4096, pre-gating with bias fits BASE1 but FP32 would fit BASE2.
                x = _FakeTensor((32, 4096), dtype)
                w = _FakeTensor((4096,), w_dtype)
                b = _FakeTensor((4096,), b_dtype) if b_dtype else None
                self.layer.layer_norm_fwd_npu(x, w, b, 1e-6, z=x, norm_before_gate=False)
                self.assertEqual(self.launches[-1][3]["BLOCK_M"], 1 if b is not None else 2)
                self.assertIs(self.launches[-1][2][2], w)
                self.assertIs(self.launches[-1][2][3], b)
        # FP32 weight must not push a BF16 BN512 tile back to BASE64.
        x = _FakeTensor((65, 512), "bfloat16")
        self.layer.layer_norm_fwd_npu(x, _FakeTensor((512,), "float32"), None, 1e-6, z=x)
        self.assertEqual(self.launches[-1][3]["BLOCK_M"], 8)

    def test_independent_activation_and_output_dtypes(self):
        x = _FakeTensor((639, 128), "bfloat16")
        w = _FakeTensor((128,), x.dtype)
        for kwargs in ({"z": _FakeTensor(x.shape, "float32")}, {"out": _FakeTensor(x.shape, "float32")}):
            self.layer.layer_norm_fwd_npu(x, w, None, 1e-6, **kwargs)
            self.assertEqual(self.launches[-1][3]["BLOCK_M"], 32)
        self.layer.layer_norm_fwd_npu(_FakeTensor(x.shape, "float64"), _FakeTensor((128,), "float64"), None, 1e-6)
        self.assertEqual(self.launches[-1][3]["BLOCK_M"], 64)

    def test_fp32_conversion_budget_with_mixed_gate(self):
        x = _FakeTensor((65, 4096), "float32")
        w = _FakeTensor((4096,), "float16")
        for dtype, bm in (("float32", 2), ("bfloat16", 1)):
            z = _FakeTensor(x.shape, dtype)
            self.layer.layer_norm_fwd_npu(x, w, w, 1e-6, z=z, norm_before_gate=False)
            self.assertEqual(self.launches[-1][3]["BLOCK_M"], bm)

    def test_public_grid_is_capped_by_runtime_cores_and_available_tiles(self):
        for cores, rows, width, grid in ((48, 65, 128, (9, 1)), (48, 1537, 128, (48,)), (80, 4096, 512, (80,))):
            self.state["vector_cores"] = cores
            x = _FakeTensor((rows, width), "bfloat16")
            self.layer.layer_norm_fwd_npu(x, _FakeTensor((width,), x.dtype), None, 1e-6, z=x, is_rms_norm=True)
            self.assertEqual(self.launches[-1][1], grid)

    def test_activation_and_mode_flags_reach_both_kernels(self):
        self.assertEqual(self.layer._activation_id("swish"), self.layer._activation_id("silu"))
        for rows, rms, post, activation, expected in ((65, False, True, "swish", 0), (1281, True, False, "sigmoid", 1)):
            x = _FakeTensor((rows, 128), "float32")
            self.layer.layer_norm_fwd_npu(
                x,
                _FakeTensor((128,), x.dtype),
                None,
                1e-5,
                z=x,
                is_rms_norm=rms,
                norm_before_gate=post,
                activation=activation,
            )
            kw = self.launches[-1][3]
            self.assertEqual((kw["IS_RMS_NORM"], kw["NORM_BEFORE_GATE"], kw["ACTIVATION"]), (rms, post, expected))
        count = len(self.launches)
        with self.assertRaisesRegex(ValueError, "Unsupported activation"):
            self.layer.layer_norm_fwd_npu(x, _FakeTensor((128,), x.dtype), None, 1e-5, activation="relu")
        self.assertEqual(len(self.launches), count)

    def test_grouped_base_preserves_strides_and_group_major_shapes(self):
        x = _FakeTensor((60, 384), "bfloat16", row_stride=400)
        z = _FakeTensor(x.shape, x.dtype, row_stride=416)
        out = _FakeTensor(x.shape, x.dtype, row_stride=432)
        weight = _FakeTensor((384,), "float32")
        for ub, bm, grid in ((196608, 16, (4, 2)), (131072, 64, (1, 2))):
            self.state["ub_size"] = ub
            result = self.layer.layer_norm_fwd_npu(x, weight, weight, 1e-6, z=z, out=out, group_size=192)
            name, actual_grid, args, kw = self.launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
            self.assertEqual((actual_grid, kw["BLOCK_M"], kw["BLOCK_N"]), (grid, bm, 256))
            self.assertEqual(args[7:14], (400, 432, 416, 0, 60, 192, 1e-6))
            self.assertIs(result[0], out)
            self.assertEqual((result[1].shape, result[2].shape), ((120,), (120,)))


class DevicePropertyTests(unittest.TestCase):
    def test_standalone_first_call_initializes_and_later_calls_reuse_cache(self):
        layer, state, launches, utils = _load_layernorm_with_fakes(
            real_utils=True, device_properties={"num_aicore": 20, "num_vectorcore": 40}
        )
        x = _FakeTensor((60, 192), "bfloat16")
        for _ in range(2):
            layer.layer_norm_fwd_npu(x, _FakeTensor((192,), x.dtype), None, 1e-6, z=x, is_rms_norm=True)
        self.assertEqual(len(launches), 2)
        self.assertEqual(launches[-1][3]["BLOCK_M"], 8)
        self.assertEqual(state["property_queries"], 1)
        self.assertEqual(utils.get_vectorcore_num(), 40)
        self.assertEqual(utils.get_ub_size_bytes(), 192 * 1024)

    def test_query_failure_does_not_launch(self):
        layer, _, launches, utils = _load_layernorm_with_fakes(real_utils=True)
        x = _FakeTensor((128, 128), "bfloat16")
        with (
            patch.object(
                utils.triton.runtime.driver.active.utils,
                "get_device_properties",
                side_effect=RuntimeError("query failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "query failed"),
        ):
            layer.layer_norm_fwd_npu(x, _FakeTensor((128,), x.dtype), None, 1e-6)
        self.assertFalse(launches)

    def test_cpu_input_does_not_initialize_npu(self):
        layer, state, _, _ = _load_layernorm_with_fakes()
        x = _FakeTensor((128, 128), "bfloat16", device_type="cpu")
        layer.layer_norm_fwd_npu(x, _FakeTensor((128,), x.dtype), None, 1e-6)
        self.assertEqual(state["init_calls"], 0)
        self.assertEqual(state["getter_calls"], 0)
        self.assertEqual(state["ub_getter_calls"], 0)


if __name__ == "__main__":
    unittest.main()
