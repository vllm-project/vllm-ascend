"""Host checks for gated normalization routing and accuracy assertions."""

import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import torch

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


ROOT = Path(__file__).resolve().parents[3]
LAYER_NORM = ROOT / "vllm_ascend" / "ops" / "triton" / "layernorm_gated.py"


def load_selector():
    layer, _, _, saved = _load_layernorm_with_fakes()
    _unload_layernorm_fakes(saved)
    return layer


class SelectorTests(unittest.TestCase):
    mod: ClassVar[Any]

    @classmethod
    def setUpClass(cls):
        cls.mod = load_selector()

    def select(self, rows, width=128, *, cores=40, groups=1, **kwargs):
        options = dict(ub_bytes=196608, base_eligible=True, hoist_eligible=True)
        return self.mod._select_layernorm_launch(rows, width, groups, cores, **(options | kwargs))

    def test_row_tiles_and_workload_cutpoints(self):
        # One padded-width representative per resource tier, plus narrow/full N128.
        for width, base, hoist, first_hoist in (
            (1, 16, 32, 289),
            (128, 16, 32, 289),
            (129, 16, 16, 145),
            (257, 16, 8, 73),
            (513, 8, 4, 37),
            (1025, 4, 2, 19),
            (2049, 2, 1, 10),
        ):
            with self.subTest(width=width):
                self.assertEqual(self.select(first_hoist - 1, width), ("FT_BASE", base))
                self.assertEqual(self.select(first_hoist, width), ("FT_PERSIST_HOIST", hoist))
        self.assertEqual(self.select(20449, 4097), ("FT_BASE", 1))

    def test_runtime_cores_and_groups_control_execution(self):
        for rows, cores, groups, expected in (
            (352, 48, 1, ("FT_BASE", 16)),
            (353, 48, 1, ("FT_PERSIST_HOIST", 32)),
            (1, 1, 1, ("FT_PERSIST_HOIST", 32)),
            (65536, 40, 2, ("FT_BASE", 16)),
        ):
            with self.subTest(rows=rows, cores=cores, groups=groups):
                self.assertEqual(self.select(rows, cores=cores, groups=groups), expected)

    def test_resource_qualification_and_fixed_budget(self):
        for options in (
            {"cores": None},
            {"ub_bytes": None},
            {"ub_bytes": 196607},
            {"base_eligible": False},
            {"element_size": 8},
        ):
            with self.subTest(options=options):
                self.assertEqual(self.select(639, **options), ("FT_BASE", 64))
        self.assertEqual(self.select(639, hoist_eligible=False), ("FT_BASE", 16))
        self.assertEqual(self.select(639, 512, ub_bytes=393216), self.select(639, 512))

    def test_mathematical_modes_and_activation_conversion(self):
        # Native FP32 has no conversion tile; bias adds only a parameter vector.
        for bias, kib in ((False, 138), (True, 140)):
            self.assertEqual(self.mod._estimate_ub_bytes(16, 512, 4, True, bias, False, hoist=False), kib * 1024)
        # Mode qualification uses the same scheduler, with independently sized BM.
        for width, options, bm in (
            (192, dict(has_bias=True, norm_before_gate=False), 16),
            (1024, dict(norm_before_gate=False), 4),
            (512, dict(has_gate=False, has_bias=True), 8),
        ):
            self.assertEqual(self.select(639, width, **options), ("FT_PERSIST_HOIST", bm))

    def test_resource_negatives_and_light_wide_mode(self):
        for bm, bn, post, hoist in (
            (64, 256, True, False),
            (64, 256, False, False),
            (16, 1024, False, False),
            (32, 256, True, True),
            (1, 8192, True, True),
        ):
            self.assertGreater(self.mod._estimate_ub_bytes(bm, bn, 2, True, False, post, hoist=hoist), 196608)
        self.assertIsNone(self.mod._select_block_m(8192, 2, True, False, True, hoist=True))
        self.assertIsNone(self.mod._select_block_m(8192, 2, True, True, False, hoist=False))
        self.assertEqual(self.select(639, 8192, has_bias=True, norm_before_gate=False), ("FT_BASE", 64))
        # No BM1 clamp and no blanket BN8192 exclusion: light HOIST1 is feasible.
        self.assertEqual(self.select(9, 8192, has_gate=False), ("FT_BASE", 1))
        self.assertEqual(self.select(10, 8192, has_gate=False), ("FT_PERSIST_HOIST", 1))
        self.assertEqual(self.select(639, 8193, has_gate=False), ("FT_BASE", 64))

    def test_real_row_strides_and_each_candidates_padded_lanes(self):
        m = self.mod
        # BASE16's padded last row303 fits; HOIST32's319 does not. Reject only
        # HOIST, proving that qualification uses each candidate's own BM.
        stride = ((1 << 31) - 1 - 127) // 319 + 1
        self.assertEqual(self.select(289, row_strides=(128, stride, 128)), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(self.select(289, row_strides=(128, 128, stride)), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(self.select(289, row_strides=(stride, 128, 128)), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(self.select(1, row_strides=(1 << 30, 128, 128)), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, row_strides=(-1, 128, 128)), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, has_gate=False, row_strides=(128, 128)), m.LaunchSpec("FT_PERSIST_HOIST", 32))
        with self.assertRaises(m.DispatchConfigError):
            self.select(639, has_gate=False, row_strides=(128, 128, 0))

    def test_i32_statistics_weights_and_wide_limit(self):
        m = self.mod
        for rows, expected in ((262144, 1), (262145, 64)):
            self.assertEqual(self.select(rows, 8192), m.LaunchSpec("FT_BASE", expected))
        self.assertFalse(m._offsets_fit((1 << 31) + 1, 128, 16, (0, 0), group_size=128, ngroups=1))
        self.assertFalse(m._offsets_fit(1, 1 << 32, 1, (0, 0), group_size=1 << 32, ngroups=1))

    def test_grouped_offsets_include_padded_groups_and_statistics(self):
        m = self.mod
        limit = (1 << 31) - 1
        # Parameter offsets must include the last group, even with zero strides.
        groups = (limit - 255) // 192 + 1
        self.assertTrue(m._offsets_fit(1, 256, 1, (0, 0), group_size=192, ngroups=groups))
        self.assertFalse(m._offsets_fit(1, 256, 1, (0, 0), group_size=192, ngroups=groups + 1))
        # Group-major statistics can overflow while all data/parameter offsets fit.
        self.assertTrue(m._offsets_fit(1 << 30, 1, 16, (0, 0), group_size=1, ngroups=2))
        self.assertFalse(m._offsets_fit((1 << 30) + 1, 1, 16, (0, 0), group_size=1, ngroups=2))
        # A G1 data offset can fit while G2's final padded columns do not.
        stride = (limit - 255) // 63
        self.assertTrue(m._offsets_fit(60, 256, 16, (stride, stride), group_size=192, ngroups=1))
        self.assertFalse(m._offsets_fit(60, 256, 16, (stride, stride), group_size=192, ngroups=2))
        # Default strides describe the full row, not just one group's width.
        rows = limit // (192 * 2) + 1
        self.assertEqual(
            self.select(rows, 192, groups=2),
            m.LaunchSpec("FT_BASE", 64),
        )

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
        helper = next(
            n
            for n in ast.parse(LAYER_NORM.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "_layer_norm_fwd_tile"
        )
        helper.decorator_list = []
        for arg in helper.args.args:
            arg.annotation = None
        statistics = torch.empty(4)

        def store(indices, values, mask):
            statistics[indices[mask]] = values[mask]

        namespace = {
            "tl": types.SimpleNamespace(
                sigmoid=torch.sigmoid,
                where=torch.where,
                sum=lambda x, axis: x.sum(dim=axis),
                sqrt=torch.sqrt,
                store=store,
            )
        }
        exec(compile(ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])), "tile", "exec"), namespace)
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
                actual = namespace[helper.name](
                    x, z, torch.ones(4), None, rows, rows < 1, columns, 0, 2, 3, 1e-6, False, gated, not gated, False, 0
                )
                torch.testing.assert_close(actual[0, :3], expected[0])
                torch.testing.assert_close(statistics[[0, 2]], torch.stack((expected_mean[0], expected_rstd[0])))
                self.assertTrue(torch.equal(statistics[[1, 3]], torch.full((2,), 123.0)))


class AccuracyGateTests(unittest.TestCase):
    def test_percentage_and_independent_maximum(self):
        for dtype, (_, atol, max_error) in TOLERANCES.items():
            with self.subTest(dtype=dtype):
                expected = torch.zeros(100, dtype=dtype)
                actual = expected.clone()
                actual[-1] = 2 * atol
                # Exactly 99% passes while the maximum-error bound also holds.
                assert_reference_accuracy(actual, expected)
                actual[-2] = 2 * atol
                with self.assertRaises(AssertionError):
                    assert_reference_accuracy(actual, expected)
                actual = expected.clone()
                actual[-1] = 2 * max_error
                with self.assertRaises(AssertionError):
                    assert_reference_accuracy(actual, expected)

    def test_nonfinite_actual_or_reference(self):
        for dtype in TOLERANCES:
            for actual, expected in (
                (float("nan"), 0),
                (float("inf"), float("inf")),
                (0, float("nan")),
                (0, float("inf")),
            ):
                with self.subTest(dtype=dtype, actual=actual, expected=expected), self.assertRaises(AssertionError):
                    assert_reference_accuracy(
                        torch.tensor([actual], dtype=dtype), torch.tensor([expected], dtype=dtype)
                    )

    def test_statistics_use_their_own_dtype(self):
        # The same error passes for fp16 output but fails for fp32 statistics.
        assert_reference_accuracy(torch.tensor([0.001], dtype=torch.float16), torch.zeros(1, dtype=torch.float16))
        with self.assertRaises(AssertionError):
            assert_reference_accuracy(torch.tensor([0.001], dtype=torch.float32), torch.zeros(1, dtype=torch.float32))


class _FakeTensor:
    _ELEMENT_SIZE = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}

    def __init__(self, shape, dtype, device_type="npu", row_stride=None):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.row_stride = row_stride
        self.device = types.SimpleNamespace(type=device_type)

    def stride(self, dim):
        return 1 if dim == -1 else (self.row_stride if self.row_stride is not None else self.shape[-1])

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
        decorate = lambda fn: _FakeKernel(fn.__name__, launches)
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
    saved = patch.dict(
        sys.modules,
        {
            "torch": fake_torch,
            "vllm.triton_utils": types.SimpleNamespace(HAS_TRITON=True, tl=tl, triton=triton),
            utils_name: utils,
            name: layer,
        },
    )
    saved.start()
    try:
        if real_utils:
            spec.loader.exec_module(utils)
        layer_spec.loader.exec_module(layer)
        return layer, state, launches, saved
    except Exception:
        saved.stop()
        raise


def _unload_layernorm_fakes(saved):
    saved.stop()


class WrapperRouteTests(unittest.TestCase):
    def setUp(self):
        self.layer, self.state, self.launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)

    def test_packed_gate_forwards_separate_token_stride(self):
        class PackedGate(_FakeTensor):
            def stride(self, dim):
                return (8192, 128, 1)[dim]

        x = _FakeTensor((72, 128), "bfloat16")
        z = PackedGate((3, 24, 128), x.dtype)
        self.layer.layer_norm_fwd_npu(x, _FakeTensor((128,), x.dtype), None, 1e-6, z=z)
        name, grid, args, kw = self.launches[-1]
        self.assertEqual(
            (name, grid, kw["BLOCK_M"], kw["Z_HEADS"]), ("_layer_norm_fwd_1pass_kernel_npu", (2, 1), 64, 24)
        )
        self.assertEqual(args[7:14], (128, 128, 128, 8192, 72, 128, 1e-6))
        self.assertIs(args[4], z)

    def test_hoist_forwards_strides_parameters_and_caller_output(self):
        x = _FakeTensor((639, 127), "float32", row_stride=144)
        out = _FakeTensor(x.shape, x.dtype, row_stride=160)
        z = _FakeTensor(x.shape, x.dtype, row_stride=176)
        weight = _FakeTensor((127,), x.dtype)
        for gate, stride in ((z, 176), (None, 0)):
            result = self.layer.layer_norm_fwd_npu(x, weight, weight, 1e-6, z=gate, out=out)
            name, grid, args, _ = self.launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(grid, (20,))
            self.assertEqual(args[7:10], (144, 160, stride))
            self.assertIs(args[2], weight)
            self.assertIs(args[3], weight)
            self.assertIs(result[0], out)
            self.assertEqual(result[1].shape, (639,))

    def test_parameter_precision_uses_activation_resource_size(self):
        for dtype, w_dtype, b_dtype in (
            ("bfloat16", "float32", "bfloat16"),
            ("bfloat16", "bfloat16", "float32"),
            ("float16", "float32", "float32"),
            ("float16", "float16", None),
        ):
            with self.subTest(dtype=dtype, weight=w_dtype, bias=b_dtype):
                x = _FakeTensor((639, 128), dtype)
                w = _FakeTensor((128,), w_dtype)
                b = _FakeTensor((128,), b_dtype) if b_dtype else None
                with patch.object(
                    self.layer, "_select_layernorm_launch", wraps=self.layer._select_layernorm_launch
                ) as select:
                    self.layer.layer_norm_fwd_npu(x, w, b, 1e-6, z=x)
                    self.assertEqual(select.call_args.kwargs["element_size"], 2)
                    self.assertTrue(select.call_args.kwargs["base_eligible"])
                    self.assertTrue(select.call_args.kwargs["hoist_eligible"])
                self.assertIs(self.launches[-1][2][2], w)
                self.assertIs(self.launches[-1][2][3], b)
        # FP32 weight must not push a BF16 BN512 tile back to BASE64.
        x = _FakeTensor((65, 512), "bfloat16")
        self.layer.layer_norm_fwd_npu(x, _FakeTensor((512,), "float32"), None, 1e-6, z=x)
        self.assertEqual(self.launches[-1][3]["BLOCK_M"], 16)

    def test_ineligible_interface_uses_upstream_fallback(self):
        x = _FakeTensor((639, 128), "bfloat16")
        w = _FakeTensor((128,), x.dtype)
        for kwargs in ({"z": _FakeTensor(x.shape, "float32")}, {"out": _FakeTensor(x.shape, "float32")}):
            self.layer.layer_norm_fwd_npu(x, w, None, 1e-6, **kwargs)
            self.assertEqual(self.launches[-1][3]["BLOCK_M"], 64)
        self.layer.layer_norm_fwd_npu(_FakeTensor(x.shape, "float64"), _FakeTensor((128,), "float64"), None, 1e-6)
        self.assertEqual(self.launches[-1][3]["BLOCK_M"], 64)

    def test_public_grid_is_capped_by_runtime_cores_and_available_tiles(self):
        for cores, rows, width, grid in ((48, 65, 128, (5, 1)), (48, 639, 128, (20,)), (80, 4096, 512, (80,))):
            self.state["vector_cores"] = cores
            x = _FakeTensor((rows, width), "bfloat16")
            self.layer.layer_norm_fwd_npu(x, _FakeTensor((width,), x.dtype), None, 1e-6, z=x, is_rms_norm=True)
            self.assertEqual(self.launches[-1][1], grid)

    def test_activation_and_mode_flags_reach_both_kernels(self):
        self.assertEqual(self.layer._activation_id("swish"), self.layer._activation_id("silu"))
        for rows, rms, post, activation, expected in ((65, False, True, "swish", 0), (639, True, False, "sigmoid", 1)):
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
        layer, state, launches, saved = _load_layernorm_with_fakes(
            real_utils=True, device_properties={"num_aicore": 20, "num_vectorcore": 40}
        )
        self.addCleanup(_unload_layernorm_fakes, saved)
        utils = sys.modules["vllm_ascend.ops.triton.triton_utils"]
        x = _FakeTensor((60, 192), "bfloat16")
        for _ in range(2):
            layer.layer_norm_fwd_npu(x, _FakeTensor((192,), x.dtype), None, 1e-6, z=x, is_rms_norm=True)
        self.assertEqual(len(launches), 2)
        self.assertEqual(launches[-1][3]["BLOCK_M"], 16)
        self.assertEqual(state["property_queries"], 1)
        self.assertEqual(utils.get_vectorcore_num(), 40)
        self.assertEqual(utils.get_ub_size_bytes(), 192 * 1024)

    def test_query_failure_does_not_launch(self):
        layer, _, launches, saved = _load_layernorm_with_fakes(real_utils=True)
        self.addCleanup(_unload_layernorm_fakes, saved)
        utils = sys.modules["vllm_ascend.ops.triton.triton_utils"]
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
        layer, state, _, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        x = _FakeTensor((128, 128), "bfloat16", device_type="cpu")
        layer.layer_norm_fwd_npu(x, _FakeTensor((128,), x.dtype), None, 1e-6)
        self.assertEqual(state["init_calls"], 0)
        self.assertEqual(state["getter_calls"], 0)
        self.assertEqual(state["ub_getter_calls"], 0)


if __name__ == "__main__":
    unittest.main()
