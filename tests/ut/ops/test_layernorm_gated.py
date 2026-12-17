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

from tests.accuracy_utils import TOLERANCES, assert_reference_accuracy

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

    def select(self, rows, width=128, **kwargs):
        options = {"ub_bytes": 196608, "base_eligible": True, "hoist_eligible": True}
        options.update(kwargs)
        return self.mod._select_layernorm_launch(rows, width, 1, 40, **options)

    def test_common_boundary_includes_new_narrow_widths(self):
        m = self.mod
        for width in (1, 127, 128):
            for rows in (288, 289):
                with self.subTest(width=width, rows=rows):
                    expected = m.LaunchSpec("FT_BASE", 16) if rows <= 288 else m.LaunchSpec("FT_PERSIST_HOIST", 32)
                    self.assertEqual(self.select(rows, width), expected)

    def test_reported_resource_envelope_is_required_for_all_widths(self):
        m = self.mod
        for width in (128, 8192):
            for cores, ub in ((None, 196608), (40, None), (40, 196607), (48, 196607)):
                with self.subTest(width=width, cores=cores, ub=ub):
                    self.assertEqual(
                        m._select_layernorm_launch(
                            20449,
                            width,
                            1,
                            cores,
                            ub_bytes=ub,
                            base_eligible=True,
                            hoist_eligible=True,
                        ),
                        m.LaunchSpec("FT_BASE", 64),
                    )
        for width in (127, 512, 8192):
            self.assertEqual(
                self.select(639, width),
                self.select(639, width, ub_bytes=393216),
            )

    def test_grouped_inputs_use_adaptive_base_without_hoist(self):
        m = self.mod
        for rows in (65, 65536):
            for width in (128, 192):
                for groups in (2,):
                    with self.subTest(rows=rows, width=width, groups=groups):
                        self.assertEqual(
                            m._select_layernorm_launch(
                                rows,
                                width,
                                groups,
                                40,
                                ub_bytes=196608,
                                base_eligible=True,
                                hoist_eligible=True,
                            ),
                            m.LaunchSpec("FT_BASE", 16),
                        )

    def test_runtime_core_count_scales_the_common_boundary(self):
        m = self.mod
        for cores, first_hoist in ((1, 1), (48, 353), (80, 609)):
            for rows in {max(1, first_hoist - 1), first_hoist}:
                with self.subTest(cores=cores, rows=rows):
                    expected = (
                        m.LaunchSpec("FT_PERSIST_HOIST", 32) if rows >= first_hoist else m.LaunchSpec("FT_BASE", 16)
                    )
                    self.assertEqual(
                        m._select_layernorm_launch(
                            rows, 128, 1, cores, ub_bytes=196608, base_eligible=True, hoist_eligible=True
                        ),
                        expected,
                    )
        # Different BM candidates use the same workload rule at P48.
        for width, before, at, base, hoist in ((512, 88, 89, 16, 8), (1024, 44, 45, 8, 4)):
            for rows, impl, bm in ((before, "FT_BASE", base), (at, "FT_PERSIST_HOIST", hoist)):
                self.assertEqual(
                    m._select_layernorm_launch(
                        rows, width, 1, 48, ub_bytes=196608, base_eligible=True, hoist_eligible=True
                    ),
                    m.LaunchSpec(impl, bm),
                )

    def test_adaptive_bms_and_each_shared_cutpoint(self):
        m = self.mod
        for width, base, hoist in (
            (129, 16, 16),
            (257, 16, 8),
            (513, 8, 4),
            (1025, 4, 2),
            (2049, 2, 1),
            (4097, 1, None),
        ):
            boundary = 9 * hoist + 1 if hoist is not None else None
            for rows in (1, 20449) if boundary is None else (boundary - 1, boundary):
                expected = (
                    m.LaunchSpec("FT_PERSIST_HOIST", hoist)
                    if boundary is not None and rows >= boundary
                    else m.LaunchSpec("FT_BASE", base)
                )
                with self.subTest(width=width, rows=rows):
                    self.assertEqual(self.select(rows, width), expected)

    def test_fp32_pre_gate_does_not_double_count_conversion_buffers(self):
        m = self.mod
        for bias, kib in ((False, 138), (True, 140)):
            self.assertEqual(m._estimate_ub_bytes(16, 512, 4, True, bias, False, hoist=False), kib * 1024)
            self.assertEqual(
                self.select(639, 512, element_size=4, has_bias=bias, norm_before_gate=False),
                m.LaunchSpec("FT_PERSIST_HOIST", 8),
            )

    def test_known_resource_negatives_and_no_bm1_clamp(self):
        m = self.mod
        for bm, bn, post, hoist in (
            (64, 256, True, False),
            (64, 256, False, False),
            (16, 1024, False, False),
            (32, 256, True, True),
            (1, 8192, True, True),
        ):
            self.assertGreater(m._estimate_ub_bytes(bm, bn, 2, True, False, post, hoist=hoist), 196608)
        self.assertIsNone(m._select_block_m(8192, 2, True, False, True, hoist=True))
        self.assertIsNone(m._select_block_m(65536, 2, True, False, True, hoist=False))

    def test_wide_candidates_follow_model_without_bn8192_exception(self):
        m = self.mod
        self.assertEqual(self.select(639, 8193), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, base_eligible=False), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639, element_size=8), m.LaunchSpec("FT_BASE", 64))
        # Both precisions admit the light no-gate/no-bias mode. The shared
        # quarter-wave cutoff chooses BASE at M9 and HOIST at M10 for P40.
        for size in (2,):
            self.assertEqual(m._select_block_m(8192, size, False, False, True, hoist=True), 1)
            self.assertEqual(self.select(9, 8192, element_size=size, has_gate=False), m.LaunchSpec("FT_BASE", 1))
            self.assertEqual(
                self.select(10, 8192, element_size=size, has_gate=False), m.LaunchSpec("FT_PERSIST_HOIST", 1)
            )
            for hoist in (False, True):
                self.assertIsNone(m._select_block_m(16384, size, False, False, True, hoist=hoist))
        # No fitting BASE candidate retains the upstream fallback, not a BM1 clamp.
        self.assertIsNone(m._select_block_m(8192, 2, True, True, False, hoist=False))
        self.assertEqual(self.select(639, 8192, has_bias=True, norm_before_gate=False), m.LaunchSpec("FT_BASE", 64))

    def test_expanded_modes_share_resource_and_workload_selection(self):
        m = self.mod
        for width, before, at, base, hoist in ((192, 144, 145, 16, 16), (384, 72, 73, 16, 8)):
            for rows, impl, bm in ((before, "FT_BASE", base), (at, "FT_PERSIST_HOIST", hoist)):
                self.assertEqual(
                    self.select(rows, width, has_bias=True, norm_before_gate=False), m.LaunchSpec(impl, bm)
                )
        for rows, impl, bm in ((36, "FT_BASE", 8), (37, "FT_PERSIST_HOIST", 4)):
            self.assertEqual(
                self.select(rows, 1024, norm_before_gate=False),
                m.LaunchSpec(impl, bm),
            )
        self.assertEqual(self.select(639, 512, has_gate=False, has_bias=True), m.LaunchSpec("FT_PERSIST_HOIST", 8))
        self.assertEqual(self.select(639, 512, hoist_eligible=False), m.LaunchSpec("FT_BASE", 16))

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
            m._select_layernorm_launch(rows, 192, 2, 40, ub_bytes=196608, base_eligible=True, hoist_eligible=True),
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
    def test_shared_tile_math_and_masked_statistics(self):
        # Execute the real helper with CPU tensors; this is not Triton lowering.
        tree = ast.parse(LAYER_NORM.read_text())
        helper = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_layer_norm_fwd_tile"
        )
        helper.decorator_list = []
        for arg in helper.args.args:
            arg.annotation = None
        statistics = torch.empty(4)

        def store(indices, values, mask):
            statistics[indices[mask]] = values[mask]

        tl = types.SimpleNamespace(
            sigmoid=torch.sigmoid,
            where=torch.where,
            sum=lambda value, axis: value.sum(dim=axis),
            sqrt=torch.sqrt,
            store=store,
        )
        namespace = {"tl": tl}
        exec(
            compile(ast.fix_missing_locations(ast.Module(body=[helper], type_ignores=[])), "shared_tile", "exec"),
            namespace,
        )
        tile = namespace[helper.name]
        modes = (
            (False, True, 0, False, False),
            (True, False, 0, False, True),
            (True, True, 1, False, False),
            (True, False, 0, True, False),
        )
        width = 127
        block_n = 1 << (width - 1).bit_length()
        valid_x = torch.linspace(-2.0, 2.0, 2 * width).reshape(2, width)
        valid_z = torch.linspace(-1.0, 1.0, 2 * width).reshape(2, width)
        valid_w = torch.linspace(0.5, 1.5, width)
        valid_b = torch.linspace(-0.3, 0.3, width)
        for has_z, post, activation, rms, bias in modes:
            poison = float("nan")
            with self.subTest(
                width=width,
                has_z=has_z,
                post=post,
                activation=activation,
                rms=rms,
                bias=bias,
                poison=poison,
            ):
                x = torch.full((2, block_n), poison)
                x[:, :width] = valid_x
                z = torch.full_like(x, poison) if has_z else None
                if has_z:
                    z[:, :width] = valid_z
                w = torch.full((block_n,), poison)
                w[:width] = valid_w
                b = torch.full_like(w, poison) if bias else None
                if bias:
                    b[:width] = valid_b
                expected_x = valid_x.clone()
                gate = valid_z * torch.sigmoid(valid_z) if activation == 0 else torch.sigmoid(valid_z)
                if has_z and not post:
                    expected_x *= gate
                expected_mean = expected_x.mean(dim=1)
                centered = expected_x if rms else expected_x - expected_mean[:, None]
                expected_rstd = 1.0 / torch.sqrt(centered.square().mean(dim=1) + 1e-6)
                expected = centered * expected_rstd[:, None] * valid_w[None, :]
                if bias:
                    expected += valid_b[None, :]
                if has_z and post:
                    expected *= gate

                statistics = torch.full((4,), 123.0)
                rows = torch.arange(2)
                actual = tile(
                    x,
                    z,
                    w,
                    b,
                    rows,
                    rows < 1,
                    torch.arange(block_n) < width,
                    None if rms else 0,
                    2,
                    width,
                    1e-6,
                    bias,
                    has_z,
                    post,
                    rms,
                    activation,
                )
                torch.testing.assert_close(actual[0, :width], expected[0])
                self.assertTrue(torch.isfinite(actual[0, :width]).all())
                torch.testing.assert_close(statistics[2], expected_rstd[0])
                if rms:
                    self.assertTrue(torch.equal(statistics[:2], torch.full((2,), 123.0)))
                else:
                    torch.testing.assert_close(statistics[0], expected_mean[0])
                # The masked final row must leave both statistic slots untouched.
                self.assertEqual(statistics[1].item(), 123.0)
                self.assertEqual(statistics[3].item(), 123.0)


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

    def __init__(self, shape, dtype, device_type="npu", device_index=0, row_stride=None):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.row_stride = row_stride
        self.device = types.SimpleNamespace(type=device_type, index=device_index)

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

    def test_existing_ub_reports_defaults_and_worker_cache(self):
        for extra, ub in (
            ({}, 196608),
            ({"ub_size": 131072}, 131072),
            ({"ub_size": 393216}, 393216),
        ):
            with self.subTest(properties=extra):
                layer, state, launches, saved = _load_layernorm_with_fakes(
                    real_utils=True, device_properties={"num_aicore": 20, "num_vectorcore": 40, **extra}
                )
                try:
                    utils = sys.modules["vllm_ascend.ops.triton.triton_utils"]
                    utils.init_device_properties_triton()  # Existing worker initialization.
                    x = _FakeTensor((60, 192), "bfloat16")
                    layer.layer_norm_fwd_npu(x, _FakeTensor((192,), x.dtype), None, 1e-6, z=x)
                    self.assertEqual(utils.get_ub_size_bytes(), ub)
                    self.assertEqual(launches[-1][3]["BLOCK_M"], 16 if ub >= 196608 else 64)
                    self.assertEqual(state["property_queries"], 1)
                finally:
                    _unload_layernorm_fakes(saved)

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
