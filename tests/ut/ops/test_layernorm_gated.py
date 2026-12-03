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
DISPATCH = ROOT / "vllm_ascend" / "ops" / "triton" / "layernorm_gated_dispatch.py"


def load_selector():
    name = "pr1_layernorm_dispatch"
    spec = importlib.util.spec_from_file_location(name, DISPATCH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    return module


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
            (256, 16, 16),
            (257, 16, 8),
            (512, 16, 8),
            (513, 8, 4),
            (1024, 8, 4),
            (1025, 4, 2),
            (2048, 4, 2),
            (2049, 2, 1),
            (4096, 2, 1),
            (4097, 1, None),
            (8192, 1, None),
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
        for width in (513, 1025, 2049):
            bm = {513: 4, 1025: 2, 2049: 1}[width]
            self.assertEqual(self.select(639, width), m.LaunchSpec("FT_PERSIST_HOIST", bm))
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

    def test_base_and_hoist_qualification_are_independent(self):
        m = self.mod
        self.assertEqual(self.select(639, hoist_eligible=False), m.LaunchSpec("FT_BASE", 16))
        self.assertEqual(self.select(639, base_eligible=False), m.LaunchSpec("FT_BASE", 64))
        self.assertEqual(self.select(639), m.LaunchSpec("FT_PERSIST_HOIST", 32))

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
        gate_modes = ((False, True, 0), (True, False, 0), (True, True, 0), (True, False, 1), (True, True, 1))
        for width in (127, 384):
            block_n = 1 << (width - 1).bit_length()
            valid_x = torch.linspace(-2.0, 2.0, 2 * width).reshape(2, width)
            valid_z = torch.linspace(-1.0, 1.0, 2 * width).reshape(2, width)
            valid_w = torch.linspace(0.5, 1.5, width)
            valid_b = torch.linspace(-0.3, 0.3, width)
            for has_z, post, activation in gate_modes:
                for rms in (False, True):
                    for bias in (False, True):
                        for poison in (1000.0, float("nan")):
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
    def test_dtype_bounds(self):
        self.assertEqual(
            TOLERANCES,
            {
                torch.float16: (2**-9, 2**-9, 0.1),
                torch.bfloat16: (2**-6, 2**-6, 1.0),
                torch.float32: (2**-10, 2**-16, 0.01),
            },
        )
        for dtype, (_, atol, _) in TOLERANCES.items():
            with self.subTest(dtype=dtype):
                expected = torch.zeros(1, dtype=dtype)
                assert_reference_accuracy(torch.tensor([atol], dtype=dtype), expected)
                with self.assertRaises(AssertionError):
                    assert_reference_accuracy(torch.tensor([2 * atol], dtype=dtype), expected)

    def test_relative_tolerance(self):
        for dtype, reference, allowed, rejected in (
            (torch.float16, 16.0, 0.03125, 0.0625),
            (torch.bfloat16, 16.0, 0.25, 0.5),
            (torch.float32, 4.0, 0.00390625, 0.0078125),
        ):
            with self.subTest(dtype=dtype):
                expected = torch.tensor([reference], dtype=dtype)
                assert_reference_accuracy(torch.tensor([reference + allowed], dtype=dtype), expected)
                with self.assertRaises(AssertionError):
                    assert_reference_accuracy(torch.tensor([reference + rejected], dtype=dtype), expected)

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

    def test_shape_and_dtype_must_match(self):
        with self.assertRaises(AssertionError):
            assert_reference_accuracy(torch.zeros(1), torch.zeros(2))
        with self.assertRaises(AssertionError):
            assert_reference_accuracy(torch.zeros(1, dtype=torch.float16), torch.zeros(1, dtype=torch.float32))


class _FakeTensor:
    _ELEMENT_SIZE = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}

    def __init__(self, shape, dtype, device_type="npu", device_index=0, row_stride=None):
        self.shape = tuple(shape)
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
    """Load the public wrapper with only stdlib fake torch/Triton modules."""
    launches: list[tuple[Any, ...]] = []
    state: dict[str, Any] = {
        "device_name": "UnknownAscendModel",
        "vector_cores": 40,
        "name_calls": 0,
        "getter_calls": 0,
        "ub_size": 196608,
        "ub_detected": True,
        "property_queries": 0,
        "device_family": "A2",
        "hardware_valid": True,
        "hardware_checks": 0,
        "ub_getter_calls": 0,
    }

    fake_torch: Any = types.ModuleType("torch")
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"

    class _Npu:
        @staticmethod
        def current_device():
            return 0

        @staticmethod
        def get_device_name(index):
            state["name_calls"] += 1
            return state["device_name"]

    fake_torch.npu = _Npu()
    fake_torch.empty_like = lambda x: _FakeTensor(x.shape, x.dtype, x.device.type, x.device.index)
    fake_torch.empty = lambda shape, dtype, device: _FakeTensor(shape, dtype, device.type, device.index)

    fake_vllm: Any = types.ModuleType("vllm")
    fake_vllm_triton: Any = types.ModuleType("vllm.triton_utils")
    # Python 3.12 evaluates the kernel's tl.constexpr annotations at import time.
    fake_vllm_triton.tl = types.SimpleNamespace(float32="float32", constexpr=object)

    class _Triton:
        @staticmethod
        def heuristics(_config):
            return lambda function: function

        @staticmethod
        def jit(function=None, **_kwargs):
            def decorate(function):
                return _FakeKernel(function.__name__, launches)

            return decorate if function is None else decorate(function)

        @staticmethod
        def cdiv(a, b):
            return (a + b - 1) // b

        @staticmethod
        def next_power_of_2(value):
            return 1 << (value - 1).bit_length()

    fake_vllm_triton.triton = _Triton
    fake_vllm.triton_utils = fake_vllm_triton

    fake_ascend: Any = types.ModuleType("vllm_ascend")
    fake_ascend.__path__ = []
    fake_ops: Any = types.ModuleType("vllm_ascend.ops")
    fake_ops.__path__ = []
    fake_triton_pkg: Any = types.ModuleType("vllm_ascend.ops.triton")
    fake_triton_pkg.__path__ = []
    fake_utils: Any = types.ModuleType("vllm_ascend.ops.triton.triton_utils")

    def get_vectorcore_num(*, allow_uninitialized=False):
        state["getter_calls"] += 1
        if allow_uninitialized and state["vector_cores"] is None:
            return None
        assert state["vector_cores"] is not None, "Device properties not initialized."
        return state["vector_cores"]

    fake_utils.get_vectorcore_num = get_vectorcore_num

    def get_ub_size_bytes(*, require_known_capacity=False):
        state["ub_getter_calls"] += 1
        if require_known_capacity and not state["ub_detected"]:
            return None
        return state["ub_size"]

    fake_utils.get_ub_size_bytes = get_ub_size_bytes
    utils_spec = None
    if real_utils:
        # Exercise the actual initializer/getters, not a second test implementation.
        fake_vllm_triton.HAS_TRITON = True
        for op in ("insert_slice", "extract_slice", "get_element"):
            setattr(fake_vllm_triton.tl, op, object())

        def properties(_device):
            state["property_queries"] += 1
            return dict(device_properties or {})

        _Triton.runtime = types.SimpleNamespace(
            driver=types.SimpleNamespace(
                active=types.SimpleNamespace(utils=types.SimpleNamespace(get_device_properties=properties))
            )
        )
        utils_spec = importlib.util.spec_from_file_location(
            "vllm_ascend.ops.triton.triton_utils", DISPATCH.with_name("triton_utils.py")
        )
        assert utils_spec is not None and utils_spec.loader is not None
        fake_utils = importlib.util.module_from_spec(utils_spec)
    fake_common_utils: Any = types.ModuleType("vllm_ascend.utils")
    fake_common_utils.AscendDeviceType = types.SimpleNamespace(A2="A2", A3="A3", _310P="310P", A5="A5")

    def check_hardware():
        state["hardware_checks"] += 1
        if isinstance(state["hardware_valid"], type) and issubclass(state["hardware_valid"], Exception):
            raise state["hardware_valid"]("runtime identity API unavailable")
        if not state["hardware_valid"]:
            raise RuntimeError("runtime/build device mismatch")

    fake_common_utils.check_ascend_device_type = check_hardware
    fake_common_utils.get_ascend_device_type = lambda: state["device_family"]
    fake_triton_pkg.triton_utils = fake_utils
    fake_ops.triton = fake_triton_pkg
    fake_ascend.ops = fake_ops

    dispatch_name = "vllm_ascend.ops.triton.layernorm_gated_dispatch"
    dispatch_spec = importlib.util.spec_from_file_location(dispatch_name, DISPATCH)
    assert dispatch_spec is not None and dispatch_spec.loader is not None
    dispatch = importlib.util.module_from_spec(dispatch_spec)
    layer_name = "vllm_ascend.ops.triton.layernorm_gated"
    layer_spec = importlib.util.spec_from_file_location(layer_name, LAYER_NORM)
    assert layer_spec is not None and layer_spec.loader is not None
    layer = importlib.util.module_from_spec(layer_spec)
    saved = {
        name: sys.modules.get(name)
        for name in (
            "torch",
            "vllm",
            "vllm.triton_utils",
            "vllm_ascend",
            "vllm_ascend.ops",
            "vllm_ascend.utils",
            "vllm_ascend.ops.triton",
            "vllm_ascend.ops.triton.triton_utils",
            dispatch_name,
            layer_name,
        )
    }
    sys.modules.update(
        {
            "torch": fake_torch,
            "vllm": fake_vllm,
            "vllm.triton_utils": fake_vllm_triton,
            "vllm_ascend": fake_ascend,
            "vllm_ascend.ops": fake_ops,
            "vllm_ascend.utils": fake_common_utils,
            "vllm_ascend.ops.triton": fake_triton_pkg,
            "vllm_ascend.ops.triton.triton_utils": fake_utils,
            dispatch_name: dispatch,
            layer_name: layer,
        }
    )
    try:
        if utils_spec is not None:
            utils_spec.loader.exec_module(fake_utils)
        dispatch_spec.loader.exec_module(dispatch)
        layer_spec.loader.exec_module(layer)
        return layer, state, launches, saved
    except Exception:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value
        raise


def _unload_layernorm_fakes(saved):
    for name, value in saved.items():
        if value is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = value


class WrapperRouteTests(unittest.TestCase):
    def test_narrow_hoist_uses_actual_strides_and_preserves_caller_out(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        for width in (1, 64, 127):
            x = _FakeTensor((639, width), "float32", row_stride=width + 16)
            z = _FakeTensor(x.shape, x.dtype, row_stride=width + 32)
            out = _FakeTensor(x.shape, x.dtype, row_stride=width + 48)
            weight = _FakeTensor((width,), x.dtype)
            result = layer.layer_norm_fwd_npu(
                x, weight, weight, 1e-6, z=z, out=out, activation="sigmoid", norm_before_gate=False
            )
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(grid, (20,))
            self.assertEqual(kwargs["BLOCK_M"], 32)
            self.assertEqual(args[7:10], (width + 16, width + 48, width + 32))
            self.assertIs(result[0], out)
            self.assertIs(args[0], x)
            self.assertIs(args[4], z)
            self.assertEqual(result[1].shape, (639,))
        # Also preserve the no-gate launch ABI without checking a phantom stride.
        x = _FakeTensor((639, 127), "float32", row_stride=144)
        out = _FakeTensor(x.shape, x.dtype, row_stride=160)
        layer.layer_norm_fwd_npu(x, _FakeTensor((127,), x.dtype), None, 1e-6, out=out)
        self.assertEqual(launches[-1][2][7:10], (144, 160, 0))
        self.assertEqual(launches[-1][3]["BLOCK_M"], 32)
        self.assertEqual(state["name_calls"], 0)

    def test_parameter_precision_is_independent_of_native_activations(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        for width, rows, dtype, w_dtype, b_dtype, expected_bm, hoist in (
            (128, 65, "bfloat16", "float32", None, 16, False),
            (128, 639, "bfloat16", "float32", None, 32, True),
            (127, 639, "bfloat16", "float32", "float32", 32, True),
            (192, 639, "bfloat16", "float32", None, 16, True),
            (512, 65, "bfloat16", "float32", "float32", 16, False),
            (127, 639, "bfloat16", "bfloat16", "float32", 32, True),
            (127, 639, "bfloat16", "float32", "bfloat16", 32, True),
            (127, 639, "float16", "float32", None, 32, True),
            (127, 639, "float16", "float32", "float32", 32, True),
            (127, 639, "float16", "float16", "float32", 32, True),
            (127, 639, "float16", "float32", "float16", 32, True),
            (512, 65, "float16", "float32", "float32", 16, False),
        ):
            with self.subTest(width=width, rows=rows, dtype=dtype, w=w_dtype, b=b_dtype):
                x = _FakeTensor((rows, width), dtype)
                z, out = _FakeTensor(x.shape, dtype), _FakeTensor(x.shape, dtype)
                w = _FakeTensor((width,), w_dtype)
                b = _FakeTensor((width,), b_dtype) if b_dtype is not None else None
                result = layer.layer_norm_fwd_npu(
                    x, w, b, 1e-6, z=z, out=out, norm_before_gate=False, is_rms_norm=b is None
                )
                name, _, args, kw = launches[-1]
                self.assertEqual(kw["BLOCK_M"], expected_bm)
                self.assertEqual("persistent_hoist" in name, hoist)
                self.assertEqual((args[0].dtype, args[1].dtype, args[4].dtype), (dtype, dtype, dtype))
                self.assertIs(args[2], w)
                self.assertIs(args[3], b)
                self.assertIs(result[0], out)
        # The resource estimate is driven by BF16 X, not by its FP32 weight.
        x = _FakeTensor((65, 512), "bfloat16")
        with patch.object(layer, "_select_layernorm_launch", wraps=layer._select_layernorm_launch) as select:
            layer.layer_norm_fwd_npu(x, _FakeTensor((512,), "float32"), None, 1e-6, z=x, is_rms_norm=True)
            self.assertEqual(select.call_args.kwargs["element_size"], 2)
            self.assertTrue(select.call_args.kwargs["base_eligible"])
        self.assertEqual(launches[-1][3]["BLOCK_M"], 16)
        self.assertEqual(state["name_calls"], 0)

    def test_wrapper_handles_initialization_and_narrow_scope_exits(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        x = _FakeTensor((639, 127), "bfloat16")
        w = _FakeTensor((127,), x.dtype)
        for cores, ub in ((48, 196607), (40, 196607), (40, None)):
            state.update(vector_cores=cores, ub_size=ub)
            layer.layer_norm_fwd_npu(x, w, None, 1e-6)
            self.assertEqual(launches[-1][3]["BLOCK_M"], 64)
        state.update(vector_cores=40, ub_size=196608)
        layer.layer_norm_fwd_npu(x, _FakeTensor((127,), "float32"), None, 1e-6)
        self.assertEqual(launches[-1][3]["BLOCK_M"], 32)
        for kwargs in (
            {"bias": _FakeTensor((127,), "float32")},
            {"z": _FakeTensor(x.shape, "float32")},
            {"out": _FakeTensor(x.shape, "float32")},
        ):
            options = {"bias": None}
            options.update(kwargs)
            layer.layer_norm_fwd_npu(x, w, eps=1e-6, **options)
            self.assertEqual(launches[-1][3]["BLOCK_M"], 32 if "bias" in kwargs else 64)
        layer.layer_norm_fwd_npu(_FakeTensor(x.shape, "float64"), _FakeTensor((127,), "float64"), None, 1e-6)
        self.assertEqual(launches[-1][3]["BLOCK_M"], 64)
        state["vector_cores"] = None
        count = len(launches)
        layer.layer_norm_fwd_npu(x, w, None, 1e-6)
        self.assertEqual(len(launches), count + 1)
        self.assertEqual(launches[-1][3]["BLOCK_M"], 64)

    def test_adaptive_wide_public_routes(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        for rows, width, dtype, norm_before_gate, kernel, block_m, block_n in (
            (36, 513, "bfloat16", True, "_layer_norm_fwd_1pass_kernel_npu", 8, 1024),
            (37, 513, "bfloat16", True, "_layer_norm_fwd_persistent_hoist_kernel_npu", 4, 1024),
            (65, 1024, "float16", False, "_layer_norm_fwd_persistent_hoist_kernel_npu", 4, 1024),
            (144, 192, "bfloat16", True, "_layer_norm_fwd_1pass_kernel_npu", 16, 256),
            (145, 192, "bfloat16", True, "_layer_norm_fwd_persistent_hoist_kernel_npu", 16, 256),
            (145, 256, "bfloat16", True, "_layer_norm_fwd_persistent_hoist_kernel_npu", 16, 256),
            (72, 512, "bfloat16", True, "_layer_norm_fwd_1pass_kernel_npu", 16, 512),
            (73, 512, "bfloat16", True, "_layer_norm_fwd_persistent_hoist_kernel_npu", 8, 512),
            (20441, 512, "bfloat16", True, "_layer_norm_fwd_persistent_hoist_kernel_npu", 8, 512),
            (20441, 1024, "bfloat16", True, "_layer_norm_fwd_persistent_hoist_kernel_npu", 4, 1024),
            (9, 2049, "bfloat16", True, "_layer_norm_fwd_1pass_kernel_npu", 2, 4096),
            (10, 2049, "bfloat16", True, "_layer_norm_fwd_persistent_hoist_kernel_npu", 1, 4096),
            (20441, 8192, "bfloat16", True, "_layer_norm_fwd_1pass_kernel_npu", 1, 8192),
        ):
            with self.subTest(rows=rows, width=width, dtype=dtype):
                x = _FakeTensor((rows, width), dtype)
                weight = _FakeTensor((width,), dtype)
                z = _FakeTensor(x.shape, dtype)
                _, mean, rstd = layer.layer_norm_fwd_npu(
                    x, weight, None, 1e-5, z=z, norm_before_gate=norm_before_gate, is_rms_norm=True, activation="silu"
                )
                name, grid, args, kwargs = launches[-1]
                self.assertEqual(name, kernel)
                self.assertEqual((kwargs["BLOCK_M"], kwargs["BLOCK_N"], kwargs["ACTIVATION"]), (block_m, block_n, 0))
                tiles = (rows + block_m - 1) // block_m
                self.assertEqual(grid, (min(40, tiles),) if "hoist" in kernel else (tiles, 1))
                self.assertEqual(args[7:12], (width, width, width, rows, width))
                self.assertIsNone(mean)
                self.assertEqual(rstd.shape, (rows,))
        self.assertEqual(state["ub_getter_calls"], 13)
        self.assertEqual(state["name_calls"], 0)

    def test_adaptive_wide_public_route_admits_common_modes(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        x = _FakeTensor((65, 513), "bfloat16")
        weight = _FakeTensor((513,), "bfloat16")
        z = _FakeTensor(x.shape, x.dtype)
        for case, overrides, bm in (
            ("sigmoid", {"activation": "sigmoid"}, 4),
            ("LayerNorm", {"is_rms_norm": False}, 4),
            ("bias", {"bias": weight}, 4),
            ("no gate", {"z": None}, 8),
            ("opposite gate order", {"norm_before_gate": False}, 4),
        ):
            with self.subTest(case=case):
                options = {"z": z, "weight": weight, "bias": None, "is_rms_norm": True}
                options.update(overrides)
                layer.layer_norm_fwd_npu(x, eps=1e-5, **options)
                name, _, _, kwargs = launches[-1]
                expected_kernel = (
                    "_layer_norm_fwd_1pass_kernel_npu"
                    if case == "no gate"
                    else "_layer_norm_fwd_persistent_hoist_kernel_npu"
                )
                self.assertEqual(name, expected_kernel)
                self.assertEqual((kwargs["BLOCK_M"], kwargs["BLOCK_N"]), (bm, 1024))

        x = _FakeTensor((65, 1025), "float16")
        weight = _FakeTensor((1025,), "float16")
        z = _FakeTensor(x.shape, x.dtype)
        layer.layer_norm_fwd_npu(x, weight, None, 1e-5, z=z, norm_before_gate=False, is_rms_norm=True)
        name, _, _, kwargs = launches[-1]
        self.assertEqual(name, "_layer_norm_fwd_persistent_hoist_kernel_npu")
        self.assertEqual((kwargs["BLOCK_M"], kwargs["BLOCK_N"]), (2, 2048))
        self.assertEqual(state["ub_getter_calls"], 6)

    def test_wide_parameter_precision_strides_and_caller_output(self):
        layer, _, launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        for rows, width, dtype, post, bm, hoist in (
            (36, 513, "bfloat16", True, 8, False),
            (37, 513, "bfloat16", True, 4, True),
            (19, 1025, "bfloat16", True, 2, True),
            (10, 2049, "bfloat16", True, 1, True),
            (65, 4097, "bfloat16", True, 1, False),
            (36, 1024, "float16", False, 8, False),
            (37, 1024, "float16", False, 4, True),
        ):
            with self.subTest(rows=rows, width=width, dtype=dtype):
                x = _FakeTensor((rows, width), dtype, row_stride=width + 16)
                z = _FakeTensor(x.shape, dtype, row_stride=width + 32)
                out = _FakeTensor(x.shape, dtype, row_stride=width + 48)
                w = _FakeTensor((width,), "float32")
                result = layer.layer_norm_fwd_npu(
                    x, w, None, 1e-6, z=z, out=out, norm_before_gate=post, is_rms_norm=True
                )
                name, grid, args, kw = launches[-1]
                self.assertEqual("persistent_hoist" in name, hoist)
                self.assertEqual(kw["BLOCK_M"], bm)
                self.assertEqual(args[7:10], (width + 16, width + 48, width + 32))
                self.assertIs(args[2], w)
                self.assertIs(result[0], out)
                self.assertEqual(grid, (min(40, (rows + bm - 1) // bm),) if hoist else ((rows + bm - 1) // bm, 1))

    def test_public_grid_uses_runtime_cores_and_available_tiles(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        for cores, rows, width, bm, grid, hoist in (
            (48, 352, 128, 16, (22, 1), False),
            (48, 353, 128, 32, (12,), True),
            (48, 1536, 128, 32, (48,), True),
            (48, 1537, 128, 32, (48,), True),
            (48, 88, 512, 16, (6, 1), False),
            (48, 89, 512, 8, (12,), True),
            (80, 608, 128, 16, (38, 1), False),
            (80, 609, 128, 32, (20,), True),
            (80, 3072, 128, 32, (80,), True),
        ):
            with self.subTest(cores=cores, rows=rows, width=width):
                state.update(vector_cores=cores, ub_size=196608)
                x = _FakeTensor((rows, width), "bfloat16")
                layer.layer_norm_fwd_npu(x, _FakeTensor((width,), x.dtype), None, 1e-6, z=x, is_rms_norm=True)
                name, actual_grid, args, kwargs = launches[-1]
                self.assertEqual(actual_grid, grid)
                self.assertEqual(kwargs["BLOCK_M"], bm)
                self.assertEqual(kwargs["BLOCK_N"], 1 << (width - 1).bit_length())
                self.assertEqual(
                    name, "_layer_norm_fwd_persistent_hoist_kernel_npu" if hoist else "_layer_norm_fwd_1pass_kernel_npu"
                )
                if hoist:
                    self.assertEqual(args[13], (rows + bm - 1) // bm)

    def test_activation_ids_reach_all_launch_routes(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        try:
            self.assertEqual(layer._activation_id("swish"), layer._activation_id("silu"))
            for rows, columns, group_size, kernel, block_m, norm_before_gate, rms in (
                (288, 128, None, "_layer_norm_fwd_1pass_kernel_npu", 16, True, False),
                (289, 128, None, "_layer_norm_fwd_persistent_hoist_kernel_npu", 32, False, True),
                (65, 256, 128, "_layer_norm_fwd_1pass_kernel_npu", 16, False, False),
            ):
                for activation, expected in (("swish", 0), ("sigmoid", 1)):
                    with self.subTest(rows=rows, activation=activation, before=norm_before_gate, rms=rms):
                        x = _FakeTensor((rows, columns), "float32")
                        weight = _FakeTensor((columns,), "float32")
                        layer.layer_norm_fwd_npu(
                            x,
                            weight,
                            None,
                            1e-5,
                            z=x,
                            group_size=group_size,
                            norm_before_gate=norm_before_gate,
                            is_rms_norm=rms,
                            activation=activation,
                        )
                        name, _, _, kwargs = launches[-1]
                        self.assertEqual((name, kwargs["BLOCK_M"], kwargs["ACTIVATION"]), (kernel, block_m, expected))
                        self.assertEqual(kwargs["NORM_BEFORE_GATE"], norm_before_gate)
                        self.assertEqual(kwargs["IS_RMS_NORM"], rms)
            for rows in (288, 289):
                count = len(launches)
                with self.assertRaisesRegex(ValueError, "Unsupported activation: relu"):
                    layer.layer_norm_fwd_npu(
                        _FakeTensor((rows, 128), "float16"),
                        _FakeTensor((128,), "float16"),
                        None,
                        1e-5,
                        activation="relu",
                    )
                self.assertEqual(len(launches), count)
        finally:
            _unload_layernorm_fakes(saved)

    def test_grouped_fallback_preserves_unknown_property_behavior(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        state["vector_cores"] = None
        state["ub_size"] = None
        try:
            for rows, groups in ((65, 2),):
                for width in (63, 192):
                    for rms, gate_before in ((False, False), (True, True)):
                        with self.subTest(rows=rows, groups=groups, width=width, rms=rms):
                            columns = width * groups
                            x = _FakeTensor((rows, columns), "bfloat16")
                            weight = _FakeTensor((columns,), "bfloat16")
                            bias = None if rms else _FakeTensor((columns,), "bfloat16")
                            z = _FakeTensor((rows, columns), "bfloat16")
                            out = _FakeTensor((rows, columns), "bfloat16")
                            result = layer.layer_norm_fwd_npu(
                                x,
                                weight,
                                bias,
                                1e-6,
                                z=z,
                                out=out,
                                group_size=width,
                                norm_before_gate=not gate_before,
                                is_rms_norm=rms,
                            )
                            name, grid, args, kwargs = launches[-1]
                            self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
                            self.assertEqual(grid, ((rows + 63) // 64, groups))
                            self.assertEqual(len(args), 13)
                            self.assertEqual(args[7:13], (columns, columns, columns, rows, width, 1e-6))
                            self.assertEqual(
                                (kwargs["BLOCK_M"], kwargs["BLOCK_N"]), (64, 1 << (width - 1).bit_length())
                            )
                            self.assertEqual(kwargs["NORM_BEFORE_GATE"], not gate_before)
                            self.assertEqual(kwargs["IS_RMS_NORM"], rms)
                            self.assertIs(result[0], out)
                            self.assertIs(args[0], x)
                            self.assertIs(args[1], out)
                            self.assertIs(args[2], weight)
                            self.assertIs(args[3], bias)
                            self.assertIs(args[4], z)
                            self.assertIs(args[5], result[1])
                            self.assertIs(args[6], result[2])
                            if rms:
                                self.assertIsNone(result[1])
                            else:
                                self.assertEqual(result[1].shape, (groups * rows,))
                            self.assertEqual(result[2].shape, (groups * rows,))
            self.assertEqual(state["getter_calls"], len(launches))
            self.assertEqual(state["ub_getter_calls"], len(launches))
        finally:
            _unload_layernorm_fakes(saved)


class GroupedWrapperTests(unittest.TestCase):
    def test_initialized_grouped_public_route_and_group_major_shapes(self):
        layer, state, launches, saved = _load_layernorm_with_fakes(
            real_utils=True, device_properties={"num_aicore": 20, "num_vectorcore": 40, "max_shared_mem": 1}
        )
        self.addCleanup(_unload_layernorm_fakes, saved)
        utils = sys.modules["vllm_ascend.ops.triton.triton_utils"]
        utils.init_device_properties_triton()
        for rows, rms, post in ((60, True, False), (60, False, True), (639, True, True)):
            x = _FakeTensor((rows, 384), "bfloat16", row_stride=400)
            z = _FakeTensor(x.shape, x.dtype, row_stride=416)
            out = _FakeTensor(x.shape, x.dtype, row_stride=432)
            weight = _FakeTensor((384,), "float32")
            bias = None if rms else _FakeTensor((384,), x.dtype)
            result = layer.layer_norm_fwd_npu(
                x, weight, bias, 1e-6, z=z, out=out, group_size=192, is_rms_norm=rms, norm_before_gate=post
            )
            name, grid, args, kw = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
            self.assertEqual(grid, ((rows + 15) // 16, 2))
            self.assertEqual((kw["BLOCK_M"], kw["BLOCK_N"]), (16, 256))
            self.assertEqual(args[7:13], (400, 432, 416, rows, 192, 1e-6))
            self.assertIs(result[0], out)
            self.assertEqual(result[2].shape, (2 * rows,))
            self.assertEqual(result[1] is None, rms)
            if not rms:
                self.assertEqual(result[1].shape, (2 * rows,))
        self.assertEqual(state["property_queries"], 1)
        self.assertEqual(state["hardware_checks"], 1)


class DevicePropertyTests(unittest.TestCase):
    def test_fresh_public_caller_keeps_legacy_launch_without_query(self):
        layer, state, launches, saved = _load_layernorm_with_fakes(real_utils=True)
        self.addCleanup(_unload_layernorm_fakes, saved)
        utils = sys.modules["vllm_ascend.ops.triton.triton_utils"]
        for getter in (utils.get_vectorcore_num, utils.get_ub_size_bytes):
            with self.assertRaisesRegex(AssertionError, "not initialized"):
                getter()
        self.assertIsNone(utils.get_vectorcore_num(allow_uninitialized=True))
        self.assertIsNone(utils.get_ub_size_bytes(require_known_capacity=True))
        x = _FakeTensor((128, 128), "bfloat16")
        w = _FakeTensor((128,), x.dtype)
        layer.layer_norm_fwd_npu(x, w, None, 1e-6)
        self.assertEqual(launches[-1][1], (2, 1))
        self.assertEqual(launches[-1][3]["BLOCK_M"], 64)
        with self.assertRaisesRegex(ValueError, "Unsupported activation"):
            layer.layer_norm_fwd_npu(x, w, None, 1e-6, activation="relu")
        with self.assertRaises(AssertionError):
            layer.layer_norm_fwd_npu(x, _FakeTensor((127,), x.dtype), None, 1e-6)
        self.assertEqual(state["property_queries"], 0)

    def test_detected_and_default_ub_follow_distinct_public_routes(self):
        for extra, detected in (
            ({}, None),
            ({"ub_size": 0}, None),
            ({"ub_size": 1}, None),
            ({"ub_size": 128 * 1024}, 128 * 1024),
            ({"ub_size": 192 * 1024}, 192 * 1024),
            ({"ub_size": 384 * 1024}, 384 * 1024),
            ({"ub_size": 1, "max_ub_size": 192 * 1024}, 192 * 1024),
        ):
            with self.subTest(properties=extra):
                layer, state, launches, saved = _load_layernorm_with_fakes(
                    real_utils=True,
                    device_properties={"num_aicore": 20, "num_vectorcore": 40, **extra},
                )
                try:
                    state["device_family"] = "310P"
                    utils = sys.modules["vllm_ascend.ops.triton.triton_utils"]
                    utils.init_device_properties_triton()
                    self.assertEqual(utils.get_vectorcore_num(), 40)
                    self.assertEqual(utils.get_ub_size_bytes(), detected or 192 * 1024)
                    self.assertEqual(utils.get_ub_size_bytes(require_known_capacity=True), detected)
                    # Same numerical 192KiB must not erase detected/default provenance.
                    adaptive = detected is not None and detected >= 192 * 1024
                    for rows, width, adaptive_bm in ((128, 128, 16), (639, 128, 32), (60, 192, 16)):
                        x = _FakeTensor((rows, width), "bfloat16")
                        w = _FakeTensor((width,), "float32")
                        out = _FakeTensor(x.shape, x.dtype)
                        result = layer.layer_norm_fwd_npu(x, w, None, 1e-6, z=x, out=out, is_rms_norm=True)
                        self.assertEqual(launches[-1][3]["BLOCK_M"], adaptive_bm if adaptive else 64)
                        self.assertEqual("persistent_hoist" in launches[-1][0], adaptive and rows == 639)
                        self.assertIs(result[0], out)
                    utils.init_device_properties_triton()
                    self.assertEqual(state["property_queries"], 1)
                finally:
                    _unload_layernorm_fakes(saved)

    def test_default_capacity_requires_validated_supported_hardware(self):
        for family, valid, available, qualified in (
            ("A2", True, True, True),
            ("A3", True, True, True),
            ("310P", True, True, False),
            ("A5", True, True, False),
            ("unknown", True, True, False),
            ("A2", False, True, False),
            ("A2", AttributeError, True, False),
            ("A2", True, False, False),
        ):
            with self.subTest(family=family, valid=valid, available=available):
                layer, state, launches, saved = _load_layernorm_with_fakes(
                    real_utils=True, device_properties={"num_aicore": 20, "num_vectorcore": 40, "max_shared_mem": 1}
                )
                try:
                    state.update(device_family=family, hardware_valid=valid)
                    if not available:
                        del sys.modules["vllm_ascend.utils"].check_ascend_device_type
                    utils = sys.modules["vllm_ascend.ops.triton.triton_utils"]
                    utils.init_device_properties_triton()
                    self.assertEqual(utils.get_ub_size_bytes(), 192 * 1024)
                    self.assertEqual(
                        utils.get_ub_size_bytes(require_known_capacity=True), 192 * 1024 if qualified else None
                    )
                    self.assertEqual(utils._UB_SIZE_SOURCE, "device_default" if qualified else "compatibility_default")
                    for rows, width, bm in ((128, 128, 16), (639, 128, 32), (60, 192, 16)):
                        x = _FakeTensor((rows, width), "bfloat16")
                        layer.layer_norm_fwd_npu(x, _FakeTensor((width,), x.dtype), None, 1e-6, z=x, is_rms_norm=True)
                        self.assertEqual(launches[-1][3]["BLOCK_M"], bm if qualified else 64)
                    utils.init_device_properties_triton()
                    self.assertEqual(state["property_queries"], 1)
                    self.assertEqual(state["hardware_checks"], int(available))
                finally:
                    _unload_layernorm_fakes(saved)

    def test_existing_property_keys_and_cached_reads_are_reused(self):
        layer, state, _, saved = _load_layernorm_with_fakes(real_utils=True)
        self.addCleanup(_unload_layernorm_fakes, saved)
        utils = sys.modules["vllm_ascend.ops.triton.triton_utils"]
        # Each accepted key uses the original parsing loop, including float reports.
        for key in utils._UB_SIZE_PROPERTY_KEYS:
            with self.subTest(key=key):
                utils._NUM_AICORE = utils._NUM_VECTORCORE = utils._UB_SIZE_BYTES = -1
                utils._UB_SIZE_SOURCE = None
                state_before = state["property_queries"]
                with patch.object(
                    utils.triton.runtime.driver.active.utils,
                    "get_device_properties",
                    return_value={"num_aicore": 20, "num_vectorcore": 40, key: 196608.0},
                ) as query:
                    utils.init_device_properties_triton()
                    for _ in range(2):
                        self.assertEqual(utils.get_vectorcore_num(allow_uninitialized=True), 40)
                        self.assertEqual(utils.get_ub_size_bytes(require_known_capacity=True), 196608)
                        self.assertEqual(utils.get_ub_size_bytes(), 196608)
                    query.assert_called_once_with(0)
                self.assertEqual(state["property_queries"], state_before)


if __name__ == "__main__":
    unittest.main()
