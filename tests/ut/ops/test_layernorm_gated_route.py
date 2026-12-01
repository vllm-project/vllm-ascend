"""Host checks for gated normalization routing and accuracy assertions."""

import ast
import importlib.util
import math
import sys
import types
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from tests.accuracy_utils import TOLERANCES, assert_reference_accuracy

ROOT = Path(__file__).resolve().parents[3]
LAYER_NORM = ROOT / "vllm_ascend" / "ops" / "triton" / "layernorm_gated.py"
DISPATCH = ROOT / "vllm_ascend" / "ops" / "triton" / "layernorm_gated_dispatch.py"


class RouteSourceTests(unittest.TestCase):
    def test_gate_branches_preserve_both_activations(self):
        # Execute the actual scalar gate branch AST, without emulating the kernel.
        tree = ast.parse(LAYER_NORM.read_text())
        kernels = [node for node in tree.body if isinstance(node, ast.FunctionDef) and "kernel_npu" in node.name]
        self.assertEqual(len(kernels), 2)
        for kernel in kernels:
            branches = [
                node
                for node in ast.walk(kernel)
                if isinstance(node, ast.If) and ast.unparse(node.test) == "ACTIVATION == 0"
            ]
            self.assertEqual(len(branches), 2)
            for branch in branches:
                code = compile(ast.fix_missing_locations(ast.Module(body=[branch], type_ignores=[])), "gate", "exec")
                for activation in (0, 1):
                    for z in (-2.0, 0.0, 1.5):
                        with self.subTest(kernel=kernel.name, activation=activation, z=z):
                            state = {
                                "ACTIVATION": activation,
                                "x": 2.5,
                                "y": 2.5,
                                "z": z,
                                "tl": types.SimpleNamespace(sigmoid=lambda value: 1 / (1 + math.exp(-value))),
                            }
                            exec(code, state)
                            target = branch.body[0].target.id
                            gate = 1 / (1 + math.exp(-z))
                            self.assertAlmostEqual(state[target], 2.5 * gate * (z if activation == 0 else 1))

    def test_layernorm_statistics_exclude_poisoned_column_tail(self):
        # Execute the actual gate/statistics AST with CPU tensors. This checks
        # column masking semantics, not Triton lowering or device numerics.
        tree = ast.parse(LAYER_NORM.read_text())
        kernels = [node for node in tree.body if isinstance(node, ast.FunctionDef) and "kernel_npu" in node.name]
        tl = types.SimpleNamespace(
            sigmoid=torch.sigmoid, where=torch.where, sum=lambda value, axis: value.sum(dim=axis)
        )
        for kernel in kernels:
            pre_gate = next(
                node
                for node in ast.walk(kernel)
                if isinstance(node, ast.If) and ast.unparse(node.test) == "not NORM_BEFORE_GATE"
            )
            statistics = next(
                node
                for node in ast.walk(kernel)
                if isinstance(node, ast.If)
                and ast.unparse(node.test) == "not IS_RMS_NORM"
                and any(
                    isinstance(child, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "mean" for t in child.targets)
                    for child in node.body
                )
            )
            code = compile(
                ast.fix_missing_locations(ast.Module(body=[pre_gate, *statistics.body[:3]], type_ignores=[])),
                "statistics",
                "exec",
            )
            for width in (127, 128, 384):
                block_n = 1 << (width - 1).bit_length()
                valid_x = torch.linspace(-2.0, 2.0, 2 * width).reshape(2, width)
                valid_z = torch.linspace(-1.0, 1.0, 2 * width).reshape(2, width)
                for post in (False, True):
                    for activation in (0, 1):
                        for poison in (1000.0, float("nan"), float("inf")):
                            with self.subTest(
                                kernel=kernel.name, width=width, post=post, activation=activation, poison=poison
                            ):
                                x = torch.full((2, block_n), poison)
                                z = torch.full_like(x, poison)
                                x[:, :width], z[:, :width] = valid_x, valid_z
                                expected = valid_x.clone()
                                if not post:
                                    gate = torch.sigmoid(valid_z)
                                    expected *= valid_z * gate if activation == 0 else gate
                                expected_mean = expected.mean(dim=1)
                                expected_var = (expected - expected_mean[:, None]).square().mean(dim=1)
                                state = {
                                    "x": x,
                                    "z": z,
                                    "N": width,
                                    "col_mask": torch.arange(block_n) < width,
                                    "NORM_BEFORE_GATE": post,
                                    "ACTIVATION": activation,
                                    "tl": tl,
                                }
                                exec(code, state)
                                torch.testing.assert_close(state["mean"], expected_mean)
                                torch.testing.assert_close(state["var"], expected_var)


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


def _load_layernorm_with_fakes():
    """Load the public wrapper with only stdlib fake torch/Triton modules."""
    launches: list[tuple[Any, ...]] = []
    state: dict[str, Any] = {
        "device_name": "UnknownAscendModel",
        "vector_cores": 40,
        "name_calls": 0,
        "getter_calls": 0,
        "ub_size": 196608,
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
        def jit(**_kwargs):
            return lambda function: _FakeKernel(function.__name__, launches)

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

    def get_vectorcore_num():
        state["getter_calls"] += 1
        assert state["vector_cores"] is not None, "Device properties not initialized."
        return state["vector_cores"]

    fake_utils.get_vectorcore_num = get_vectorcore_num

    def get_ub_size_bytes():
        state["ub_getter_calls"] += 1
        return state["ub_size"]

    fake_utils.get_ub_size_bytes = get_ub_size_bytes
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
            "vllm_ascend.ops.triton": fake_triton_pkg,
            "vllm_ascend.ops.triton.triton_utils": fake_utils,
            dispatch_name: dispatch,
            layer_name: layer,
        }
    )
    try:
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
        with self.assertRaisesRegex(AssertionError, "not initialized"):
            layer.layer_norm_fwd_npu(x, w, None, 1e-6)
        self.assertEqual(len(launches), count)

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

    def test_general_bn256_hoist_and_resource_guards(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        self.addCleanup(_unload_layernorm_fakes, saved)
        x = _FakeTensor((625, 192), "bfloat16")
        weight = _FakeTensor((192,), "bfloat16")
        z = _FakeTensor(x.shape, x.dtype)
        padded_z = _FakeTensor(x.shape, x.dtype)
        padded_z.stride = lambda dim: 1 if dim == -1 else 200
        for overrides in (
            {"activation": "sigmoid"},
            {"is_rms_norm": False},
            {"bias": weight},
            {"z": None},
            {"norm_before_gate": False},
            {"out": _FakeTensor(x.shape, x.dtype)},
            {"z": padded_z},
            {"weight": _FakeTensor(weight.shape, "float32")},
        ):
            with self.subTest(overrides=overrides):
                options = {"weight": weight, "bias": None, "z": z, "is_rms_norm": True}
                options.update(overrides)
                layer.layer_norm_fwd_npu(x, eps=1e-5, **options)
                self.assertEqual(launches[-1][0], "_layer_norm_fwd_persistent_hoist_kernel_npu")
                self.assertEqual(launches[-1][3]["BLOCK_M"], 32 if overrides.get("z", z) is None else 16)
        for cores, ub_bytes, expected_bm in ((48, 196607, 64), (40, 196607, 64)):
            with self.subTest(cores=cores, ub_bytes=ub_bytes):
                state.update(vector_cores=cores, ub_size=ub_bytes)
                layer.layer_norm_fwd_npu(x, weight, None, 1e-5, z=z, is_rms_norm=True)
                self.assertEqual(launches[-1][0], "_layer_norm_fwd_1pass_kernel_npu")
                self.assertEqual(launches[-1][3]["BLOCK_M"], expected_bm)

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
            for rows, columns, group_size, kernel, block_m in (
                (288, 128, None, "_layer_norm_fwd_1pass_kernel_npu", 16),
                (289, 128, None, "_layer_norm_fwd_persistent_hoist_kernel_npu", 32),
                (65, 256, 128, "_layer_norm_fwd_1pass_kernel_npu", 64),
            ):
                for activation, expected in (("swish", 0), ("silu", 0), ("sigmoid", 1)):
                    for norm_before_gate in (True, False):
                        for rms in (True, False):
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
                                self.assertEqual(
                                    (name, kwargs["BLOCK_M"], kwargs["ACTIVATION"]), (kernel, block_m, expected)
                                )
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

    def test_grouped_baseline_launch_needs_no_initialized_resource_getters(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        state["vector_cores"] = None
        state["ub_size"] = None
        try:
            for rows, groups in ((65, 2), (65536, 4)):
                for width in (63, 128, 192, 512, 513):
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
            self.assertEqual(state["getter_calls"], 0)
            self.assertEqual(state["ub_getter_calls"], 0)
        finally:
            _unload_layernorm_fakes(saved)

    def test_public_wrapper_launch_contract_and_fallbacks(self):
        layer, state, launches, saved = _load_layernorm_with_fakes()
        try:

            def call(
                rows,
                columns=128,
                dtype="bfloat16",
                group_size=None,
                out=None,
                bias=True,
                z=False,
                norm_before_gate=True,
                is_rms_norm=False,
                device_type="npu",
            ):
                x = _FakeTensor((rows, columns), dtype, device_type)
                weight = _FakeTensor((columns,), dtype, device_type)
                bias = _FakeTensor((columns,), dtype, device_type) if bias else None
                z = _FakeTensor((rows, columns), dtype, device_type) if z else None
                return layer.layer_norm_fwd_npu(
                    x,
                    weight,
                    bias,
                    1e-5,
                    z=z,
                    out=out,
                    group_size=group_size,
                    norm_before_gate=norm_before_gate,
                    is_rms_norm=is_rms_norm,
                )

            caller_out = _FakeTensor((288, 128), "bfloat16")
            returned = call(288, out=caller_out)
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
            self.assertEqual(grid, (18, 1))
            self.assertEqual(len(args), 13)
            self.assertEqual((kwargs["BLOCK_M"], kwargs["BLOCK_N"]), (16, 128))
            self.assertIs(returned[0], caller_out)
            self.assertIs(returned[0], args[1])
            self.assertEqual(returned[1].shape, (288,))
            self.assertEqual(returned[2].shape, (288,))
            self.assertIs(returned[1], args[5])
            self.assertIs(returned[2], args[6])

            call(288)
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
            self.assertEqual(grid, (18, 1))
            self.assertEqual(len(args), 13)
            self.assertEqual((kwargs["BLOCK_M"], kwargs["BLOCK_N"]), (16, 128))
            self.assertEqual(kwargs["NORM_BEFORE_GATE"], True)
            self.assertEqual(kwargs["IS_RMS_NORM"], False)

            rms_result = call(
                288,
                bias=False,
                z=True,
                norm_before_gate=False,
                is_rms_norm=True,
            )
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
            self.assertIsNone(args[3])
            self.assertIsNotNone(args[4])
            self.assertIsNone(rms_result[1])
            self.assertEqual(rms_result[2].shape, (288,))
            self.assertIs(rms_result[2], args[6])
            self.assertEqual(kwargs["NORM_BEFORE_GATE"], False)
            self.assertEqual(kwargs["IS_RMS_NORM"], True)

            call(639)
            self.assertEqual(launches[-1][0], "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(launches[-1][1], (20,))
            self.assertEqual(launches[-1][3]["BLOCK_M"], 32)

            call(289)
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(grid, (10,))
            self.assertEqual(len(args), 14)
            self.assertEqual(args[13], 10)
            self.assertEqual(kwargs["BLOCK_M"], 32)

            call(640)
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(grid, (20,))
            self.assertEqual(len(args), 14)
            self.assertEqual(args[13], 20)
            self.assertEqual(kwargs["BLOCK_M"], 32)

            call(20449)
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(grid, (40,))
            self.assertEqual(len(args), 14)
            self.assertEqual(args[13], 640)
            self.assertEqual(kwargs["BLOCK_M"], 32)

            call(2048, columns=256, group_size=128)
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
            self.assertEqual(grid, (32, 2))
            self.assertEqual(kwargs["BLOCK_M"], 64)

            call(287, bias=False, z=True)
            name, grid, args, kwargs = launches[-1]
            self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
            self.assertEqual(grid, (18, 1))
            self.assertEqual(kwargs["BLOCK_M"], 16)
            self.assertIsNone(args[3])
            self.assertIsNotNone(args[4])
            self.assertEqual(args[5].shape, (287,))
            self.assertEqual(args[6].shape, (287,))

            # Supported FP32 uses the same route; no product-name lookup is needed.
            before_name_calls = state["name_calls"]
            before_getter_calls = state["getter_calls"]
            call(20449, dtype="float32")
            self.assertEqual(launches[-1][0], "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(launches[-1][3]["BLOCK_M"], 32)
            self.assertEqual(state["name_calls"], before_name_calls)
            self.assertEqual(state["getter_calls"], before_getter_calls + 1)

            state["device_name"] = "AnotherUnknownAscendModel"
            call(20449)
            self.assertEqual(launches[-1][0], "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(state["name_calls"], before_name_calls)

            call(64, columns=256)
            self.assertEqual(launches[-1][3]["BLOCK_M"], 16)
            self.assertEqual(launches[-1][3]["BLOCK_N"], 256)
            self.assertEqual(state["ub_getter_calls"], 11)

            for group_size, block_n in (
                (129, 256),
                (192, 256),
                (256, 256),
                (257, 512),
                (384, 512),
                (512, 512),
            ):
                call(65, columns=group_size)
                name, grid, args, kwargs = launches[-1]
                self.assertEqual(name, "_layer_norm_fwd_1pass_kernel_npu")
                self.assertEqual((grid, args[10], args[11]), ((5, 1), 65, group_size))
                self.assertEqual(kwargs["BLOCK_M"], 16)
                self.assertEqual(kwargs["BLOCK_N"], block_n)

            # Routing uses per-group width, not the total tensor width.
            before_ub_calls = state["ub_getter_calls"]
            call(65, columns=384, group_size=128)
            self.assertEqual(launches[-1][1], (2, 3))
            self.assertEqual(launches[-1][2][11], 128)
            self.assertEqual(launches[-1][3]["BLOCK_M"], 64)
            self.assertEqual(launches[-1][3]["BLOCK_N"], 128)
            self.assertEqual(state["ub_getter_calls"], before_ub_calls)

            call(65, columns=384, group_size=192)
            self.assertEqual(launches[-1][1], (2, 2))
            self.assertEqual(launches[-1][2][11], 192)
            self.assertEqual(launches[-1][3]["BLOCK_M"], 64)
            self.assertEqual(launches[-1][3]["BLOCK_N"], 256)
            self.assertEqual(state["ub_getter_calls"], before_ub_calls)

            for ub_size in (196607, None):
                state["ub_size"] = ub_size
                call(65, columns=192)
                self.assertEqual(launches[-1][3]["BLOCK_M"], 64)
                self.assertEqual(launches[-1][3]["BLOCK_N"], 256)

            state["ub_size"] = 196608
            before_ub_calls = state["ub_getter_calls"]
            call(65, columns=513)
            self.assertEqual(launches[-1][0], "_layer_norm_fwd_persistent_hoist_kernel_npu")
            self.assertEqual(launches[-1][1], (17,))
            self.assertEqual(launches[-1][3]["BLOCK_M"], 4)
            self.assertEqual(launches[-1][3]["BLOCK_N"], 1024)
            before_ub_calls += 1
            self.assertEqual(state["ub_getter_calls"], before_ub_calls)

            state["vector_cores"] = None
            with self.assertRaisesRegex(AssertionError, "Device properties not initialized"):
                call(65, columns=256)
            self.assertEqual(state["ub_getter_calls"], before_ub_calls)
            state["vector_cores"] = 40

            before_ub_calls = state["ub_getter_calls"]
            call(65, columns=256, device_type="cpu")
            self.assertEqual(launches[-1][3]["BLOCK_M"], 64)
            self.assertEqual(launches[-1][3]["BLOCK_N"], 256)
            self.assertEqual(state["ub_getter_calls"], before_ub_calls)

            state["vector_cores"] = None
            with self.assertRaisesRegex(AssertionError, "Device properties not initialized"):
                call(288)

            for device_type in ("cpu", "cuda"):
                before_getter_calls = state["getter_calls"]
                state["vector_cores"] = 40
                call(289, device_type=device_type)
                self.assertEqual(launches[-1][0], "_layer_norm_fwd_1pass_kernel_npu")
                self.assertEqual(launches[-1][3]["BLOCK_M"], 64)
                self.assertEqual(state["getter_calls"], before_getter_calls)
                self.assertEqual(state["name_calls"], 0)
        finally:
            _unload_layernorm_fakes(saved)


if __name__ == "__main__":
    unittest.main()
