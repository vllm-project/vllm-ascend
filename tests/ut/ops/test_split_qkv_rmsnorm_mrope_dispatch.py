"""Host-only Split-QKV MRoPE contracts, dispatch, arithmetic and ownership."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
import os
import sys
import unittest
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar, cast
from unittest import mock
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parents[3]
OP_DIR = ROOT / "vllm_ascend/ops/triton/linearnorm"
OP_PATH = OP_DIR / "split_qkv_rmsnorm_mrope.py"
ENV_PATH = ROOT / "vllm_ascend/envs.py"


def _legacy_options(grouped):
    return {
        "HEAD_GROUPED": grouped,
        "WEIGHT_OFFSET": 0.0,
        "positions_ptr": None,
        "position_stride_axis": None,
        "position_stride_token": None,
        "cache_stride": None,
        "cache_rows": None,
        "GATHER_CACHE": False,
    }


ENV_NAME = "VLLM_ASCEND_SPLIT_QKV_RMSNORM_MROPE_BLOCK_M"


def _load_source_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _operator_module(*, source_text=None, torch_module=None):
    """Import the entire operator with external dependencies stubbed; no JIT/device."""

    def jit(function=None, **kwargs):
        def decorate(fn):
            signature = inspect.signature(fn)

            @wraps(fn)
            def invoke(*args, **kw):
                bound = signature.bind(*args, **kw)
                for name, value in bound.arguments.items():
                    if type(value) is int and name not in fn.__annotations__:
                        dtype = np.int32 if -(2**31) <= value < 2**31 else np.int64
                        bound.arguments[name] = _array(np.asarray(value, dtype=dtype))
                return fn(*bound.args, **bound.kwargs)

            return invoke

        return decorate(function) if function is not None else decorate

    external = {
        "vllm.triton_utils": SimpleNamespace(
            tl=SimpleNamespace(constexpr=object),
            triton=SimpleNamespace(jit=jit, autotune=lambda **kw: lambda fn: fn, Config=lambda *a, **kw: (a, kw)),
        ),
        "vllm.utils.torch_utils": SimpleNamespace(direct_register_custom_op=Mock()),
        "vllm_ascend.ops.triton.triton_utils": SimpleNamespace(
            extract_slice=_slice,
            insert_slice=_insert,
            get_ub_size_bytes=lambda: 196608,
            get_vectorcore_num=lambda: 40,
            init_device_properties_triton=lambda: None,
        ),
        "torch": torch if torch_module is None else torch_module,
    }
    module = ModuleType("_test_mrope_operator")
    module.__package__ = "_test_mrope_operator_package"
    with mock.patch.dict(sys.modules, external):
        if source_text is None:
            spec = importlib.util.spec_from_file_location(module.__name__, OP_PATH)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        else:
            exec(compile(source_text, str(OP_PATH), "exec"), module.__dict__)
    return module


class _Launch:
    def __init__(self):
        self.calls = []
        self.options = []

    def __getitem__(self, grid):
        def record(*args, **kwargs):
            self.calls.append((grid, args))
            self.options.append(kwargs)

        return record


def _wrapper_namespace(contracts, helper, cores=40, *, source_text=None):
    torch_stub = SimpleNamespace(
        Tensor=_Tensor, bfloat16="bfloat16", empty=lambda *shape, **kwargs: _tensor(shape, **kwargs)
    )
    namespace = _operator_module(source_text=source_text, torch_module=torch_stub).__dict__
    m1, m2 = _Launch(), _Launch()
    namespace.update(
        get_ub_size_bytes=helper,
        get_vectorcore_num=lambda: cores,
        working_set=contracts.working_set,
        split_qkv_rmsnorm_mrope_kernel=m1,
        _M2_KERNEL=m2,
    )
    return namespace, m1, m2


class _Device:
    def __init__(self, name):
        self.name = name
        self.type = name.split(":")[0]

    def __eq__(self, other):
        return isinstance(other, _Device) and self.name == other.name


class _Tensor:
    def __init__(self, shape, dtype="bfloat16", device="npu:0", contiguous=True):
        self.shape, self.dtype = tuple(shape), dtype
        self.device = _Device(device) if isinstance(device, str) else device
        self.contiguous = contiguous

    def is_contiguous(self):
        return self.contiguous


def _tensor(shape, **kwargs):
    return _Tensor(shape, **kwargs)


def _t1_args(hq, hkv):
    """Keep the packed layout valid while varying the head geometry."""
    return (
        _tensor((1, 2 * (hq + hkv) * 256)),
        _tensor((256,)),
        _tensor((256,)),
        _tensor((3, 1, 64)),
        hq,
        hkv,
        256,
        1e-6,
        [11, 11, 10],
        True,
    )


def _load_contracts():
    return SimpleNamespace(working_set=_operator_module().working_set)


def _decision(
    contracts,
    *,
    q_heads=6,
    kv_heads=1,
    tokens=1024,
    cores=40,
    capacity=196608,
    layout_valid=True,
    head_size=256,
    has_gate=True,
    rope_dim=64,
    has_bias=False,
    dtype="bfloat16",
):
    namespace, _, _ = _wrapper_namespace(contracts, lambda: capacity, cores=cores)
    bias = _tensor((head_size,), dtype=dtype) if has_bias else None
    sections = (11, 11, 10) if rope_dim == 64 else (rope_dim // 2, 0, 0)
    return namespace["_select_tiling"](
        _tensor(
            (tokens, (q_heads * (2 if has_gate else 1) + 2 * kv_heads) * head_size),
            dtype=dtype,
            contiguous=layout_valid is True,
        ),
        _tensor((head_size,), dtype=dtype),
        _tensor((head_size,), dtype=dtype),
        _tensor((3, tokens, rope_dim), dtype=dtype),
        q_heads,
        kv_heads,
        head_size,
        1e-6,
        sections,
        True,
        rope_dim,
        bias,
        bias,
        has_gate,
        cores,
    )


class _Array(np.ndarray):
    """Only the tensor operations needed to execute the actual kernel body."""

    def to(self, dtype):
        return self.astype(dtype)


def _array(value):
    return np.asarray(value).view(_Array)


class _Pointer:
    def __init__(self, values, counts, offsets=0):
        self.values, self.counts, self.offsets = values.reshape(-1), counts, offsets

    def __add__(self, offsets):
        return _Pointer(self.values, self.counts, self.offsets + offsets)


class _Language:
    """CPU FP32 semantics, not a Triton compiler or BF16 accuracy emulator."""

    float32 = np.float32
    int64 = np.int64

    def __init__(self):
        self.core = 0

    def program_id(self, axis):
        assert axis == 0
        return _array(np.asarray(self.core, dtype=np.int32))

    @staticmethod
    def static_assert(condition, message):
        assert condition, message

    @staticmethod
    def arange(start, end):
        return _array(np.arange(start, end, dtype=np.int32))

    def load(self, pointer, mask=True, other=0):
        offsets, mask = np.broadcast_arrays(pointer.offsets, mask)
        result = np.full(offsets.shape, other, dtype=pointer.values.dtype)
        result[mask] = pointer.values[offsets[mask]]
        np.add.at(pointer.counts, offsets[mask], 1)
        return _array(result)

    def store(self, pointer, values, mask=True):
        offsets, values, mask = np.broadcast_arrays(pointer.offsets, values, mask)
        pointer.values[offsets[mask]] = values[mask]
        np.add.at(pointer.counts, offsets[mask], 1)

    @staticmethod
    def sum(values, axis):
        return _array(np.sum(values, axis=axis))

    @staticmethod
    def sqrt(values):
        return _array(np.sqrt(values))

    @staticmethod
    def where(condition, x, y):
        return _array(np.where(condition, x, y))

    @staticmethod
    def broadcast_to(values, shape):
        return _array(np.broadcast_to(values, shape))


def _slice(values, offsets, sizes, strides):
    return _array(values[tuple(slice(o, o + n * s, s) for o, n, s in zip(offsets, sizes, strides))])


def _insert(values, source, offsets, sizes, strides):
    result = values.copy()
    result[tuple(slice(o, o + n * s, s) for o, n, s in zip(offsets, sizes, strides))] = source
    return result


def _shared_ub_helper(properties=None, *, initialize=True):
    """Load the actual shared helper; replace only its external runtime APIs."""
    torch_stub = ModuleType("torch")
    torch_stub.__dict__["npu"] = SimpleNamespace(current_device=mock.Mock(return_value=0))
    triton_stub = ModuleType("vllm.triton_utils")
    triton_stub.__dict__.update(
        HAS_TRITON=False,  # No extension/compiler import on the host.
        tl=SimpleNamespace(),
        triton=SimpleNamespace(
            runtime=SimpleNamespace(
                driver=SimpleNamespace(
                    active=SimpleNamespace(
                        utils=SimpleNamespace(get_device_properties=mock.Mock(return_value=properties))
                    )
                )
            )
        ),
    )
    with mock.patch.dict(sys.modules, {"torch": torch_stub, "vllm.triton_utils": triton_stub}):
        helper = _load_source_module("test_split_qkv_shared_ub", OP_DIR.parent / "triton_utils.py")
    if properties is not None:
        helper.__dict__["HAS_TRITON"] = True
        if initialize:
            helper.init_device_properties_triton()
    return helper


class SplitQKVMRoPEBodyTests(unittest.TestCase):
    def _check_body(
        self, hq, hkv, *, tokens=1, cores=None, block_m=1, grouped=False, launch=None, source_text=None, direct=False
    ):
        tl = Language() if direct else _Language()
        namespace = _operator_module(source_text=source_text).__dict__
        namespace["tl"] = tl
        rng = np.random.default_rng(20260812)
        qg = np.asarray(rng.normal(size=(tokens, hq, 2, 256)), dtype=np.float32)
        k = np.asarray(rng.normal(size=(tokens, hkv, 256)), dtype=np.float32)
        v = np.asarray(rng.normal(size=(tokens, hkv, 256)), dtype=np.float32)
        qg[0, 0, 1, 0] = v[0, 0, 0] = -0.0
        qkv = np.concatenate((qg.reshape(tokens, -1), k.reshape(tokens, -1), v.reshape(tokens, -1)), axis=1)
        qw, kw = [np.asarray(rng.normal(size=256), dtype=np.float32) for _ in range(2)]
        coeff = np.asarray(rng.normal(size=(3, tokens, 64)), dtype=np.float32)
        cache = coeff
        if direct:
            cache = np.full((3 * tokens, 72), np.nan, dtype=np.float32)
            cache[:, :64] = coeff.reshape(-1, 64)
        inputs = [qkv, qw, kw, cache]
        outputs = [np.full(tokens * n * 256, np.nan, dtype=np.float32) for n in (hq, hkv, hkv, hq)]
        pointers = [_Pointer(x, np.zeros(x.size, dtype=np.int32)) for x in inputs + outputs]
        jobs = tokens * max(hq, hkv) if grouped else tokens
        cores = jobs if cores is None else cores
        base, extra = divmod(jobs, cores)
        scalar_args = (
            tokens,
            extra,
            base + 1,
            base,
            hq,
            hkv,
            256,
            hq * 256,
            hkv * 256,
            1e-6,
            11,
            11,
            10,
            False,
            True,
            64,
            32,
            True,
            hq * 256,
            block_m,
        )
        options = _legacy_options(grouped)
        if direct:
            position_storage = np.zeros((3, tokens * 2), dtype=np.int64)
            position_storage[:, ::2] = np.asarray(np.arange(3 * tokens)).reshape(3, tokens)
            positions_pointer = _Pointer(position_storage, np.zeros(position_storage.size, dtype=np.int32))
            options.update(
                positions_ptr=positions_pointer,
                position_stride_axis=tokens * 2,
                position_stride_token=2,
                cache_stride=72,
                cache_rows=3 * tokens,
                GATHER_CACHE=True,
            )
        if launch is not None:
            grid, args, options = launch
            self.assertEqual(grid, (min(jobs, cores),))
            cores = grid[0]
            self.assertEqual(args[10], tokens)
            self.assertEqual(args[14:16], (hq, hkv))
            expected_options = options.copy()
            if direct:
                self.assertTrue(options["GATHER_CACHE"])
                self.assertEqual(options["position_stride_axis"], tokens * 2)
                self.assertEqual(options["position_stride_token"], 2)
                self.assertEqual(options["cache_stride"], 72)
                self.assertEqual(options["cache_rows"], 3 * tokens)
                expected_options["positions_ptr"] = positions_pointer
            else:
                self.assertEqual(options, _legacy_options(grouped))
            options = expected_options
            scalar_args = args[10:]
        for core in range(cores):
            tl.core = core
            cast(Callable[..., None], namespace["split_qkv_rmsnorm_mrope_kernel"])(
                pointers[0],
                pointers[1],
                None,
                pointers[2],
                None,
                pointers[3],
                *pointers[4:],
                *scalar_args,
                **options,
            )
        np.testing.assert_array_equal(pointers[0].counts, 1)
        for pointer in pointers[4:]:
            np.testing.assert_array_equal(pointer.counts, 1)
        if direct:
            qw, kw = qw + 1, kw + 1
        # Independent mathematical reference: lane i chooses T/H/W by i % 3.
        lane = np.arange(32)
        plane = np.where((lane % 3 == 1) & (lane < 33), 1, np.where((lane % 3 == 2) & (lane < 30), 2, 0))
        cos = coeff[plane, :, lane].T[:, None, :]
        sin = coeff[plane, :, lane + 32].T[:, None, :]
        for actual, values, weight in ((outputs[0], qg[:, :, 0], qw), (outputs[1], k, kw)):
            normalized = values / np.sqrt(np.sum(values * values, axis=2, keepdims=True) / 256 + 1e-6) * weight
            expected = normalized.copy()
            expected[:, :, :32] = normalized[:, :, :32] * cos - normalized[:, :, 32:64] * sin
            expected[:, :, 32:64] = normalized[:, :, 32:64] * cos + normalized[:, :, :32] * sin
            np.testing.assert_allclose(actual.reshape(tokens, -1, 256), expected, atol=2e-6, rtol=2e-6)
        self.assertEqual(outputs[2].tobytes(), v.tobytes())
        self.assertEqual(outputs[3].tobytes(), qg[:, :, 1].copy().tobytes())
        return tuple(outputs), tuple(pointer.counts for pointer in pointers)

    def test_actual_body_math_and_asymmetric_head_ownership(self):
        for hq, hkv in ((4, 1), (6, 1), (24, 4), (1, 3)):
            with self.subTest(heads=(hq, hkv)):
                self._check_body(hq, hkv, grouped=True)

    def test_t1_head_boundaries_real_wrapper_to_body(self):
        contracts = _load_contracts()
        for cores, hq, hkv in (
            (32, 2, 1),
            (32, 1, 32),
            (40, 40, 1),
            (40, 1, 40),
            (48, 41, 1),
            (48, 1, 48),
            (48, 48, 41),
        ):
            with self.subTest(heads=(hq, hkv)):
                helper = mock.Mock(return_value=196608)
                wrapper, m1, m2 = _wrapper_namespace(contracts, helper, cores=cores)
                wrapper["triton_split_qkv_rmsnorm_mrope"](*_t1_args(hq, hkv), rope_dim=64, has_gate=True)
                self.assertEqual(len(m1.calls), 1)
                self.assertEqual(m2.calls, [])
                helper.assert_called_once_with()
                self._check_body(hq, hkv, cores=cores, grouped=True, launch=(*m1.calls[0], m1.options[0]))

    def test_actual_m2_full_tiles_and_odd_token_tail(self):
        for hq, hkv, tokens, cores in ((6, 1, 4, 1), (24, 4, 5, 2)):
            with self.subTest(heads=(hq, hkv), tokens=tokens, cores=cores):
                self._check_body(hq, hkv, tokens=tokens, cores=cores, block_m=2)

    def test_direct_kernel_full_tiles_and_complete_tails(self):
        for block_m in (1, 2, 4):
            for heads, tokens, cores in (((6, 1), 17, 2), ((24, 4), 21, 2)):
                with self.subTest(block_m=block_m, heads=heads, tokens=tokens):
                    self._check_body(*heads, tokens=tokens, cores=cores, block_m=block_m, direct=True)

    def test_forced_m2_rejects_head_remainder_even_with_only_token_tail(self):
        for hq in (16, 32):
            for tokens in (1, 3):
                with self.subTest(hq=hq, tokens=tokens):
                    with self.assertRaisesRegex(AssertionError, "M2 requires complete Q-head tiles"):
                        self._check_body(hq, 4, tokens=tokens, cores=1, block_m=2)
                    self._check_body(hq, 4, tokens=tokens, cores=1)
            self._check_body(hq, 4, grouped=True)


class SplitQKVMRoPEDispatchTests(unittest.TestCase):
    contracts: ClassVar[SimpleNamespace]
    envs: ClassVar[ModuleType]

    @classmethod
    def setUpClass(cls):
        cls.contracts = _load_contracts()
        cls.envs = _load_source_module("test_split_qkv_mrope_envs", ENV_PATH)

    def _run(
        self,
        *,
        tokens=4096,
        q=8,
        k=2,
        D=256,
        R=64,
        gate=True,
        bias=False,
        dtype="bfloat16",
        eps=1e-6,
        sections=None,
        interleaved=True,
        cores=40,
        capacity=196608,
        contiguous=True,
        resource=None,
        direct=False,
        source_text=None,
    ):
        capacity_query = mock.Mock(return_value=capacity)
        namespace, m1, m2 = _wrapper_namespace(self.contracts, capacity_query, cores=cores, source_text=source_text)
        if resource is not None:
            namespace["working_set"] = resource
        qb = _tensor((D,), dtype=dtype) if bias else None
        cache = _tensor((3, tokens, R), dtype=dtype)
        positions = None
        if direct:
            namespace["torch"].float16, namespace["torch"].float32 = "float16", "float32"
            namespace["torch"].int32, namespace["torch"].int64 = "int32", "int64"
            cache = _tensor((3 * tokens, R), dtype=dtype)
            cache.ndim, cache.stride = 2, lambda axis: R + 8 if axis == 0 else 1
            positions = _tensor((3, tokens), dtype="int64")
            positions.ndim, positions.stride = 2, lambda axis: tokens * 2 if axis == 0 else 2
        output = namespace["triton_split_qkv_rmsnorm_mrope"](
            _tensor((tokens, (q * (1 + int(gate)) + 2 * k) * D), dtype=dtype, contiguous=contiguous),
            _tensor((D,), dtype=dtype),
            _tensor((D,), dtype=dtype),
            cache,
            q,
            k,
            D,
            eps,
            ([11, 11, 10] if R == 64 else [R // 2, 0, 0]) if sections is None else sections,
            interleaved,
            rope_dim=R,
            q_bias=qb,
            k_bias=qb,
            has_gate=gate,
            positions=positions,
        )
        selected = m2 if m2.calls else m1
        return (selected.calls[0][1][-1] if tokens else 1), namespace, m1, m2, capacity_query, output

    def test_routes_keep_measured_anchors_and_supported_families(self):
        cases: tuple[tuple[dict[str, Any], int], ...] = (
            ({}, 4),
            ({"k": 8}, 2),
            ({"q": 12, "k": 3}, 2),
            ({"q": 24, "k": 4, "tokens": 1024}, 2),
            ({"q": 6, "k": 1}, 4),
            ({"q": 4, "k": 1, "tokens": 8192}, 4),
            ({"gate": False, "D": 128, "R": 128, "sections": [24, 20, 20]}, 2),
            ({"dtype": "float16"}, 2),
            ({"bias": True}, 2),
            ({"dtype": "float16", "bias": True}, 2),
            ({"D": 128}, 2),
            ({"R": 128}, 2),
            ({"interleaved": False}, 2),
            ({"sections": [0, 16, 16]}, 2),
            ({"eps": 2e-6}, 2),
            ({"cores": 48}, 4),
            ({"q": 48, "capacity": 1048576}, 2),
            ({"k": 41, "capacity": 1048576}, 2),
            ({"q": 2, "k": 1, "D": 3, "R": 2, "gate": False}, 2),
            ({"q": 2, "k": 1, "D": 129, "R": 66, "gate": False}, 2),
        )
        for kwargs, expected in cases:
            with self.subTest(kwargs=kwargs):
                route, _, m1, m2, query, output = self._run(**kwargs)
                self.assertEqual(route, expected)
                self.assertEqual(m1.calls, [])
                self.assertEqual(len(m2.calls), 1)
                self.assertEqual(len(m2.calls[0][1]) + len(m2.options[0]), 38)
                self.assertEqual(len(output), 4)
                query.assert_called_once_with()

    def test_m4_core_generalization_natural_routes_and_boundaries(self):
        # All packets come from the public wrapper; no forced BLOCK_M.
        for direct in (False, True):
            for cores in (32, 40, 48):
                cases = (
                    ({"q": 6, "k": 1, "tokens": 4096}, 4),  # P4
                    ({"q": 4, "k": 1, "tokens": 8192}, 4),  # P5
                    ({"q": 24, "k": 4, "tokens": 1024}, 1 if cores == 48 else 2),
                    ({"q": 9, "k": 1}, 4),  # 195908 B: 700 B below the ceiling
                    ({"q": 8, "k": 2}, 4),  # 181556 B
                    ({"q": 8, "k": 8}, 2),
                    ({"q": 10, "k": 1}, 2),
                    ({"q": 6, "k": 3}, 2),
                    ({"q": 16, "k": 4}, 1),  # incomplete Q-head tile
                    ({"tokens": 24 * cores - 1}, 1),
                    ({"tokens": 24 * cores}, 4),
                    ({"tokens": 24 * cores + 1}, 4),
                    ({"capacity": 181556}, 2),
                    ({"capacity": 181557}, 4),
                    ({"capacity": 1048576, "resource": lambda M, *a: 196608 if M == 4 else 92956}, 2),
                    ({"capacity": 1048576, "resource": lambda M, *a: 196607}, 4),
                    # Isolate the retained head/KV predicates from the resource screen.
                    ({"q": 36, "resource": lambda *a: 1}, 4),
                    ({"q": 48, "resource": lambda *a: 1}, 2),
                    ({"k": 3, "resource": lambda *a: 1}, 2),
                )
                for kwargs, expected in cases:
                    with self.subTest(direct=direct, cores=cores, kwargs=kwargs):
                        route, _, m1, m2, query, _ = self._run(cores=cores, direct=direct, **kwargs)
                        self.assertEqual(route, expected)
                        query.assert_called_once_with()
                        selected = m2 if m2.calls else m1
                        self.assertEqual(len(selected.calls), 1)
                        self.assertEqual(len(selected.calls[0][1]) + len(selected.options[0]), 38)
                        self.assertFalse(selected.options[0]["HEAD_GROUPED"])
                        self.assertIs(selected.options[0]["GATHER_CACHE"], direct)

    def test_m2_performance_domain_and_accepted_n3_migration(self):
        # This is an empirical policy: N3 gives up measured M2 speed for ordinary M1.
        # Resource feasibility and the BASE comparison are separate qualifications.
        for D, expected in ((255, 2), (256, 2), (257, 1), (512, 1)):
            with self.subTest(D=D):
                calls: list[int] = []

                def resource(M, *args, calls=calls):
                    calls.append(M)
                    return self.contracts.working_set(M, *args)

                route, _, m1, m2, query, output = self._run(
                    q=2,
                    k=1,
                    D=D,
                    R=192,
                    gate=False,
                    sections=[32, 32, 32],
                    resource=resource,
                )
                self.assertEqual(route, expected)
                self.assertEqual(calls, [2] if expected == 2 else [])
                self.assertEqual(len(m1.calls), int(expected == 1))
                self.assertEqual(len(m2.calls), int(expected == 2))
                self.assertEqual(len(output), 4)
                query.assert_called_once_with()
        self.assertEqual(self._run(q=9, k=1)[0], 4)
        # D: restored FP16/paired-bias/non-interleaved M2 has device numerics evidence.
        self.assertEqual(self._run(dtype="float16", bias=True, R=192, interleaved=False, sections=[32, 32, 32])[0], 2)

    def test_m4_independent_then_m2_and_kv_guard(self):
        calls = []

        def m4_only(M, *args):
            calls.append(M)
            self.assertEqual(M, 4)
            return self.contracts.working_set(M, *args)

        self.assertEqual(self._run(resource=m4_only)[0], 4)
        self.assertEqual(calls, [4])
        for kwargs in (
            {"k": 8},
            {"q": 12, "k": 3},
            {"dtype": "float16"},
            {"bias": True},
            {"eps": 2e-6},
            {"sections": [0, 16, 16]},
            {"interleaved": False},
        ):
            calls = []

            def m2_only(M, *args, calls=calls):
                calls.append(M)
                self.assertEqual(M, 2)
                return self.contracts.working_set(M, *args)

            self.assertEqual(self._run(resource=m2_only, **kwargs)[0], 2)
            self.assertEqual(calls, [2])
        calls = []

        def exceeds(M, *_args):
            calls.append(M)
            return 2000000

        self.assertEqual(self._run(resource=exceeds)[0], 1)
        self.assertEqual(calls, [4, 2])

    def test_resource_exact_fit_source_cap_and_invalid_budgets(self):
        for cap, expected in ((181556, 2), (181557, 4)):
            self.assertEqual(self._run(capacity=cap)[0], expected)
        for cap, expected in ((67424, 1), (67425, 2)):
            self.assertEqual(self._run(gate=False, D=128, R=128, capacity=cap)[0], expected)
        self.assertEqual(self._run(capacity=1048576, resource=lambda M, *args: 196608 if M == 4 else 92956)[0], 2)
        for bad in (None, 1.0, True, 0, -1, RuntimeError("resource defect")):
            capacity = mock.Mock(return_value=196608)
            namespace, m1, m2 = _wrapper_namespace(self.contracts, capacity)

            def broken(*_args, bad=bad):
                if isinstance(bad, Exception):
                    raise bad
                return bad

            namespace["working_set"] = broken
            with self.subTest(bad=bad), self.assertRaises(RuntimeError):
                namespace["triton_split_qkv_rmsnorm_mrope"](
                    _tensor((4096, 5120)),
                    _tensor((256,)),
                    _tensor((256,)),
                    _tensor((3, 4096, 64)),
                    8,
                    2,
                    256,
                    1e-6,
                    [11, 11, 10],
                    True,
                    rope_dim=64,
                    has_gate=True,
                )
            self.assertEqual(m1.calls + m2.calls, [])

    def test_scalar_contract_and_early_return_boundaries(self):
        kwargs: dict[str, Any]
        for kwargs in (
            {"tokens": 0},
            {"tokens": 959},
            {"q": 16},
            {"dtype": "float32"},
            {"capacity": None},
            {"capacity": 65535},
            {"capacity": 1048577},
            {"contiguous": False},
        ):
            self.assertEqual(self._run(**kwargs)[0], 1)
        for kwargs in (
            {"cores": 40.0},
            {"cores": True},
            {"cores": 0},
            {"tokens": -1},
            {"sections": [11, 11, 10, 0]},
            {"sections": [True, 11, 20]},
            {"eps": 1},
            {"eps": float("inf")},
            {"R": 63},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises((TypeError, ValueError)):
                self._run(**kwargs)

    def test_live_scalar_validation_patch_target(self):
        for eps in (1e-6, float("inf")):
            with self.subTest(eps=eps):
                capacity = mock.Mock(return_value=196608)
                namespace, _, _ = _wrapper_namespace(self.contracts, capacity)
                self.assertIs(namespace["_validate_scalars"].__globals__["math"], math)
                validator = mock.Mock(wraps=namespace["_validate_scalars"])
                namespace["_validate_scalars"] = validator
                args = (
                    _tensor((1024, 3584)),
                    _tensor((256,)),
                    _tensor((256,)),
                    _tensor((3, 1024, 64)),
                    6,
                    1,
                    256,
                    eps,
                    [11, 11, 10],
                    True,
                )
                if math.isfinite(eps):
                    namespace["triton_split_qkv_rmsnorm_mrope"](*args, rope_dim=64, has_gate=True)
                    capacity.assert_called_once_with()
                else:
                    with self.assertRaisesRegex(ValueError, "^eps must be a finite positive float$"):
                        namespace["triton_split_qkv_rmsnorm_mrope"](*args, rope_dim=64, has_gate=True)
                    capacity.assert_not_called()
                validator.assert_called_once()
                self.assertEqual(len(validator.call_args.kwargs), 8)

    def test_production_single_selection_and_real_import_wiring(self):
        tree = ast.parse(OP_PATH.read_text())
        imports = {
            alias.name: node.module for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names
        }
        self.assertNotIn("ac_input_validation", OP_PATH.read_text())
        self.assertFalse((OP_DIR / "ac_input_validation.py").exists())
        functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        self.assertTrue({"_validate_scalars", "_layout_valid"} <= functions)
        self.assertNotIn("working_set", imports)
        self.assertIn("working_set", functions)
        self.assertFalse((OP_DIR / "ac_working_set.py").exists())
        self.assertFalse((OP_DIR / "ac_ub_demand.py").exists())
        source = OP_PATH.read_text()
        for removed in ("ShapeKey", "DispatchDecision", "select_dispatch", "ac_dispatch_policy"):
            self.assertNotIn(removed, source)
        config = next(
            node
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "_M2_KERNEL" for target in node.targets)
        )
        expected = ast.parse(
            '_M2_KERNEL = triton.autotune(configs=[triton.Config({"multibuffer": False}, '
            "num_stages=1, num_warps=32)], key=[])(split_qkv_rmsnorm_mrope_kernel)"
        ).body[0]
        self.assertEqual(ast.dump(config), ast.dump(expected))
        wrapper = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_triton_split_qkv_rmsnorm_mrope"
        )
        self.assertEqual(
            sum(
                isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_select_tiling"
                for node in ast.walk(wrapper)
            ),
            1,
        )
        self.assertEqual(
            sum(
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "num_tasks" for t in node.targets)
                for node in ast.walk(wrapper)
            ),
            1,
        )

    def test_public_op_and_single_launch_contract(self):
        tree = ast.parse(OP_PATH.read_text(encoding="utf-8"))
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        wrapper = functions["triton_split_qkv_rmsnorm_mrope"]
        fake = functions["triton_split_qkv_rmsnorm_mrope_fake"]
        self.assertEqual(len(wrapper.args.args), 16)
        self.assertEqual([arg.arg for arg in wrapper.args.args], [arg.arg for arg in fake.args.args])
        launches = [
            node
            for node in ast.walk(functions["_triton_split_qkv_rmsnorm_mrope"])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Subscript)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "launch_kernel"
        ]
        self.assertEqual(len(launches), 1)
        self.assertEqual(len(launches[0].args), 30)
        self.assertEqual(cast(ast.Name, launches[0].args[-1]).id, "block_m")
        source = OP_PATH.read_text(encoding="utf-8")
        self.assertEqual(source.count('op_name="triton_split_qkv_rmsnorm_mrope"'), 1)
        self.assertNotIn("PAIR_CAPABLE", source)
        self.assertNotIn("_ac_last_decision", source)
        self.assertNotIn("importlib", source)
        self.assertNotIn("hashlib", source)
        self.assertNotIn("get_soc_version", source)
        self.assertNotIn("toolchain", source)
        self.assertNotIn("make_partition", source)

    def test_removed_env_does_not_override_automatic_selection(self):
        for raw in (None, "1", "2", "bogus"):
            env = {} if raw is None else {ENV_NAME: raw}
            with self.subTest(raw=raw), mock.patch.dict(os.environ, env, clear=True):
                self.assertNotIn(ENV_NAME, self.envs.env_variables)
                namespace, m1, m2 = _wrapper_namespace(self.contracts, lambda: 196608)
                namespace["triton_split_qkv_rmsnorm_mrope"](
                    _tensor((960, 2560)),
                    _tensor((256,)),
                    _tensor((256,)),
                    _tensor((3, 960, 64)),
                    4,
                    1,
                    256,
                    1e-6,
                    [11, 11, 10],
                    True,
                    rope_dim=64,
                    has_gate=True,
                )
                self.assertEqual(m1.calls, [])
                self.assertEqual(len(m2.calls), 1)
                self.assertEqual(m2.calls[0][1][-1], 4)

    def test_capacity_uses_public_byte_helper_without_backend_probe(self):
        helper = mock.Mock(return_value=196608)
        namespace, _, _ = _wrapper_namespace(self.contracts, helper)
        self.assertEqual(namespace["_get_ub_capacity"](), 196608)
        helper.assert_called_once_with()
        source = OP_PATH.read_text(encoding="utf-8")
        self.assertNotIn("triton.backends.ascend.runtime", source)
        self.assertNotIn("ub_size_in_kbytes", source)
        self.assertNotIn("get_device_properties", source)

    def test_device_observer_composes_with_actual_public_wrapper(self):
        device_test = ROOT / "tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py"
        tree = ast.parse(device_test.read_text())
        test = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "test_adaptive_routes_and_remainders"
        )
        observer = next(n for n in test.body if isinstance(n, ast.ClassDef) and n.name == "ObserveLaunch")
        kernel = next(
            n
            for n in ast.parse(OP_PATH.read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == "split_qkv_rmsnorm_mrope_kernel"
        )
        names = [arg.arg for arg in kernel.args.args]
        for q, k, expected in ((24, 4, 2), (6, 1, 4)):
            namespace, m1, backend = _wrapper_namespace(self.contracts, lambda: 196608)
            captured = {"original": backend, "launches": []}
            exec(compile(ast.Module(body=[observer], type_ignores=[]), str(device_test), "exec"), captured)
            namespace["_M2_KERNEL"] = captured["ObserveLaunch"]()
            namespace["triton_split_qkv_rmsnorm_mrope"](
                _tensor((1961, (2 * q + 2 * k) * 256)),
                _tensor((256,)),
                _tensor((256,)),
                _tensor((3, 1961, 64)),
                q,
                k,
                256,
                1e-6,
                [11, 11, 10],
                True,
                rope_dim=64,
                has_gate=True,
            )
            self.assertFalse(m1.calls)
            self.assertEqual(captured["launches"], [(expected, False)])
            grid, args = backend.calls[0]
            kwargs = backend.options[0]
            bound = dict(zip(names, args)) | kwargs
            self.assertEqual(bound["BLOCK_M"], expected)
            self.assertFalse(bound["HEAD_GROUPED"])
            self.assertEqual(grid, (40,))
            # Re-delegating the actual wrapper packet preserves every argument object.
            captured["ObserveLaunch"]()[grid](*args, **kwargs)
            self.assertTrue(all(a is b for a, b in zip(args, backend.calls[1][1])))
            self.assertEqual(kwargs, backend.options[1])
            # The original off-by-one observer must fail on this real wrapper packet.
            mutated = ast.parse(ast.unparse(observer).replace("args[-1]", "args[30]"))
            bad = {"original": backend, "launches": []}
            exec(compile(mutated, str(device_test), "exec"), bad)
            with self.assertRaises(IndexError):
                bad["ObserveLaunch"]()[grid](*args, **kwargs)

    def test_shared_ub_contract_detects_or_defaults_without_env_override(self):
        removed = "VLLM_ASCEND_ROPE_UB_SIZE_KB"
        self.assertNotIn(removed, self.envs.env_variables)
        for raw in ("1", "1024", "invalid"):
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {removed: raw}):
                with self.assertRaises(AttributeError):
                    getattr(self.envs, removed)
                for properties, expected in (
                    ({"ub_size": 256 * 1024}, 256 * 1024),
                    ({"ub_size": 1, "max_ub_size": 128 * 1024}, 128 * 1024),
                    ({"ub_size": 1}, 192 * 1024),
                    ({}, 192 * 1024),
                ):
                    with self.subTest(properties=properties):
                        helper = _shared_ub_helper({"num_aicore": 20, "num_vectorcore": 40, **properties})
                        self.assertEqual(helper.get_ub_size_bytes(), expected)

    def test_real_shared_helper_wires_default_and_detected_capacity_to_wrapper(self):
        for properties, expected_pair_m in (({}, 4), ({"ub_size": 64 * 1024}, 1)):
            helper = _shared_ub_helper({"num_aicore": 20, "num_vectorcore": 40, **properties})
            for tokens in (1, 4, 1024):
                with self.subTest(properties=properties, tokens=tokens):
                    namespace, m1, m2 = _wrapper_namespace(self.contracts, helper.get_ub_size_bytes)
                    namespace["triton_split_qkv_rmsnorm_mrope"](
                        _tensor((tokens, 3584)),
                        _tensor((256,)),
                        _tensor((256,)),
                        _tensor((3, tokens, 64)),
                        6,
                        1,
                        256,
                        1e-6,
                        [11, 11, 10],
                        True,
                        rope_dim=64,
                        has_gate=True,
                    )
                    expected = expected_pair_m if tokens == 1024 else 1
                    selected, other = (m2, m1) if expected in (2, 4) else (m1, m2)
                    self.assertEqual(len(selected.calls), 1)
                    self.assertEqual(other.calls, [])
                    self.assertEqual(selected.calls[0][1][-1], expected)
                    self.assertEqual(selected.options, [_legacy_options(tokens == 1)])

    def test_uninitialized_shared_helper_falls_back(self):
        helper = _shared_ub_helper()
        with self.assertRaisesRegex(AssertionError, "Device properties not initialized"):
            helper.get_ub_size_bytes()
        for tokens in (1, 1024):
            with self.subTest(tokens=tokens):
                capacity = mock.Mock(wraps=helper.get_ub_size_bytes)
                namespace, m1, m2 = _wrapper_namespace(self.contracts, capacity)
                namespace["triton_split_qkv_rmsnorm_mrope"](
                    _tensor((tokens, 3584)),
                    _tensor((256,)),
                    _tensor((256,)),
                    _tensor((3, tokens, 64)),
                    6,
                    1,
                    256,
                    1e-6,
                    [11, 11, 10],
                    True,
                    rope_dim=64,
                    has_gate=True,
                )
                self.assertEqual(capacity.call_count, 1)
                self.assertEqual(len(m1.calls), 1)
                self.assertEqual(m1.options, [_legacy_options(False)])
                self.assertEqual(m2.calls, [])

    @staticmethod
    def _kernel_ast():
        tree = ast.parse(OP_PATH.read_text(encoding="utf-8"))
        return next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "split_qkv_rmsnorm_mrope_kernel"
        )

    def _check_kernel_contract(self, kernel):
        branches = [
            node for node in kernel.body if isinstance(node, ast.If) and ast.unparse(node.test) == "BLOCK_M == 1"
        ]
        self.assertEqual(len(branches), 1)
        m2 = cast(ast.If, branches[0].orelse[0])
        self.assertEqual(ast.unparse(m2.test), "BLOCK_M == 2 or BLOCK_M == 4")
        self.assertEqual(m2.orelse, [])
        self.assertTrue(any(isinstance(node, ast.For) and ast.unparse(node.target) == "index" for node in m2.body))
        self.assertTrue(any(isinstance(node, ast.For) and ast.unparse(node.target) == "tail_index" for node in m2.body))
        assertions = [
            node
            for node in ast.walk(kernel)
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "tl.static_assert"
        ]
        allowed_m = next(
            cast(ast.Call, node.value).args[0]
            for node in assertions
            if isinstance(node, ast.Expr)
            and ast.unparse(cast(ast.Call, node.value).args[0]) == "(BLOCK_M == 1 or BLOCK_M == 2) or BLOCK_M == 4"
        )
        self.assertTrue(all(len(node.values) == 2 for node in ast.walk(allowed_m) if isinstance(node, ast.BoolOp)))
        for condition, scope in (
            ("(BLOCK_M == 1 or BLOCK_M == 2) or BLOCK_M == 4", kernel.body),
            ("not HEAD_GROUPED or BLOCK_M == 1", kernel.body),
            ("num_q_heads % BLOCK_H_Q == 0", m2.body),
        ):
            matches = [node for node in assertions if ast.unparse(cast(ast.Call, node.value).args[0]) == condition]
            self.assertEqual(len(matches), 1, condition)
            self.assertIn(matches[0], scope, condition)
        head_selection = next(
            node for node in m2.body if isinstance(node, ast.If) and ast.unparse(node.test) == "num_q_heads < 12"
        )
        for definition in (head_selection.body[0], head_selection.orelse[0]):
            self.assertIsInstance(definition, ast.AnnAssign)
            definition = cast(ast.AnnAssign, definition)
            self.assertEqual(ast.unparse(definition.target), "BLOCK_H_Q")
            self.assertEqual(ast.unparse(definition.annotation), "tl.constexpr")
        boundary_assertion = next(
            node
            for node in assertions
            if ast.unparse(cast(ast.Call, node.value).args[0]) == "num_q_heads % BLOCK_H_Q == 0"
        )
        self.assertEqual(m2.body.index(boundary_assertion), m2.body.index(head_selection) + 1)
        self.assertNotIn("N_BOUNDARY_HEADS", ast.unparse(kernel))

    def test_kernel_contains_m1_and_bounded_experimental_m2_m4_with_row_tail(self):
        self._check_kernel_contract(self._kernel_ast())

    def test_misplaced_m2_assertion_mutation_is_detected(self):
        kernel = self._kernel_ast()
        m1 = next(node for node in kernel.body if isinstance(node, ast.If) and ast.unparse(node.test) == "BLOCK_M == 1")
        m2 = cast(ast.If, m1.orelse[0])
        assertion = next(
            node
            for node in m2.body
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "tl.static_assert"
        )
        m2.body.remove(assertion)
        kernel.body.insert(0, assertion)
        with self.assertRaises(AssertionError):
            self._check_kernel_contract(kernel)

    def test_layout_checks_without_identity_strings(self):
        namespace, _, _ = _wrapper_namespace(self.contracts, lambda: 196608)
        tensors = [_tensor((1024, 2048)), _tensor((256,)), _tensor((256,)), _tensor((3, 1024, 64)), None, None]

        def valid():
            return namespace["_layout_valid"](*tensors, 1024, 1536, 0, 256, 256, 64)

        self.assertTrue(valid())
        for slot, bad in (
            (0, _tensor((1024, 2048), contiguous=False)),
            (1, _tensor((128,))),
            (2, _tensor((256,), dtype="float16")),
            (3, _tensor((3, 1024, 64), device="npu:1")),
            (4, _tensor((256,))),
            (0, object()),
        ):
            original = tensors[slot]
            tensors[slot] = bad
            self.assertFalse(valid())
            tensors[slot] = original
        tensors[4:] = [_tensor((256,)), _tensor((256,))]
        self.assertTrue(valid())

    def test_real_wrapper_reuses_partition_and_emits_selected_instance(self):
        for tokens, q_heads, kv_heads, expected in (
            (1, 6, 1, 1),
            (41, 6, 1, 1),
            (959, 6, 1, 1),
            (960, 6, 1, 4),
            (961, 24, 4, 2),
            (1024, 16, 4, 1),
        ):
            helper = mock.Mock(return_value=196608)
            namespace, m1, m2 = _wrapper_namespace(self.contracts, helper)
            outputs = namespace["triton_split_qkv_rmsnorm_mrope"](
                _tensor((tokens, (2 * q_heads + 2 * kv_heads) * 256)),
                _tensor((256,)),
                _tensor((256,)),
                _tensor((3, tokens, 64)),
                q_heads,
                kv_heads,
                256,
                1e-6,
                [11, 11, 10],
                True,
                rope_dim=64,
                has_gate=True,
            )
            helper.assert_called_once_with()
            selected = m1 if expected == 1 else m2
            other = m2 if expected == 1 else m1
            self.assertEqual(len(selected.calls), 1)
            self.assertEqual(other.calls, [])
            grid, args = selected.calls[0]
            self.assertEqual(args[-1], expected)
            self.assertEqual(grid, (q_heads if tokens == 1 else min(tokens, 40),))
            self.assertEqual(selected.options[0], _legacy_options(tokens == 1))
            self.assertEqual(
                [output.shape for output in outputs],
                [(tokens, q_heads * 256), (tokens, kv_heads * 256), (tokens, kv_heads * 256), (tokens, q_heads * 256)],
            )

    def test_t1_grouped_real_wrapper(self):
        for hq, hkv in ((4, 1), (6, 1), (24, 4), (1, 3), (40, 1)):
            with self.subTest(heads=(hq, hkv)):
                helper = mock.Mock(return_value=196608)
                namespace, m1, m2 = _wrapper_namespace(self.contracts, helper)
                outputs = namespace["triton_split_qkv_rmsnorm_mrope"](
                    _tensor((1, (2 * hq + 2 * hkv) * 256)),
                    _tensor((256,)),
                    _tensor((256,)),
                    _tensor((3, 1, 64)),
                    hq,
                    hkv,
                    256,
                    1e-6,
                    [11, 11, 10],
                    True,
                    rope_dim=64,
                    has_gate=True,
                )
                grouped = True
                self.assertEqual(m1.calls[0][0], (max(hq, hkv) if grouped else 1,))
                self.assertEqual(m1.options, [_legacy_options(grouped)])
                self.assertEqual(m1.calls[0][1][-1], 1)
                self.assertEqual(len(m1.calls), 1)
                self.assertEqual(m2.calls, [])
                self.assertEqual(helper.call_count, int(grouped))
                self.assertEqual(
                    [x.shape for x in outputs], [(1, hq * 256), (1, hkv * 256), (1, hkv * 256), (1, hq * 256)]
                )

    def test_grouped_eligibility_rejects_unqualified_inputs(self):
        namespace, _, _ = _wrapper_namespace(self.contracts, mock.Mock(return_value=196608))
        defaults = [
            _tensor((1, 3584)),
            _tensor((256,)),
            _tensor((256,)),
            _tensor((3, 1, 64)),
            6,
            1,
            256,
            1e-6,
            [11, 11, 10],
            True,
            64,
            None,
            None,
            True,
            40,
        ]
        eligible = namespace["_t1_grouped_eligible"]
        self.assertTrue(eligible(*defaults))
        mutations = [
            (14, 0),
            (14, None),
            (14, True),
            (4, True),
            (5, 0),
            (6, 128),
            (7, 1e-5),
            (7, float("nan")),
            (8, [10, 11, 11]),
            (8, [True, 11, 20]),
            (9, False),
            (10, 256),
            (11, _tensor((256,))),
            (12, _tensor((256,))),
            (13, False),
            (0, object()),
            (0, _tensor((1, 3584), dtype="float16")),
            (0, _tensor((1, 3584), device="cpu")),
            (0, _tensor((1, 3584), contiguous=False)),
            (1, _tensor((255,))),
            (2, _tensor((256,), device="npu:1")),
            (3, _tensor((3, 1, 63))),
        ]
        for index, value in mutations:
            with self.subTest(index=index, value=value):
                args = defaults.copy()
                args[index] = value
                self.assertFalse(eligible(*args))

    def test_grouped_head_boundaries_have_valid_layout(self):
        for hq, hkv, grouped in (
            (2, 1, True),
            (1, 2, True),
            (40, 1, True),
            (1, 40, True),
            (1, 1, False),
            (41, 41, False),
        ):
            with self.subTest(heads=(hq, hkv)):
                helper = mock.Mock(return_value=196608)
                namespace, m1, m2 = _wrapper_namespace(self.contracts, helper)
                args = _t1_args(hq, hkv)
                self.assertTrue(
                    namespace["_layout_valid"](*args[:4], None, None, 1, hq * 256, hq * 256, hkv * 256, 256, 64)
                )
                layout = mock.Mock(wraps=namespace["_layout_valid"])
                namespace["_layout_valid"] = layout
                self.assertIs(namespace["_t1_grouped_eligible"](*args, 64, None, None, True, 40), grouped)
                if grouped:
                    layout.assert_called_once()
                else:
                    # Valid layout must not hide removal of a head eligibility guard.
                    layout.assert_not_called()
                outputs = namespace["triton_split_qkv_rmsnorm_mrope"](*args, rope_dim=64, has_gate=True)
                self.assertEqual(len(m1.calls), 1)
                self.assertEqual(m2.calls, [])
                self.assertEqual(m1.calls[0][0], (max(hq, hkv) if grouped else 1,))
                self.assertEqual(
                    m1.calls[0][1][10:14], (1, max(hq, hkv) if grouped else 1, 1, max(hq, hkv) // 40 if grouped else 0)
                )
                self.assertEqual(m1.options, [_legacy_options(grouped)])
                helper.assert_called_once_with()
                self.assertEqual(
                    [output.shape for output in outputs],
                    [(1, hq * 256), (1, hkv * 256), (1, hkv * 256), (1, hq * 256)],
                )

    def test_t1_unknown_capacity_keeps_legacy_launch(self):
        for capacity, cores in ((None, 40), (True, 40), (65535, 40), (1048577, 40)):
            with self.subTest(capacity=capacity, cores=cores):
                helper = mock.Mock(return_value=capacity)
                namespace, m1, m2 = _wrapper_namespace(self.contracts, helper, cores=cores)
                namespace["triton_split_qkv_rmsnorm_mrope"](
                    _tensor((1, 3584)),
                    _tensor((256,)),
                    _tensor((256,)),
                    _tensor((3, 1, 64)),
                    6,
                    1,
                    256,
                    1e-6,
                    [11, 11, 10],
                    True,
                    rope_dim=64,
                    has_gate=True,
                )
                self.assertEqual(m1.calls[0][0], (1,))
                self.assertEqual(m1.options, [_legacy_options(False)])
                self.assertEqual(m2.calls, [])
                helper.assert_called_once_with()

    def test_fake_abi_never_queries_environment_or_launches(self):
        namespace, m1, m2 = _wrapper_namespace(self.contracts, mock.Mock(side_effect=AssertionError("must not probe")))
        namespace["get_vectorcore_num"] = mock.Mock(side_effect=AssertionError("must not query cores"))
        namespace["init_device_properties_triton"] = mock.Mock(side_effect=AssertionError("must not initialize"))
        outputs = namespace["triton_split_qkv_rmsnorm_mrope_fake"](
            _tensor((1, 2048)),
            _tensor((256,)),
            _tensor((256,)),
            _tensor((3, 1, 64)),
            6,
            1,
            256,
            1e-6,
            [11, 11, 10],
            True,
            rope_dim=64,
        )
        self.assertEqual([x.shape for x in outputs], [(1, 1536), (1, 256), (1, 256), (1, 0)])
        self.assertEqual(m1.calls + m2.calls, [])


class WorkingSetTests(unittest.TestCase):
    module: ClassVar[ModuleType]

    @classmethod
    def setUpClass(cls):
        cls.module = _operator_module()

    def stages(self, *args):
        local: dict[str, Any] = {}
        function = self.module.working_set
        previous = sys.gettrace()

        def trace(frame, event, _arg):
            if frame.f_code is function.__code__ and event == "return":
                local.update(frame.f_locals)
            return trace

        sys.settrace(trace)
        try:
            value = function(*args)
        finally:
            sys.settrace(previous)
        return value, local

    def test_calibrated_phase_budgets(self):
        cases = (
            ((2, 8, 2, 256, 64, True), (50156, 92444, 92380, 54644)),
            ((4, 8, 2, 256, 64, True), (83668, 181556, 181428, 54644)),
            ((2, 8, 8, 256, 64, True), (76316, 110924, 111436, 74660)),
            ((2, 24, 4, 256, 64, True), (76316, 139628, 139532, 147460)),
            ((4, 6, 1, 256, 64, True), (61348, 134372, 134276, 40540)),
            ((4, 4, 1, 256, 64, True), (46468, 93348, 93284, 29772)),
            ((2, 8, 2, 128, 128, False), (49280, 67424, 67424, 27960)),
            ((2, 8, 2, 256, 64, True, True), (91628, 121116, 121052, 58228)),
            ((2, 2, 1, 512, 192, False), (53104, 59952, 59952, 34952)),
        )
        for geometry, expected in cases:
            with self.subTest(geometry=geometry):
                value, local = self.stages(*geometry)
                self.assertEqual(tuple(local[key] for key in ("init", "bulk", "output", "tail")), expected)
                self.assertEqual(value, max(expected))
                self.assertIs(type(value), int)

    def test_init_packed_predicate_negative_mutant(self):
        _, local = self.stages(2, 8, 2, 128, 128, False)
        # Reusing h32's fixed 8M term at h64 misses a real 16-byte predicate pool.
        mutant = max(24 * 64 + 4 * 2, local["bulk_control_bytes"] + 2 * 64 * 2 + 8 * 2)
        self.assertEqual(local["init_control_peak_bytes"] - mutant, 16)
        self.assertEqual(local["init"] - 16, 49264)

    def test_k8_m4_rejected_by_resource_model_itself(self):
        m4, local = self.stages(4, 8, 8, 256, 64, True)
        self.assertEqual(m4, 219540)
        self.assertGreater(m4, 196608)
        self.assertEqual(local["k_raw_bytes"], 16384)
        self.assertEqual(local["k_output_live_bytes"], local["k_raw_bytes"] + 2 * local["k_compute_bytes"])
        self.assertEqual(self.module.working_set(2, 8, 8, 256, 64, True), 111436)

    def test_budget_floor_padding_and_scratch_minimum(self):
        for small, padded in (((3, 2), (128, 64)), ((129, 66), (256, 128))):
            with self.subTest(geometry=small):
                value, local = self.stages(2, 2, 1, *small, False)
                self.assertEqual(value, self.module.working_set(2, 2, 1, *padded, False))
                self.assertEqual((local["D"], local["h"]), (padded[0], padded[1] // 2))
                self.assertGreaterEqual(local["bulk_mul_q"], 256)
                self.assertGreater(local["tail_control_bytes"], 0)
        _, local = self.stages(2, 2, 1, 512, 512, False)
        self.assertEqual(local["Sinit"], 512)

    def test_bias_and_mask_roles_are_separate_increments(self):
        _, base = self.stages(2, 8, 2, 256, 64, True)
        _, bias = self.stages(2, 8, 2, 256, 64, True, True)
        self.assertEqual(bias["prepared_parameter_bytes"] - base["prepared_parameter_bytes"], 28672)
        self.assertEqual(bias["init_parameter_aux_bytes"] - base["init_parameter_aux_bytes"], 12800)
        self.assertEqual(bias["tail"] - base["tail"], 3584)
        _, masked = self.stages(2, 8, 2, 256, 64, True, False, False)
        self.assertEqual(masked["mask_extra"], 1200)
        self.assertEqual(masked["tail_mask_extra"], 984)
        # Non-interleaved preparation carriers are not resident through bulk/output.
        self.assertEqual(masked["init"] - base["init"], 1200)
        self.assertEqual(masked["tail"] - base["tail"], 984)
        self.assertEqual(masked["bulk"], base["bulk"])
        self.assertEqual(masked["output"], base["output"])
        self.assertEqual(
            base["output_aux_bytes"],
            max(2 * 8 * 256 * 2, 16 * 4 + 2 * 16 * 32 * 4 + 512, 4 * 16 * 32 * 4, base["k_output_aux_bytes"]),
        )

    def test_total_integer_for_large_heads_and_strict_errors(self):
        for q in (1, 2, 6, 12, 24, 36, 48, 72, 120):
            for k in (1, 2, 8, 41, 80):
                value = self.module.working_set(2, q, k, 129, 66, True, True, False)
                self.assertIs(type(value), int)
                self.assertGreater(value, 0)
        for args, error in (
            ((2, True, 1, 128, 64, False), TypeError),
            ((2, 2, 1, 0, 2, False), ValueError),
            ((2, 2, 1, 128, 65, False), ValueError),
            ((2, 2, 1, 128, 130, False), ValueError),
            ((2, 16, 1, 128, 64, False), ValueError),
            ((2, 2, 1, 128, 64, False, 1), TypeError),
        ):
            with self.subTest(args=args), self.assertRaises(error):
                self.module.working_set(*args)


class M4ProbeTests(unittest.TestCase):
    current: ClassVar[str]

    @classmethod
    def setUpClass(cls):
        cls.current = OP_PATH.read_text()

    def _run(self, heads, tokens, cores, block_m, *, source=None, launch=None, direct=False):
        case = self
        base, extra = divmod(tokens, cores)
        packed_width = (2 * heads[0] + 2 * heads[1]) * 256

        class OwnedLanguage(Language):
            def _assert_rows(self, offsets, mask, width):
                offsets, mask = np.broadcast_arrays(offsets, mask)
                rows = offsets[mask] // width
                start = self.core * base + min(self.core, extra)
                end = start + base + (self.core < extra)
                case.assertTrue(np.all((rows >= start) & (rows < end)), "cross-core row access")

            def load(self, pointer, mask=True, other=0):
                if pointer.values.size == tokens * packed_width:
                    self._assert_rows(pointer.offsets, mask, packed_width)
                return super().load(pointer, mask, other)

            def store(self, pointer, values, mask=True):
                self._assert_rows(pointer.offsets, mask, pointer.values.size // tokens)
                return super().store(pointer, values, mask)

        body = SplitQKVMRoPEBodyTests()
        with mock.patch.object(sys.modules[__name__], "Language" if direct else "_Language", OwnedLanguage):
            return body._check_body(
                *heads, tokens=tokens, cores=cores, block_m=block_m, source_text=source, launch=launch, direct=direct
            )

    def test_multirow_remainders_multiple_tiles_and_core_ownership(self):
        for heads, tokens, cores in (((6, 1), 17, 2), ((24, 4), 21, 2), ((4, 1), 101, 40)):
            with self.subTest(heads=heads, tokens=tokens):
                m2, _ = self._run(heads, tokens, cores, 2)
                m4, _ = self._run(heads, tokens, cores, 4)
                for index, (actual, expected) in enumerate(zip(m4, m2)):
                    if index < 2:
                        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
                    else:
                        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_natural_p48_wrapper_packets_execute_all_m4_tails(self):
        wrapper = SplitQKVMRoPEDispatchTests()
        SplitQKVMRoPEDispatchTests.contracts = _load_contracts()
        for direct in (False, True):
            for tail, heads in ((0, (6, 1)), (1, (1, 2)), (2, (6, 1)), (3, (1, 2))):
                # Nonuniform partitions exercise both sides of the actual front-core split.
                tokens, cores = 48 * (24 + tail) + 1, 48
                with self.subTest(direct=direct, tail=tail, heads=heads):
                    route, _, m1, multi, query, _ = wrapper._run(
                        q=heads[0], k=heads[1], tokens=tokens, cores=cores, direct=direct
                    )
                    self.assertEqual(route, 4)
                    self.assertFalse(m1.calls)
                    query.assert_called_once_with()
                    self._run(heads, tokens, cores, 4, launch=(*multi.calls[0], multi.options[0]), direct=direct)

    def test_m4_keeps_complete_head_tile_rejection_even_without_full_blocks(self):
        with self.assertRaisesRegex(AssertionError, "M2 requires complete Q-head tiles"):
            self._run((16, 4), 3, 1, 4)

    def test_dropped_tail_or_wrong_tail_start_mutations_are_detected(self):
        mutations = (
            ("n_tail = loop_num - num_blocks * BLOCK_M", "n_tail = (loop_num - num_blocks * BLOCK_M) % 2"),
            (
                "tail_row = block_offset + num_blocks * BLOCK_M + tail_index",
                "tail_row = num_blocks * BLOCK_M + tail_index",
            ),
        )
        for original, replacement in mutations:
            with self.subTest(replacement=replacement):
                self.assertEqual(self.current.count(original), 1)
                with self.assertRaises((AssertionError, IndexError)):
                    self._run((24, 4), 21, 2, 4, source=self.current.replace(original, replacement))


class Language(_Language):
    constexpr = object
    int64 = np.int64
    minimum = staticmethod(lambda a, b: _array(np.minimum(a, b)))
    maximum = staticmethod(lambda a, b: _array(np.maximum(a, b)))


class DirectGroupedTests(unittest.TestCase):
    def _check_direct_body(self, *, source_text=None, grouped=True, interleaved=True):
        ns = _operator_module(source_text=source_text).__dict__
        ns["tl"] = Language()
        results = []
        rng = np.random.default_rng(20260812)
        for hq, hkv in ((6, 1), (1, 3)):
            for positions in ((0, 17, 256), (-(2**63), 17, 2**63 - 1), (2**40, 2**40 + 1, 2**40 + 2), (-9,)):
                with self.subTest(heads=(hq, hkv), positions=positions):
                    qg, k, v = [
                        np.array(rng.normal(size=shape), dtype=np.float32)
                        for shape in ((hq, 2, 256), (hkv, 256), (hkv, 256))
                    ]
                    qg[0, 1, 0] = v[0, 0] = -0.0
                    qkv = np.concatenate((qg.reshape(-1), k.reshape(-1), v.reshape(-1)))
                    raw = [torch.tensor(rng.normal(size=256), dtype=torch.bfloat16) for _ in range(2)]
                    weights = [_array((x.float() + 1).to(x.dtype).float().numpy()) for x in raw]
                    cache = np.array(rng.normal(size=(257, 72)), dtype=np.float32)
                    backing: NDArray[np.int64] = np.full((3, 2), 999, dtype=np.int64)
                    backing[: len(positions), 0] = positions
                    inputs = [qkv, cache, backing]
                    original = [x.tobytes() for x in inputs]
                    outputs: list[NDArray[np.float32]] = [
                        np.full(n * 256, np.nan, dtype=np.float32) for n in (hq, hkv, hkv, hq)
                    ]
                    ptrs = [_Pointer(x, np.zeros(x.size, dtype=np.int32)) for x in inputs + outputs]
                    for head in range(max(hq, hkv) if grouped else 1):
                        ns["_process_single_row"](
                            ptrs[0],
                            ptrs[1],
                            *ptrs[3:],
                            *weights,
                            None,
                            None,
                            head,
                            1,
                            11,
                            11,
                            10,
                            hq,
                            hkv,
                            256,
                            hq * 256,
                            hkv * 256,
                            1e-6,
                            False,
                            interleaved,
                            64,
                            32,
                            hq * 256,
                            grouped,
                            ptrs[2],
                            2 if len(positions) == 3 else 0,
                            2,
                            72,
                            257,
                            True,
                        )
                    self.assertEqual(original, [x.tobytes() for x in inputs])
                    np.testing.assert_array_equal(ptrs[0].counts, 1)
                    for p in ptrs[3:]:
                        np.testing.assert_array_equal(p.counts, 1)
                    np.testing.assert_array_equal(ptrs[1].counts.reshape(257, 72)[:, 64:], 0)
                    indices = np.clip(np.asarray(positions, dtype=np.int64), 0, 256)
                    if len(indices) == 1:
                        indices = indices.repeat(3)
                    lane = np.arange(32)
                    axis = np.where(lane % 3 == 1, 1, np.where((lane % 3 == 2) & (lane < 30), 2, 0))
                    if not interleaved:
                        axis = np.where(lane < 11, 0, np.where(lane < 22, 1, 2))
                    cos, sin = cache[indices[axis], lane], cache[indices[axis], lane + 32]
                    for actual, values, weight in ((outputs[0], qg[:, 0], weights[0]), (outputs[1], k, weights[1])):
                        norm = values / np.sqrt(np.mean(values * values, axis=1, keepdims=True) + 1e-6) * weight
                        expected = norm.copy()
                        expected[:, :32] = norm[:, :32] * cos - norm[:, 32:64] * sin
                        expected[:, 32:64] = norm[:, 32:64] * cos + norm[:, :32] * sin
                        np.testing.assert_allclose(actual.reshape(-1, 256), expected, atol=3e-6, rtol=3e-6)
                    self.assertEqual(outputs[2].tobytes(), v.tobytes())
                    self.assertEqual(outputs[3].tobytes(), qg[:, 1].copy().tobytes())

                    results.append(tuple(x.copy() for x in outputs) + tuple(p.counts.copy() for p in ptrs))
        return results

    def test_actual_row_math_strides_clamp_and_ownership(self):
        for grouped in (False, True):
            for interleaved in (False, True):
                with self.subTest(grouped=grouped, interleaved=interleaved):
                    self._check_direct_body(grouped=grouped, interleaved=interleaved)

    def test_real_wrapper_natural_grouped_and_fallback(self):
        contracts = _load_contracts()
        for hq, hkv in ((6, 1), (3, 2)):
            for capacity, expected, weight_dtype, resource_adjust in (
                (196608, True, "bfloat16", None),
                (None, False, "bfloat16", None),
                (196608, False, "float32", None),
                (196608, False, "bfloat16", -192),
                (196608, True, "bfloat16", -193),
            ):
                ns, m1, m2 = _wrapper_namespace(contracts, lambda capacity=capacity, **kw: capacity)
                if resource_adjust is not None:
                    ns["working_set"] = lambda *args, resource_adjust=resource_adjust: 196608 + resource_adjust
                ns["torch"].float16, ns["torch"].float32 = "float16", "float32"
                ns["torch"].int32, ns["torch"].int64 = "int32", "int64"
                cache = _tensor((257, 64))
                cache.ndim, cache.stride = 2, lambda axis: 72 if axis == 0 else 1
                positions = _tensor((3, 1), dtype="int64")
                positions.ndim, positions.stride = 2, lambda axis: 2
                ns["triton_split_qkv_rmsnorm_mrope"](
                    _tensor((1, (2 * hq + 2 * hkv) * 256)),
                    _tensor((256,), dtype=weight_dtype),
                    _tensor((256,), dtype=weight_dtype),
                    cache,
                    hq,
                    hkv,
                    256,
                    1e-6,
                    [11, 11, 10],
                    True,
                    rope_dim=64,
                    has_gate=True,
                    positions=positions,
                )
                self.assertFalse(m2.calls)
                self.assertEqual(m1.calls[0][0], (max(hq, hkv),) if expected else (1,))
                self.assertEqual(m1.options[0]["HEAD_GROUPED"], expected)
                self.assertTrue(m1.options[0]["GATHER_CACHE"])
                self.assertIs(m1.options[0]["positions_ptr"], positions)


def _positions_host():
    ns = _operator_module().__dict__
    signature = inspect.signature(ns["split_qkv_rmsnorm_mrope_kernel"])
    calls = []

    class Capture:
        def __getitem__(self, grid):
            def record(*args, **kwargs):
                bound = signature.bind(*args, **kwargs)
                bound.apply_defaults()
                calls.append((grid, bound.arguments))

            return record

    forbidden = Mock(side_effect=AssertionError("direct mode entered selector/resource path"))
    ns.update(
        split_qkv_rmsnorm_mrope_kernel=Capture(),
        _M2_KERNEL=forbidden,
        _select_tiling=Mock(return_value=(1, False)),
        get_ub_size_bytes=forbidden,
        working_set=forbidden,
    )
    return ns, calls, signature


def inputs(rows=1, gate=True, full=False, bias=False, dtype=torch.bfloat16):
    d, r, hq, hk = 128, 128 if full else 64, 2, 1
    qkv = torch.empty(rows, (hq * (1 + gate) + 2 * hk) * d, dtype=torch.bfloat16)
    return dict(
        qkv=qkv,
        q_weight=torch.empty(d, dtype=dtype),
        k_weight=torch.empty(d, dtype=dtype),
        cos_sin=torch.empty(257, r + 16, dtype=torch.bfloat16)[:, :r],
        num_q_heads=hq,
        num_kv_heads=hk,
        head_size=d,
        eps=1e-6,
        mrope_section=[r // 2, 0, 0],
        is_interleaved=False,
        rope_dim=r,
        q_bias=torch.empty(d) if bias else None,
        k_bias=torch.empty(d) if bias else None,
        has_gate=gate,
        positions=torch.zeros(3, rows * 2, dtype=torch.int32)[:, ::2],
    )


@pytest.mark.parametrize(
    "rows,dtype,gate,full,bias",
    [
        (0, torch.bfloat16, True, False, False),
        (1, torch.bfloat16, True, False, False),
        (32, torch.bfloat16, True, False, False),
        (129, torch.bfloat16, True, False, False),
        (1, torch.float16, True, False, False),
        (1, torch.float32, True, False, False),
        (32, torch.bfloat16, False, True, True),
    ],
)
def test_direct_real_wrapper_and_python_binder(rows, dtype, gate, full, bias):
    ns, calls, signature = _positions_host()
    args = inputs(rows, gate, full, bias, dtype)
    out = ns["triton_split_qkv_rmsnorm_mrope"](**args)
    fake = ns["triton_split_qkv_rmsnorm_mrope_fake"](*args.values())
    assert [x.shape for x in out] == [x.shape for x in fake]
    assert len({id(x) for x in out}) == 4
    if rows == 0:
        assert not calls
        return
    grid, launch = calls[0]
    assert launch["BLOCK_M"] == 1 and launch["HEAD_GROUPED"] is False
    assert launch["GATHER_CACHE"] is True
    assert launch["positions_ptr"] is args["positions"]
    assert launch["position_stride_axis"] == rows * 2
    assert launch["position_stride_token"] == 2
    assert launch["cache_stride"] == args["rope_dim"] + 16
    assert launch["cache_rows"] == 257
    assert signature.parameters["rope_dim"].annotation is object
    assert signature.parameters["cache_rows"].annotation is inspect.Parameter.empty
    # Replay must forward each new positions object, even for the same geometry.
    args["positions"] = torch.ones(rows, dtype=torch.int64)
    ns["triton_split_qkv_rmsnorm_mrope"](*args.values())
    assert calls[1][1]["positions_ptr"] is args["positions"]
    assert calls[1][1]["position_stride_axis"] == 0


@pytest.mark.parametrize("case", ["axes", "tokens", "dtype", "cache", "packed", "weight", "device"])
def test_direct_error_order_matches_main(case):
    ns, calls, _ = _positions_host()
    args = inputs()
    if case == "axes":
        args["positions"] = torch.zeros(2, 1, dtype=torch.int64)
    if case == "tokens":
        args["positions"] = torch.zeros(3, 2, dtype=torch.int64)
    if case == "dtype":
        args["positions"] = torch.zeros(3, 1)
    if case == "cache":
        args["cos_sin"] = torch.empty(0, 64, dtype=torch.bfloat16)
    if case == "packed":
        args["qkv"] = args["qkv"][:, ::2]
    if case == "weight":
        args["q_weight"] = torch.empty(127)
    if case == "device":
        args["positions"] = torch.empty(3, 1, dtype=torch.int64, device="meta")
    with pytest.raises(ValueError):
        ns["triton_split_qkv_rmsnorm_mrope"](**args)
    assert not calls


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("offset_value", [0.0, 1.0, -0.5])
def test_actual_kernel_weight_offset_rounds_in_parameter_dtype(dtype, offset_value):
    kernel = next(
        n
        for n in ast.parse(OP_PATH.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "split_qkv_rmsnorm_mrope_kernel"
    )
    offset = next(
        n
        for n in kernel.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "WEIGHT_OFFSET != 0.0 or GATHER_CACHE"
    )
    raw = torch.tensor([0.003, -0.999, 0.125, -1, 1, 1e-4], dtype=dtype)
    ns = dict(
        GATHER_CACHE=True,
        WEIGHT_OFFSET=offset_value,
        q_rmsnorm_weight=raw.clone(),
        k_rmsnorm_weight=raw.clone(),
        tl=SimpleNamespace(float32=torch.float32),
    )
    exec(compile(ast.Module(body=[offset], type_ignores=[]), str(OP_PATH), "exec"), ns)
    expected = (raw.float() + (offset_value or 1)).to(dtype)
    assert torch.equal(ns["q_rmsnorm_weight"], expected)
    assert torch.equal(ns["k_rmsnorm_weight"], expected)
    if dtype != torch.float32:
        assert not torch.equal(expected.float(), raw.float() + (offset_value or 1))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("axes", [1, 3])
def test_actual_address_branch_clamps_and_uses_runtime_strides(dtype, axes):
    helper = next(
        n
        for n in ast.parse(OP_PATH.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_direct_plane_offsets"
    )
    helper.decorator_list = []
    values = torch.tensor([[-8, 0, 999], [3, 999, -1], [999, 7, 0]], dtype=dtype)
    storage = torch.zeros(3, 9, dtype=dtype)
    storage[:, ::3] = values

    class Pointer:
        def __init__(self, offset=0):
            self.offset = offset

        def __add__(self, offset):
            return Pointer(self.offset + offset)

    tl = SimpleNamespace(
        load=lambda p: storage.flatten()[p.offset],
        int64=torch.int64,
        minimum=lambda a, b: torch.minimum(a, torch.tensor(b)),
        maximum=lambda a, b: torch.maximum(a, torch.tensor(b)),
    )
    for token in range(3):
        ns: dict[str, Any] = dict(
            GATHER_CACHE=True,
            positions_ptr=Pointer(),
            token=token,
            position_stride_token=3,
            position_stride_axis=9 if axes == 3 else 0,
            cache_rows=17,
            cache_stride=80,
            cos_sin_ptr=0,
            tl=tl,
        )
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(OP_PATH), "exec"), ns)
        outputs = ns["_direct_plane_offsets"](
            ns["cos_sin_ptr"],
            ns["positions_ptr"],
            token,
            3,
            torch.tensor(9 if axes == 3 else 0, dtype=torch.int32),
            17,
            80,
        )
        ns.update(zip(("t_cos_offset", "h_cos_offset", "w_cos_offset"), outputs))
        for axis, key in enumerate(("t_cos_offset", "h_cos_offset", "w_cos_offset")):
            expected = values[axis if axes == 3 else 0, token].long().clamp(0, 16) * 80
            assert ns[key].dtype == torch.int64
            assert torch.equal(ns[key], expected)


@pytest.mark.parametrize("block,grouped", [(2, True), (4, True)])
def test_direct_static_constraints_reject_other_routes(block, grouped):
    kernel = next(
        n
        for n in ast.parse(OP_PATH.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "split_qkv_rmsnorm_mrope_kernel"
    )
    checks: list[ast.stmt] = [
        n
        for n in kernel.body
        if isinstance(n, ast.Expr)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "static_assert"
    ]

    def static_assert(condition, message):
        assert condition, message

    ns = dict(BLOCK_M=block, HEAD_GROUPED=grouped, GATHER_CACHE=True, tl=SimpleNamespace(static_assert=static_assert))
    with pytest.raises(AssertionError):
        exec(compile(ast.Module(body=checks, type_ignores=[]), str(OP_PATH), "exec"), ns)


DEVICE_TEST_PATH = ROOT / "tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py"


def contract():
    nodes: list[ast.stmt] = [
        node
        for node in ast.parse(DEVICE_TEST_PATH.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in ("_assert_qk_accuracy", "_assert_copy_exact")
    ]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(DEVICE_TEST_PATH), "exec"), scope)
    return scope["_assert_qk_accuracy"], scope["_assert_copy_exact"]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_accuracy_and_empty_pass(dtype):
    accuracy, _ = contract()
    reference = torch.tensor([0, 1, -1, 2], dtype=dtype)
    accuracy(reference.clone(), reference)
    accuracy(torch.empty(0, dtype=dtype), torch.empty(0, dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_relative_tolerance_does_not_bypass_maxabs(dtype):
    accuracy, _ = contract()
    # Every element passes combined tolerance, but the independent maximum fails.
    reference = torch.full((100,), 1024, dtype=dtype)
    actual = torch.full((100,), 1032 if dtype == torch.bfloat16 else 1025, dtype=dtype)
    with pytest.raises(AssertionError, match="maximum absolute error"):
        accuracy(actual, reference)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_99_percent_boundary(dtype):
    accuracy, _ = contract()
    reference = torch.zeros(100, dtype=dtype)
    actual = reference.clone()
    # Below each dtype's maximum, but above its tolerance near zero.
    actual[0] = 0.005 if dtype == torch.float32 else 0.05
    accuracy(actual, reference)
    actual[1] = actual[0]
    with pytest.raises(AssertionError, match="99%"):
        accuracy(actual, reference)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("bad_reference", [False, True])
def test_nonfinite_rejected(bad, bad_reference):
    accuracy, _ = contract()
    actual, reference = torch.zeros(100), torch.zeros(100)
    (reference if bad_reference else actual)[0] = bad
    with pytest.raises(AssertionError, match="nonfinite"):
        accuracy(actual, reference)


def test_shape_and_dtype_are_contracts():
    accuracy, exact = contract()
    for check in (accuracy, exact):
        with pytest.raises(AssertionError, match="shape"):
            check(torch.zeros(2), torch.zeros(1, 2))
        with pytest.raises(AssertionError, match="dtype"):
            check(torch.zeros(2), torch.zeros(2, dtype=torch.float16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_copy_preserves_bits_and_strides(dtype):
    _, exact = contract()
    source = torch.tensor([0.0, -0.0, 1.0, -1.0], dtype=dtype)
    exact(source, source.clone())
    exact(source[::2], source[::2].contiguous())
    actual = source.clone()
    actual[1] = 0.0
    assert torch.equal(actual, source)  # Numeric equality hides the lost sign bit.
    with pytest.raises(AssertionError, match="bytes differ"):
        exact(actual, source)
    actual = source.clone()
    actual.view(torch.uint8)[-1] ^= 1
    with pytest.raises(AssertionError, match="bytes differ"):
        exact(actual, source)
    exact(torch.empty(0, dtype=dtype), torch.empty(0, dtype=dtype))


def test_actual_device_tests_use_shared_contracts():
    functions = {
        node.name: node for node in ast.parse(DEVICE_TEST_PATH.read_text()).body if isinstance(node, ast.FunctionDef)
    }
    for name in ("test_split_qkv_rmsnorm_mrope", "test_adaptive_routes_and_remainders"):
        calls = [node for node in ast.walk(functions[name]) if isinstance(node, ast.Call)]
        helper_names = [node.func.id for node in calls if isinstance(node.func, ast.Name)]
        assert "_assert_qk_accuracy" in helper_names
        assert "_assert_copy_exact" in helper_names
        assert not any(isinstance(node.func, ast.Attribute) and node.func.attr == "assert_close" for node in calls)
    for name in ("test_split_qkv_rmsnorm_mrope_with_positions", "test_split_qkv_rmsnorm_mrope_positions_replay"):
        assert "_assert_copy_exact" in ast.unparse(functions[name])


def test_copy_preserves_nan_payload():
    _, exact = contract()
    source = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    exact(source, source.clone())
    different = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)
    with pytest.raises(AssertionError, match="bytes differ"):
        exact(different, source)


class DeviceInitializationTests(unittest.TestCase):
    """Compose the real shared initializer/getters with the actual public wrapper."""

    contracts: ClassVar[SimpleNamespace]

    @classmethod
    def setUpClass(cls):
        cls.contracts = _load_contracts()

    def _device_wrapper(self, properties):
        shared = _shared_ub_helper(properties, initialize=False)
        namespace, m1, m2 = _wrapper_namespace(self.contracts, mock.Mock())
        namespace.update(
            init_device_properties_triton=mock.Mock(wraps=shared.init_device_properties_triton),
            get_vectorcore_num=mock.Mock(wraps=shared.get_vectorcore_num),
            get_ub_size_bytes=mock.Mock(wraps=shared.get_ub_size_bytes),
        )
        namespace["torch"].float16 = "float16"
        namespace["torch"].float32 = "float32"
        namespace["torch"].int32 = "int32"
        namespace["torch"].int64 = "int64"
        return namespace, shared, m1, m2

    def _invoke_device_wrapper(self, namespace, *, rows=1961, q=6, k=1, direct=False, dtype="bfloat16"):
        positions = _tensor((3, rows), dtype="int64") if direct else None
        cache = _tensor((257, 64) if direct else (3, rows, 64), dtype=dtype)
        cache.ndim, cache.stride = len(cache.shape), lambda axis: 72 if axis == 0 else 1
        if positions is not None:
            positions.ndim, positions.stride = 2, lambda axis: 2 * rows if axis == 0 else 2
        return namespace["triton_split_qkv_rmsnorm_mrope"](
            _tensor((rows, (2 * q + 2 * k) * 256), dtype=dtype),
            _tensor((256,), dtype=dtype),
            _tensor((256,), dtype=dtype),
            cache,
            q,
            k,
            256,
            1e-6,
            [11, 11, 10],
            True,
            rope_dim=64,
            has_gate=True,
            positions=positions,
        )

    def test_cold_warm_default_detected_fields_and_small_capacity(self):
        fields = ("ub_size", "max_ub_size", "unified_buffer_size", "max_shared_memory", "max_shared_mem")
        cases = [({}, 196608), ({"ub_size": 1}, 196608)]
        cases += [({key: 196608}, 196608) for key in fields]
        cases += [({"ub_size": 65536}, 65536)]
        for extra, expected in cases:
            for direct in (False, True):
                for rows, q, k, selected in ((1, 6, 1, 1), (1961, 6, 1, 4), (1961, 24, 4, 2)):
                    with self.subTest(extra=extra, direct=direct, rows=rows, q=q):
                        ns, shared, m1, m2 = self._device_wrapper({"num_aicore": 20, "num_vectorcore": 40, **extra})
                        driver = shared.triton.runtime.driver.active.utils.get_device_properties
                        # Neither real utils import nor real operator fake-import wakes the device.
                        driver.assert_not_called()
                        shared.torch.npu.current_device.assert_not_called()
                        for count in (1, 2):
                            self._invoke_device_wrapper(ns, rows=rows, q=q, k=k, direct=direct)
                            driver.assert_called_once_with(0)
                            shared.torch.npu.current_device.assert_called_once_with()
                            self.assertEqual(ns["get_ub_size_bytes"].call_count, count)
                            self.assertEqual(shared.get_ub_size_bytes(), expected)
                        # No family/name API exists on the fake driver: unknown families use the same default.
                        if expected == 65536 and rows > 1:
                            self.assertFalse(m2.calls)
                        elif rows > 1:
                            self.assertEqual(m2.calls[-1][1][-1], selected)
                        else:
                            self.assertTrue(m1.options[-1]["HEAD_GROUPED"])
                        self.assertIs(type(shared._UB_SIZE_BYTES), int)

    def test_fp32_initializes_cores_without_adaptive_ub_getter(self):
        ns, shared, m1, m2 = self._device_wrapper({"num_aicore": 20, "num_vectorcore": 40})
        for _ in range(2):
            self._invoke_device_wrapper(ns, dtype="float32")
        shared.triton.runtime.driver.active.utils.get_device_properties.assert_called_once_with(0)
        ns["get_ub_size_bytes"].assert_not_called()
        self.assertFalse(m2.calls)
        self.assertEqual(len(m1.calls), 2)

    def test_initializer_failures_propagate_before_core_getter(self):
        for properties in ({}, {"num_aicore": 20, "num_vectorcore": 40}):
            ns, shared, m1, m2 = self._device_wrapper(properties)
            error: type[Exception]
            if properties:
                shared.triton.runtime.driver.active.utils.get_device_properties.side_effect = RuntimeError(
                    "driver failed"
                )
                error, message = RuntimeError, "driver failed"
            else:
                error, message = AssertionError, "Failed to detect device properties"
            with self.assertRaisesRegex(error, message):
                self._invoke_device_wrapper(ns)
            ns["get_vectorcore_num"].assert_not_called()
            ns["get_ub_size_bytes"].assert_not_called()
            self.assertFalse(m1.calls + m2.calls)

    def test_adaptive_ub_getter_error_still_falls_back(self):
        ns, shared, m1, m2 = self._device_wrapper({"num_aicore": 20, "num_vectorcore": 40})
        ns["get_ub_size_bytes"].side_effect = RuntimeError("UB unavailable")
        self._invoke_device_wrapper(ns)
        self.assertEqual(len(m1.calls), 1)
        self.assertFalse(m2.calls)

    def test_cpu_and_fake_do_not_initialize_or_query_environment(self):
        ns, _, m1, m2 = self._device_wrapper({"num_aicore": 20, "num_vectorcore": 40})
        forbidden = mock.Mock(side_effect=AssertionError("unexpected device access"))
        ns["init_device_properties_triton"] = forbidden
        ns["get_vectorcore_num"] = forbidden
        ns["get_ub_size_bytes"] = forbidden
        ns["envs"] = SimpleNamespace()
        args = list(_t1_args(6, 1))
        args[0].device = _Device("cpu")
        ns["triton_split_qkv_rmsnorm_mrope_fake"](*args, rope_dim=64, has_gate=True)
        forbidden.assert_not_called()
        # Public CPU calls skip initialization, then preserve the existing core-getter behavior.
        ns["get_vectorcore_num"] = mock.Mock(side_effect=RuntimeError("core getter"))
        with self.assertRaisesRegex(RuntimeError, "core getter"):
            ns["triton_split_qkv_rmsnorm_mrope"](*args, rope_dim=64, has_gate=True)
        forbidden.assert_not_called()
        self.assertFalse(m1.calls + m2.calls)


class _AddressPointer:
    """Sparse logical addresses: never allocate storage proportional to a row index."""

    def __init__(self, name, offset=0):
        self.name, self.offset = name, np.asarray(offset, dtype=np.int64)

    def __add__(self, offset):
        return _AddressPointer(self.name, self.offset + offset)


class _AddressProbeComplete(Exception):
    pass


class _AddressLanguage(Language):
    def __init__(self):
        super().__init__()
        self.addresses = {}
        self.first_row_only = False

    def _record(self, pointer, mask):
        offsets, active = np.broadcast_arrays(pointer.offset, mask)
        selected = offsets[active]
        self.addresses.setdefault(pointer.name, set()).update(map(int, selected.reshape(-1)))
        return offsets.shape

    def load(self, pointer, mask=True, other=0):
        shape = self._record(pointer, mask)
        # A fixed valid position tests row addressing separately from clamp/axis math.
        return _array(
            np.full(
                shape,
                17 if pointer.name == "positions" else 1,
                dtype=np.int32 if pointer.name == "positions" else np.float32,
            )
        )

    def store(self, pointer, values, mask=True):
        self._record(pointer, mask)
        if self.first_row_only and pointer.name == "g":
            raise _AddressProbeComplete


def _check_virtual_addresses(source, *, direct, grouped, block_m, row, stride, tokens, front=1, front_partition=False):
    language = _AddressLanguage()
    language.core = front
    language.first_row_only = front_partition
    ns = _operator_module(source_text=source).__dict__
    ns["tl"] = language
    heads, kv_heads, dim, rope = 6, 1, 256, 64
    jobs = row * heads if grouped else row
    assert jobs % front == 0
    local_rows = 1 if grouped or block_m == 1 else block_m + 1
    # Select a tail partition with a huge prefix and only 1 / M+1 local rows.
    # Runtime arguments become explicit i32/i64 carriers in the actual-body fixture.
    try:
        ns["split_qkv_rmsnorm_mrope_kernel"](
            *[
                _AddressPointer(name) if name not in ("qb", "kb") else None
                for name in ("qkv", "qw", "qb", "kw", "kb", "cos", "q", "k", "v", "g")
            ],
            tokens,
            front + 1 if front_partition else front,
            jobs // front,
            local_rows,
            heads,
            kv_heads,
            dim,
            heads * dim,
            kv_heads * dim,
            1e-6,
            11,
            11,
            10,
            False,
            True,
            rope,
            rope // 2,
            True,
            heads * dim,
            block_m,
            positions_ptr=_AddressPointer("positions") if direct else None,
            position_stride_axis=(2**30 + 10) if direct else None,
            position_stride_token=stride if direct else None,
            cache_stride=(2**32 + 72) if direct else None,
            cache_rows=257 if direct else None,
            GATHER_CACHE=direct,
            HEAD_GROUPED=grouped,
        )
    except _AddressProbeComplete:
        assert front_partition
    expected: dict[str, set[int]] = {name: set() for name in ("qkv", "q", "k", "v", "g", "cos")}
    for token in range(row, row + local_rows):
        q_lanes = range(dim if grouped else heads * dim)
        for name, width, lanes in (
            ("q", heads * dim, q_lanes),
            ("g", heads * dim, q_lanes),
            ("k", dim, range(dim)),
            ("v", dim, range(dim)),
        ):
            expected[name].update(token * width + lane for lane in lanes)
        if grouped:
            input_lanes = list(range(2 * dim)) + list(range(2 * heads * dim, (2 * heads + 2) * dim))
        else:
            input_lanes = list(range((2 * heads + 2) * dim))
        expected["qkv"].update(token * (2 * heads + 2) * dim + lane for lane in input_lanes)
        if direct:
            expected.setdefault("positions", set()).update(token * stride + axis * (2**30 + 10) for axis in range(3))
        else:
            expected["cos"].update((axis * tokens + token) * rope + lane for axis in range(3) for lane in range(rope))
    if direct:
        expected["cos"].update(17 * (2**32 + 72) + lane for lane in range(rope))
    for name, offsets in expected.items():
        assert language.addresses[name] == offsets, name
    return language.addresses


def test_actual_body_wide_token_addresses_and_complete_tails():
    source = OP_PATH.read_text()
    # NumPy/Python widening must not hide the old i32 multiplication defect.
    narrow = _array(np.asarray(2**31 // 3584 + 1, dtype=np.int32))
    with np.errstate(over="ignore"):
        overflowed = narrow * 3584
    assert overflowed.dtype == np.int32 and int(overflowed) < 0
    assert int(overflowed.to(np.int64)) != int(narrow) * 3584
    for direct in (False, True):
        for grouped, block_m in ((False, 1), (True, 1), (False, 2), (False, 4)):
            for stride in (2, 2**32 + 2):
                for row in (2**31 // 3584 - 1, 2**31 // 3584, 2**31 // 3584 + 1):
                    _check_virtual_addresses(
                        source,
                        direct=direct,
                        grouped=grouped,
                        block_m=block_m,
                        row=row,
                        stride=stride,
                        tokens=2**31 // 64 + 7,
                    )
        _check_virtual_addresses(
            source,
            direct=direct,
            grouped=False,
            block_m=1,
            row=(2**31 // 3 + 1) * 3,
            stride=2,
            tokens=2**31 + 9,
            front=3,
            front_partition=True,
        )
        # Partition prefix itself exceeds i32 before the token-row cast.
        _check_virtual_addresses(
            source,
            direct=direct,
            grouped=False,
            block_m=1,
            row=(2**31 // 3 + 1) * 3,
            stride=2,
            tokens=2**31 + 9,
            front=3,
        )


def test_wide_address_missing_and_late_cast_mutations_are_detected():
    source = OP_PATH.read_text()
    # Remove only the new row/count casts; existing direct-cache position casts stay.
    narrow = (
        source.replace(
            "(task // max(num_q_heads, num_kv_heads)).to(tl.int64)", "task // max(num_q_heads, num_kv_heads)"
        )
        .replace("task.to(tl.int64)", "task")
        .replace("tl.program_id(0).to(tl.int64)", "tl.program_id(0)")
        .replace("num_tokens_each_front_core.to(tl.int64)", "num_tokens_each_front_core")
        .replace("num_tokens.to(tl.int64)", "num_tokens")
    )
    late = narrow.replace(
        "token * (q_size + gate_size + 2 * kv_size)", "(token * (q_size + gate_size + 2 * kv_size)).to(tl.int64)"
    )
    for mutated in (narrow, late):
        for direct in (False, True):
            for grouped, block_m in ((False, 1), (True, 1), (False, 2), (False, 4)):
                with pytest.raises(AssertionError):
                    _check_virtual_addresses(
                        mutated,
                        direct=direct,
                        grouped=grouped,
                        block_m=block_m,
                        row=2**31 // 3584 + 1,
                        stride=2,
                        tokens=2**31 // 64 + 7,
                    )
    for old, replacement, row, tokens, front in (
        ("num_tokens.to(tl.int64)", "num_tokens", 1, 2**31 // 64 + 7, 1),
        ("num_tokens_each_front_core.to(tl.int64)", "num_tokens_each_front_core", (2**31 // 3 + 1) * 3, 2**31 + 9, 3),
    ):
        with pytest.raises(AssertionError):
            _check_virtual_addresses(
                source.replace(old, replacement),
                direct=False,
                grouped=False,
                block_m=1,
                row=row,
                stride=2,
                tokens=tokens,
                front=front,
            )

    for direct in (False, True):
        with pytest.raises(AssertionError):
            _check_virtual_addresses(
                source.replace("tl.program_id(0).to(tl.int64)", "tl.program_id(0)"),
                direct=direct,
                grouped=False,
                block_m=1,
                row=(2**31 // 3 + 1) * 3,
                stride=2,
                tokens=2**31 + 9,
                front=3,
                front_partition=True,
            )
    with pytest.raises(AssertionError):
        _check_virtual_addresses(
            source.replace("position_stride_axis.to(tl.int64)", "position_stride_axis"),
            direct=True,
            grouped=False,
            block_m=1,
            row=1,
            stride=2,
            tokens=7,
        )


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize(
    "rows,cores,route,grouped", [(1, 48, 1, True), (192, 40, 1, False), (1024, 40, 2, False), (4096, 48, 4, False)]
)
def test_stable_gate_and_offset_share_selected_optimized_body(direct, rows, cores, route, grouped):
    ns = _operator_module().__dict__
    m1, m2 = _Launch(), _Launch()
    ns.update(
        get_vectorcore_num=lambda: cores,
        get_ub_size_bytes=lambda: 196608,
        split_qkv_rmsnorm_mrope_kernel=m1,
        _M2_KERNEL=m2,
    )
    qkv = torch.empty(rows, 3584, dtype=torch.bfloat16)
    gate = torch.empty(rows, 1536, dtype=qkv.dtype)
    args = dict(
        qkv=qkv,
        q_weight=torch.ones(256, dtype=qkv.dtype),
        k_weight=torch.ones(256, dtype=qkv.dtype),
        cos_sin=torch.empty((257, 64) if direct else (3, rows, 64), dtype=qkv.dtype),
        num_q_heads=6,
        num_kv_heads=1,
        head_size=256,
        eps=1e-6,
        mrope_section=[11, 11, 10],
        is_interleaved=True,
        rope_dim=64,
        positions=torch.zeros(rows, dtype=torch.int64) if direct else None,
        weight_offset=-0.5,
    )
    # CPU storage with an explicit NPU eligibility proxy only for selector checks.
    ns["_select_tiling"] = lambda *a, **kw: (route, grouped)
    outputs = ns["triton_split_qkv_rmsnorm_mrope_with_gate_out"](**args, gate_output=gate)
    selected = m2 if route > 1 else m1
    assert len(outputs) == 3 and len(selected.calls) == 1
    assert selected.calls[0][1][9] is gate
    assert selected.options[0]["WEIGHT_OFFSET"] == -0.5
    assert selected.options[0]["HEAD_GROUPED"] is grouped
    assert selected.options[0]["GATHER_CACHE"] is direct
    with pytest.raises(ValueError, match="gate_output"):
        ns["triton_split_qkv_rmsnorm_mrope_with_gate_out"](**args, gate_output=gate.float())
