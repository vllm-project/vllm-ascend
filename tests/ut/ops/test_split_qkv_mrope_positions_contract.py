# SPDX-License-Identifier: Apache-2.0
"""CPU metadata, binder and parameter-rounding checks; no JIT or device execution."""

import ast
import inspect
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch

PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py"


def host():
    tree = ast.parse(PATH.read_text())
    nodes: list[ast.stmt] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.decorator_list]
    ns = {"torch": torch, "math": math, "get_vectorcore_num": lambda: 40}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(PATH), "exec"), ns)
    calls = []
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "split_qkv_rmsnorm_mrope_kernel")
    kernel.decorator_list = []
    exec(
        compile(ast.Module(body=[kernel], type_ignores=[]), str(PATH), "exec"),
        {"torch": torch, "tl": SimpleNamespace(constexpr=object)},
        ns,
    )
    signature = inspect.signature(ns["split_qkv_rmsnorm_mrope_kernel"])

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
        _select_tiling=forbidden,
        get_ub_size_bytes=forbidden,
        working_set=forbidden,
        envs=SimpleNamespace(),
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


@pytest.mark.parametrize("rows", [0, 1, 32, 129])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("gate,full,bias", [(True, False, False), (False, True, True)])
def test_direct_real_wrapper_and_python_binder(rows, dtype, gate, full, bias):
    ns, calls, signature = host()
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
    ns, calls, _ = host()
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
def test_actual_kernel_weight_offset_rounds_in_parameter_dtype(dtype):
    kernel = next(
        n
        for n in ast.parse(PATH.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "split_qkv_rmsnorm_mrope_kernel"
    )
    offset = next(n for n in kernel.body if isinstance(n, ast.If) and ast.unparse(n.test) == "GATHER_CACHE")
    raw = torch.tensor([0.003, -0.999, 0.125, -1, 1, 1e-4], dtype=dtype)
    ns = dict(
        GATHER_CACHE=True,
        q_rmsnorm_weight=raw.clone(),
        k_rmsnorm_weight=raw.clone(),
        tl=SimpleNamespace(float32=torch.float32),
    )
    exec(compile(ast.Module(body=[offset], type_ignores=[]), str(PATH), "exec"), ns)
    expected = (raw.float() + 1).to(dtype)
    assert torch.equal(ns["q_rmsnorm_weight"], expected)
    assert torch.equal(ns["k_rmsnorm_weight"], expected)
    if dtype != torch.float32:
        assert not torch.equal(expected.float(), raw.float() + 1)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("axes", [1, 3])
def test_actual_address_branch_clamps_and_uses_runtime_strides(dtype, axes):
    helper = next(
        n
        for n in ast.parse(PATH.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "_process_single_row"
    )
    branch = next(n for n in ast.walk(helper) if isinstance(n, ast.If) and ast.unparse(n.test) == "GATHER_CACHE")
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
        exec(compile(ast.Module(body=[branch], type_ignores=[]), str(PATH), "exec"), ns)
        for axis, key in enumerate(("t_cos_offset", "h_cos_offset", "w_cos_offset")):
            expected = values[axis if axes == 3 else 0, token].long().clamp(0, 16) * 80
            assert ns[key].dtype == torch.int64
            assert torch.equal(ns[key], expected)


@pytest.mark.parametrize("block,grouped", [(2, False), (4, False), (1, True)])
def test_direct_static_constraints_reject_other_routes(block, grouped):
    kernel = next(
        n
        for n in ast.parse(PATH.read_text()).body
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
        exec(compile(ast.Module(body=checks, type_ignores=[]), str(PATH), "exec"), ns)
