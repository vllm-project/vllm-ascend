# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Run the production split/merge arithmetic with NumPy in place of the Triton intrinsics."""

from __future__ import annotations

import ast
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2] / "vllm_ascend"
TREE = ROOT / "ops/triton/spec_decode/tree"
MODEL = ROOT / "models/deepseek_v41/model.py"


class Vector(np.ndarray):
    def to(self, dtype, bitcast=False):
        return self.view(dtype) if bitcast else self.astype(dtype)


def vector(x):
    return np.asarray(x).view(Vector)


class Pointer:
    def __init__(self, data, index=0):
        self.data = data.reshape(-1)
        self.index = index

    def __add__(self, offset):
        return Pointer(self.data, self.index + offset)


class Language:
    int32, int64, float32 = np.int32, np.int64, np.float32
    maximum, minimum, exp, log, cumsum = np.maximum, np.minimum, np.exp, np.log, np.cumsum
    static_range = range

    def program_id(self, dim):
        return self.pid[dim]

    def cdiv(self, a, b):
        return (a + b - 1) // b

    def arange(self, a, b):
        return vector(np.arange(a, b, dtype=np.int32))

    def full(self, shape, fill, dtype):
        return vector(np.full(shape, fill, dtype=dtype))

    def max(self, x, axis):
        return vector(np.max(x, axis=axis))

    def min(self, x, axis):
        return vector(np.min(x, axis=axis))

    def sum(self, x, axis):
        return vector(np.sum(x, axis=axis))

    def where(self, mask, a, b):
        assert np.asarray(mask).dtype == np.bool_
        result = vector(np.where(mask, a, b))
        # Triton lowers literal choices (e.g. E2M1 magnitudes) as FP32.
        return result.astype(np.float32) if result.dtype == np.float64 else result

    def load(self, ptr, mask=True, other=0):
        idx = self.where(mask, ptr.index, 0)
        return self.where(mask, ptr.data[idx], other)

    def store(self, ptr, value, mask=True):
        assert np.asarray(mask).dtype == np.bool_
        ptr.data[np.asarray(ptr.index)[mask]] = np.broadcast_to(value, np.shape(ptr.index))[mask]


def methods(path, names, **ns):
    nodes = [
        n
        for n in ast.walk(ast.parse(path.read_text(encoding="utf8")))
        if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    assert len(nodes) == len(names)
    for n in nodes:
        n.decorator_list = []
    exec(compile(ast.Module(nodes, []), str(path), "exec"), ns)
    return NS(**{k: ns[k] for k in names})


@pytest.mark.parametrize("rows,k,v", [(1, 8, 129280), (8, 8, 129280), (32, 8, 129280), (1, 1, 4097), (2, 5, 8193)])
def test_split_topk_lse(rows, k, v):
    tl = Language()
    ops = methods(
        TREE / "topk_lse_v2.py",
        ["_split_geometry", "_choose_splits_block", "_candidate_key", "_split_topk_lse", "_merge_topk_lse"],
        tl=tl,
    )
    assert ops._split_geometry(1, v, 9) is None
    assert ops._split_geometry(32, 129280, 8) == (2, 2048)
    assert ops._split_geometry(32, 131072, 8) == (2, 2048)
    assert ops._split_geometry(32, 131073, 8) == (3, 2048)
    for m in (33, 64, 88, 96):
        assert ops._split_geometry(m, 129280, k) is None
    splits, block = ops._split_geometry(rows, v, k)
    x = np.random.default_rng(12).integers(-100, -2, size=(rows, v)).astype(np.float32)
    x[:, :128] = -np.inf
    x[:, -3:] = -1
    if rows > 1:
        x[1, ::512] = 3
        x[1, -1] = 4
    if rows == 8:
        # Exactly representable BF16 values. Exercise both within- and cross-split ties.
        x[2] = -2
        x[3] = -3
        x[3, np.linspace(0, v - 1, 12, dtype=int)] = 16
        x[3, -2] = 17
    scores, ids, lse, origin = run_split(ops, tl, x, splits, block, k)
    expected = np.argsort(-x, axis=1, kind="stable")[:, :k]
    np.testing.assert_array_equal(ids, expected)
    if rows == 8:
        np.testing.assert_array_equal(ids[2], np.arange(k))
        np.testing.assert_array_equal(ids[3], np.r_[v - 2, np.linspace(0, v - 1, 12, dtype=int)[: k - 1]])
    np.testing.assert_array_equal(origin, 0)
    np.testing.assert_allclose(lse, np.log(np.exp(x.astype(np.float64)).sum(1)), rtol=1e-6)
    np.testing.assert_array_equal(scores, np.take_along_axis(x, expected, axis=1) - lse[:, None])


def run_split(ops, tl, x, splits, block, k):
    rows, v = x.shape
    pm, ps = (np.empty(rows * splits, np.float32) for _ in range(2))
    pv = np.empty(rows * splits * k, np.float32)
    pi = np.empty(rows * splits * k, np.int32)
    scores, ids = np.empty((rows, k), np.float32), np.empty((rows, k), np.int64)
    lse, origin = np.empty(rows, np.float32), np.full(rows, -1, np.int64)
    for pid in range(rows * splits):
        tl.pid = (pid,)
        ops._split_topk_lse(*map(Pointer, (x, pm, ps, pv, pi)), v, v, splits, block, k)
    for row in range(rows):
        tl.pid = (row,)
        ops._merge_topk_lse(
            *map(Pointer, (pm, ps, pv, pi, scores, ids, lse, origin)),
            v,
            splits,
            1 << (splits - 1).bit_length(),
            k,
            1 << (splits * k - 1).bit_length(),
            True,
        )
    return scores, ids, lse, origin


@pytest.mark.parametrize("m", [1, 2, 8, 16])
def test_split_dummy_capture(m):
    tl = Language()
    ops = methods(
        TREE / "topk_lse_v2.py",
        ["_split_geometry", "_choose_splits_block", "_candidate_key", "_split_topk_lse", "_merge_topk_lse"],
        tl=tl,
    )
    v, k = 129280, 8
    splits, block = ops._split_geometry(m, v, k)
    # Exercise one independent row at each root/frontier split geometry.
    x = np.zeros((3, v), np.float32)
    x[0] = np.nan
    x[1] = -np.inf
    x[2, 0] = np.nan
    scores, ids, lse, origin = run_split(ops, tl, x, splits, block, k)
    assert ((ids >= 0) & (ids < v)).all()
    np.testing.assert_array_equal(ids, np.arange(k)[None, :] + np.array([[0], [0], [1]]))
    np.testing.assert_array_equal(origin, 0)
    np.testing.assert_allclose(lse, np.log([v, v, v - 1]), rtol=1e-6)
    np.testing.assert_array_equal(scores, np.broadcast_to(-lse[:, None], scores.shape))


@pytest.mark.parametrize("invalid", [-1, 129280, 2147483647])
def test_merge_rejects_invalid_partial_id(invalid):
    tl = Language()
    tl.pid = (0,)
    ops = methods(TREE / "topk_lse_v2.py", ["_merge_topk_lse"], tl=tl)
    ids = np.full(1, -99, np.int64)
    buffers = (
        np.zeros(1, np.float32),
        np.ones(1, np.float32),
        np.zeros(1, np.float32),
        np.array([invalid], np.int32),
        np.empty(1, np.float32),
        ids,
        np.empty(1, np.float32),
        np.empty(1, np.int64),
    )
    ops._merge_topk_lse(*map(Pointer, buffers), 129280, 1, 1, 1, 16, False)
    assert ids[0] == 0


@pytest.mark.parametrize("max_q,bh", [(8, 4), (9, 2), (16, 2)])
@pytest.mark.parametrize("heads", [32, 64])
def test_head_tiles_are_ordered(max_q, bh, heads):
    device = NS(index=0)
    torch = NS(npu=NS(current_stream=lambda _: NS(npu_stream=1)), empty=Mock(), float32="fp32", int32="int")
    workspace = methods(
        TREE / "a5_joint_topk.py",
        ["_private_workspace", "reserve_private_scores"],
        torch=torch,
        envs=NS(VLLM_ASCEND_TREE_HEAD_TILED_PRIVATE=True),
        _PRIVATE_WORKSPACES={},
    )
    workspace.reserve_private_scores(device, 16, max_q)
    torch.empty.reset_mock()
    assert workspace._private_workspace(device, 16, max_q, heads, bh, True)[0] == 4
    torch.empty.assert_not_called()
    assert workspace._private_workspace(device, 16, max_q, heads, bh, False)[0] == 1
    tl = Language()
    ops = methods(
        TREE / "a5_joint_topk.py",
        ["_score_private_kernel", "_merge_private_kernel", "_decode_pairs", "_dequant_e2m1_nibble"],
        tl=tl,
    )
    rng = np.random.default_rng(777)

    def i32(x):
        return np.asarray(x, dtype=np.int32)

    def packed(n):
        return rng.integers(0, 256, size=n, dtype=np.uint8)

    start, valid = i32([1024]), np.array([True])
    prefix = np.arange(512, dtype=np.int32)
    values = rng.normal(size=512).astype(np.float32)
    inputs = (
        start,
        i32([max_q - 1]),
        i32(np.arange(max_q)),
        i32([0]),
        i32([0]),
        valid,
        i32([0]),
        i32([0]),
        packed(heads * 64),
        np.full(heads * 4, 126, np.uint8),
        rng.normal(size=heads).astype(np.float32),
        packed(max_q * 64),
        np.full(max_q * 4, 127, np.uint8),
    )
    results = []
    for tiles in (1, 4):
        groups = 1 if tiles == 1 else heads // bh
        scores = np.zeros((groups, max_q), np.float32)
        slots = np.empty(max_q, np.int32)
        ba = 1 << (max_q - 1).bit_length()
        for tile in range(tiles):
            tl.pid = (0, tile)
            ops._score_private_kernel(
                *map(Pointer, (*inputs, scores, slots)),
                128 * 64,
                64,
                128 * 4,
                4,
                max_q,
                max_q,
                1,
                1024,
                heads,
                ba,
                bh,
                tiles,
            )
        selected = np.empty(512, np.int32)
        lengths = np.empty(1, np.int32)
        debug = np.full(max_q, np.nan, np.float32)
        ops._merge_private_kernel(
            *map(Pointer, (start, valid, prefix, values, slots, scores, selected, lengths)),
            1,
            max_q,
            512,
            groups,
            ba,
            Pointer(debug),
            True,
        )
        assert np.isfinite(debug).all()
        assert (selected >= 1024).any()
        results.append((selected, lengths, debug))
    for a, b in zip(*results):
        np.testing.assert_array_equal(a, b)


def test_cross_layer_handoff():
    class Impl:
        def can_share_mx(self, attn):
            return True

    mask = object()
    ctx = NS(moe_comm_type=1, mc2_mask=mask, additional_kwargs={})
    cbd = NS(hc_post_norm=Mock(return_value=("updated", "norm", "q", "s")), accepts_mx=lambda _: True)
    ops = methods(
        MODEL,
        ["_try_fuse_attention_input"],
        cbd=cbd,
        _EXTRA_CTX=ctx,
        MoECommType=NS(MC2=1),
        is_forward_context_available=lambda: True,
        get_forward_context=lambda: ctx,
        MHCMixes=NS,
        AscendDSAV41Impl=Impl,
    )
    layer = NS(
        engram=None,
        input_layernorm="norm_layer",
        use_sequence_parallel=False,
        use_pcp=False,
        _supports_deepgemm_mega_mhc=lambda *a: False,
        hc_pre=Mock(return_value=("unused", "post", "comb", "next")),
        hc_attn_fn=1,
        hc_attn_scale=2,
        hc_attn_base=3,
        self_attn=NS(v41_impl=Impl(), wq_a=1, wkv=2),
    )
    state = NS(attention_qkv=None)
    mixes = NS(pre="delayed")
    run = lambda: ops._try_fuse_attention_input(layer, "x", "r", mixes, state)
    residual, (x, new) = run()
    assert (residual, x, new.pre, state.attention_qkv) == ("updated", "norm", "next", ("q", "s"))
    layer.hc_pre.assert_called_once_with("updated", 1, 2, 3, "delayed")
    cbd.hc_post_norm.assert_called_once_with("x", "r", mixes, "norm_layer", mask)
    layer.engram = object()
    assert run() is None
    assert cbd.hc_post_norm.call_count == 1
    layer.engram = None
    ctx.additional_kwargs["use_mega_moe"] = True
    cbd.hc_post_norm.return_value = None
    assert run() is None
    assert cbd.hc_post_norm.call_args.args[-1] is None
    assert layer.hc_pre.call_count == 1


def test_ffn_handoff():
    mlp = Mock(tp_size=1, is_sequence_parallel=False, return_value="ffn")
    mlp.experts._megamoe_shared_expert_fused = False
    layer = NS(
        post_attention_layernorm="norm",
        use_sequence_parallel=False,
        use_pcp=False,
        _supports_deepgemm_mega_mhc=lambda *a: False,
        hc_pre=Mock(return_value=("discard", "post", "comb", "next")),
        hc_post=Mock(),
        hc_ffn_fn=1,
        hc_ffn_scale=2,
        hc_ffn_base=3,
        mlp=mlp,
    )
    cbd = NS(hc_post_norm=Mock(return_value=("updated", "bf16", "q", "scale")), accepts_mx=lambda _: True)
    ops = methods(MODEL, ["_forward_ffn"], cbd=cbd, MHCMixes=NS)
    mixes = NS(pre="delayed", post="post", comb="comb")
    updated, x, new = ops._forward_ffn(layer, "x", "r", mixes, "ids")
    assert (updated, x, new.pre) == ("updated", "ffn", "next")
    layer.hc_post.assert_not_called()
    layer.hc_pre.assert_called_once_with("updated", 1, 2, 3, "delayed")
    mlp.assert_called_once_with("bf16", input_ids="ids", already_sequence_parallel=False, shared_mx=("q", "scale"))


def test_capture_uses_preallocated_workspace():
    npu = NS(is_current_stream_capturing=lambda: False, current_stream=lambda device: NS(npu_stream=7))
    torch = NS(
        npu=npu,
        empty=Mock(side_effect=lambda *a, **kw: object()),
        float32="float",
        int64="long",
        bfloat16="bf",
        int32="int",
    )
    device = NS(index=0)
    ops = methods(
        TREE / "topk_lse_v2.py", ["reserve_candidates", "_get_lse_workspace"], torch=torch, _LSE_WORKSPACES={}
    )
    ws = ops.reserve_candidates(device, 8, 8, 6)
    root = ops.reserve_candidates(device, 2, 8, 24)
    frontier = ops.reserve_candidates(device, 16, 8, 3)
    assert root is not frontier
    assert any(call.args[0] == (16, 3, 8) for call in torch.empty.call_args_list)
    npu.is_current_stream_capturing = lambda: True
    torch.empty.reset_mock()
    assert ops.reserve_candidates(device, 8, 8, 6) is ws
    assert ops.reserve_candidates(device, 2, 8, 24) is root
    assert ops.reserve_candidates(device, 16, 8, 3) is frontier
    npu.current_stream = lambda device: NS(npu_stream=8)
    assert ops.reserve_candidates(device, 8, 8, 6) is None
    torch.empty.assert_not_called()


@pytest.mark.parametrize("live", [False, True])
def test_hc_row_delayed_collapse_with_masked_nan(live):
    # Model BF16 conversions with the same round-to-nearest-even boundaries.
    def narrow(x, mask=None):
        bits = x.astype(np.float32).view(np.uint32)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
        return bits.view(np.float32)

    def store(dst, off, v, *args, **kwargs):
        dst[off : off + 64] = v

    def destructive_madd(lhs, rhs, acc, mask):
        lhs[:] = lhs.astype(np.float64) * rhs + acc
        return lhs

    reg = NS(
        create_mask=lambda *args, **kwargs: True,
        vreinterpret=lambda a, t: a.view(t),
        vload=lambda a, off: a[off : off + 256 // a.itemsize],
        vbitwise_and=lambda a, b, mask: a & b,
        vdup=lambda a, mask: np.full(64, np.ravel(a)[0], dtype=np.float32),
        vdups=lambda a, t, mask: t(a),
        veqs=lambda a, b, mask: a == b,
        varange=lambda start, t: np.arange(64, dtype=t),
        vreduce_sum=lambda x, mask: x.sum(),
        vselect=lambda a, b, cond_mask: np.where(cond_mask, a, b),
        vmul=lambda a, b, mask: a * b,
        vmadd=destructive_madd,
        vadd=lambda a, b, mask: a + b,
        vstore_pack=store,
        vcast=lambda a, *args, **kwargs: a,
        RegLayout=NS(ZERO=0),
        PackMode=NS(B32_TO_B16=0),
    )
    ops = methods(
        ROOT / "ops/cannbot_dsl/hc_post_collapse_rmsnorm_mxquant.py",
        ["_post_row", "_combine", "_coefficient", "_madd"],
        vf=lambda **kw: nullcontext(),
        dsl=NS(range=range),
        reg=reg,
        dtypes=np,
        narrow=narrow,
        load32=lambda a, off, mask: a[off : off + 64],
    )
    rng = np.random.default_rng(22)
    x = narrow(rng.normal(size=5120))
    if not live:
        x.fill(np.nan)
    old = narrow(rng.normal(size=(4, 5120)))
    out = np.full_like(old, np.nan)
    collapsed = np.full(5120, np.nan, dtype=np.float32)
    pre, post, comb = rng.random((3, 64), dtype=np.float32)
    # Poison the other pair and the unused lanes of each UB register.
    base = 4 if live else 0
    flags = np.full(64, np.nan, dtype=np.float32)
    flags[:8] = float(live)
    for mix in (pre, post):
        mix[:base] = np.nan
        mix[base + 4 :] = np.nan
    comb[16:] = np.nan
    original = old.copy()
    ops._post_row(x, old.ravel(), out.ravel(), pre, post, flags, comb, collapsed, base)
    np.testing.assert_array_equal(old, original)
    expected = np.zeros_like(out)
    for i in (0, 3, 1, 2):
        expected[:] = expected + comb[4 * i : 4 * i + 4, None].astype(np.float64) * old[i]
    if live:
        expected[:] = expected + post[base : base + 4, None].astype(np.float64) * x
    expected = narrow(expected)
    np.testing.assert_array_equal(out, expected)
    y = np.zeros(5120, dtype=np.float32)
    for j in range(4):
        y += expected[j] * pre[base + j]
    np.testing.assert_array_equal(collapsed, narrow(y))


@pytest.mark.parametrize("requests,tokens,rows", [(1, 8, 1), (2, 16, 2), (4, 32, 4), (None, 6, 6), (None, 32, 8)])
def test_dflash_capture_descriptor(monkeypatch, requests, tokens, rows):
    reserve = Mock()
    geometry = methods(TREE / "topk_lse_v2.py", ["_split_geometry", "_choose_splits_block"])
    geometry.reserve_candidates = reserve
    monkeypatch.setitem(sys.modules, "vllm_ascend", NS(envs=NS(VLLM_ASCEND_TREE_FUSED_TOPK_LSE=True)))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.spec_decode.tree.topk_lse_v2", geometry)
    desc = NS(num_reqs=requests, num_tokens=tokens, cg_mode="FULL")
    manager = NS(
        speculator=NS(tree_shape=NS(topk=8, budget=15, depth=7)),
        device="npu",
        vllm_config=NS(model_config=NS(get_vocab_size=lambda: 129280)),
        max_num_reqs=8,
    )
    ops = methods(
        ROOT / "worker/v2/spec_decode/dflash/aclgraph.py",
        ["_capture_stream"],
        super=lambda: NS(_capture_stream=lambda d: "draft"),
        torch=NS(npu=NS(stream=nullcontext)),
    )
    assert ops._capture_stream(manager, desc) == "draft"
    assert {call.args[1] for call in reserve.call_args_list} == {m for m in (rows, rows * 7, rows * 8) if m <= 32}


def test_hc_parameter_storage():
    torch = pytest.importorskip("torch")
    fn = Mock()
    cbd = methods(
        ROOT / "ops/cannbot_dsl/__init__.py",
        ["_as_base_tensor", "_invoke", "pack_hc_controls", "outputs", "hc_post_norm"],
        torch=torch,
        envs=NS(VLLM_ASCEND_CBD_HC_POST_NORM=True),
        HC_OP="hc_post_collapse_rmsnorm_mxquant",
        KV_OP="kv_norm_partial_rope",
        _supported=lambda _: True,
        lookup=lambda *_: fn,
    )
    weight = torch.nn.Parameter(torch.zeros(5120, dtype=torch.bfloat16))
    norm = NS(weight=weight, variance_epsilon=1e-6)
    mixes = NS(pre=torch.ones(1, 4), post=torch.ones(1, 4), comb=torch.ones(1, 4, 4))
    x = torch.zeros(1, 5120, dtype=torch.bfloat16)
    residual = torch.zeros(1, 4, 5120, dtype=torch.bfloat16)
    with torch.inference_mode():
        cbd.hc_post_norm(x, residual, mixes, norm, torch.ones(1, dtype=torch.bool))
    args = fn.call_args.args
    assert type(args[6]) is torch.Tensor
    assert args[6].data_ptr() == weight.data_ptr()
    assert all(type(arg) is torch.Tensor for arg in args if isinstance(arg, torch.Tensor))


def test_hc_fma_cancellation():
    reg = NS(vmadd=lambda a, b, c, mask: np.float32(np.float64(a) * b + c))
    hc = methods(ROOT / "ops/cannbot_dsl/hc_post_collapse_rmsnorm_mxquant.py", ["_madd"], reg=reg)
    assert hc._madd(-1, np.float32(1.5), np.float32(2 / 3), True) == 2**-25


def test_kv_norm_interleaved_rotary_row():
    def bf(x, *args):
        bits = x.astype(np.float32).view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)

    def divide(x, y, mask, precision_mode):
        assert precision_mode
        return x / y

    def store(dst, off, src, *args, **kwargs):
        dst[off : off + 64] = src

    def interleave(a, b):
        return np.column_stack((a, b)).reshape(2, 64)

    reg = NS(
        create_mask=lambda *args, **kw: True,
        vdups=lambda a, t, mask: t(a),
        vmul=lambda a, b, mask: a * b,
        vadd=lambda a, b, mask: a + b,
        vadds=lambda a, b, mask: a + b,
        vdiv=divide,
        vsqrt=lambda x, mask: np.sqrt(x),
        vreduce_sum=lambda a, mask: a.sum(),
        vdup=lambda a, mask: a,
        vstore=store,
        vstore_pack=store,
        vmem_bar=lambda mode: None,
        vload=lambda a, off: a[off : off + 64],
        vload_deinterleave=lambda a, off: (a[off::2], a[off + 1 :: 2]),
        vinterleave=interleave,
        PackMode=NS(B32_TO_B16=0),
    )
    kv = methods(
        ROOT / "ops/cannbot_dsl/kv_norm_partial_rope.py",
        ["_row", "_rotate"],
        vf=lambda **kw: nullcontext(),
        dsl=NS(range=range),
        reg=reg,
        dtypes=np,
        narrow=bf,
        rounded=bf,
        load32=lambda a, off, mask: a[off : off + 64],
    )
    rng = np.random.default_rng(34)
    x, gamma = bf(rng.standard_normal((2, 512)))
    angle = np.repeat(rng.standard_normal(32).astype(np.float32), 2)
    cos, sin = np.cos(angle), np.sin(angle)
    y = np.full(512, np.nan, dtype=np.float32)
    eps = np.float32(1e-6)
    kv._row(x, gamma, cos, sin, eps, np.full(128, np.nan, np.float32), y)
    inv = np.float32(1) / np.sqrt((x * x).mean() + eps)
    raw = x * inv * gamma
    expected = bf(raw)

    def rotate(tail):
        pair = tail.reshape(-1, 2)
        rotated = np.stack((-pair[:, 1], pair[:, 0]), axis=1).ravel()
        return bf(tail * cos + rotated * sin)

    expected[448:] = rotate(expected[448:])
    assert (expected[448:] != rotate(raw[448:])).any()
    np.testing.assert_array_equal(y, expected)


def test_kv_rope_dispatch():
    cbd = NS(kv_norm_rope=Mock(return_value=object()))
    ops = methods(ROOT / "attention/dsa_v41.py", ["_normalize_kv", "_project_kv"], cbd=cbd)
    cls = NS(_apply_rotary=Mock())
    cls._normalize_kv = lambda *args: ops._normalize_kv(cls, *args)
    attn = NS(
        head_dim=512,
        nope_head_dim=448,
        rotary_emb=NS(is_neox_style=False),
        wkv=Mock(return_value=NS(ndim=2, shape=(16, 512))),
        kv_norm=Mock(),
    )
    args = (attn, object(), object(), object())
    assert ops._project_kv(cls, *args) is cbd.kv_norm_rope.return_value
    attn.kv_norm.assert_not_called()
    attn.rotary_emb.is_neox_style = True
    ops._project_kv(cls, *args)
    cbd.kv_norm_rope.assert_called_once()
    attn.kv_norm.assert_called_once()
    cls._apply_rotary.assert_called_once()


@pytest.mark.parametrize("n", [1, 7, 16, 43, 64])
def test_hc_aligned_pairs(n):
    class Mix(np.ndarray):
        def view(self, rows, cols):
            return self.reshape(rows, cols)

    def pad(x, padding):
        assert padding == (0, 0, 0, 1)
        return np.pad(x, ((0, 1), (0, 0))).view(Mix)

    host = methods(
        ROOT / "ops/cannbot_dsl/__init__.py",
        ["pack_hc_controls"],
        torch=NS(nn=NS(functional=NS(pad=pad))),
        _active_rows=lambda x: np.ones((len(x), 8), dtype=np.float32),
    )
    pre, post = (np.arange(n * 4, dtype=np.float32).reshape(n, 4).view(Mix) + i for i in (0, 100))
    a, b, flags = host.pack_hc_controls(pre, post, None)
    assert flags.shape == (n, 8)
    for original, paired in ((pre, a), (post, b)):
        assert paired.shape == ((n + 1) // 2, 8) and paired.strides == (32, 4)
        np.testing.assert_array_equal(paired.reshape(-1, 4)[:n], original)
        if n % 2:
            np.testing.assert_array_equal(paired[-1, 4:], 0)
        else:
            assert np.shares_memory(paired, original)
