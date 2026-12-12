# SPDX-License-Identifier: Apache-2.0
import ast
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import _Language, _Pointer, _value, load_cpu_preparation
from vllm_ascend.models.qwen4_exp import gbsa


@pytest.mark.parametrize("dim,groups", [(192, 1), (256, 512)])
def test_mxfp4_gbsa_uses_logical_dimension_and_explicit_tail(monkeypatch, dim, groups):
    length = groups * 4 + 1
    pages = torch.zeros((1, (length + 127) // 128), dtype=torch.int32)
    compact = torch.full((1, groups + 3), -1, dtype=torch.int32)
    compact[0, :groups] = torch.arange(groups)
    meta = Mock(return_value=torch.empty(0, dtype=torch.int32))
    output = torch.empty(1, 12, dim, dtype=torch.bfloat16)
    run = Mock(return_value=(torch.ones_like(output), torch.empty(0)))
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", load_cpu_preparation())
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention_metadata", meta)
    monkeypatch.setattr(gbsa, "generic_block_sparse_attention", run)

    query = torch.empty(1, 12, dim // 2, dtype=torch.uint8)
    cache = torch.empty(2, 128, 1, dim // 2, dtype=torch.uint8)
    q_scale = torch.empty(1, 12, dim // 64, 2, dtype=torch.float8_e8m0fnu)
    k_scale = torch.empty(2, 128, 1, dim // 64, 2, dtype=torch.float8_e8m0fnu)
    v_scale = torch.empty(2, 2, 1, dim, 2, dtype=torch.float8_e8m0fnu)
    gbsa.qsa_gbsa_attention(
        query,
        cache,
        cache,
        compact,
        pages,
        torch.tensor([0]),
        torch.tensor([length - 1]),
        torch.tensor([length]),
        output,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )

    indices, counts = run.call_args.args[3:5]
    width = min(groups + 1, 512)
    assert counts.tolist() == [[width]]
    assert indices[0, 0].tolist() == [*range(width - 1), groups]
    assert meta.call_args.args[4] == dim
    assert meta.call_args.kwargs["quant_mode"] == run.call_args.kwargs["quant_mode"] == 4
    assert meta.call_args.kwargs["residual_block_mode"] == run.call_args.kwargs["residual_block_mode"] == 0
    assert run.call_args.args[0].shape[-1] == dim // 2
    assert run.call_args.kwargs["softmax_scale"] == dim**-0.5
    assert run.call_args.kwargs["attention_out_dtype"] == output.dtype
    assert run.call_args.kwargs["v_dequant_scale"] is v_scale
    assert torch.all(output == 1)


def _cpu_kernels(filename, names, tl):
    src = Path(__file__).resolve().parents[4] / "vllm_ascend/ops/triton/qwen4_exp" / filename
    mod = ast.parse(src.read_text())
    mod.body = [fn for fn in mod.body if isinstance(fn, ast.FunctionDef) and fn.name in names]
    for fn in mod.body:
        fn.decorator_list = []
    env = {"tl": tl}
    exec(compile(mod, str(src), "exec"), env)
    return env


def test_mxfp4_value_midpoints_and_strides():
    tl = _Language()
    tl.uint8, tl.uint32, tl.abs = np.uint8, np.uint32, np.abs
    kernels = _cpu_kernels("mxfp4.py", {"_e2m1_round_away", "_pack_value_row"}, tl)
    midpoints = np.array([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -8.0], np.float32)
    inv = np.exp2(np.arange(192) % 5 - 2).astype(np.float32)
    value = np.zeros(384, np.float32)
    value[::2] = np.tile(midpoints, 24) / inv
    packed = np.zeros(192, np.uint8)
    kernels["_pack_value_row"](_Pointer(value), _Pointer(inv), _Pointer(packed), 2, 2, 192, 128)
    np.testing.assert_array_equal(packed[::2], np.tile([0xA1, 0xC3, 0xE5, 0xF7], 24))
    assert not packed[1::2].any()


@pytest.mark.parametrize(
    "dim,heads,k_step,v_step,is_hnd",
    [(192, 1, 1, 1, False), (256, 2, 2, 2, True), (192, 2, 2, 3, False)],
    ids=["dense-nhd", "interleaved-hnd", "unequal-pitch-nhd"],
)
def test_union_mxfp4_materializes_each_head_and_strided_current_rows(dim, heads, k_step, v_step, is_hnd):
    # Run the Triton indexing and FP4 decode on the CPU with the preparation
    # tests' NumPy-backed memory model.
    tl = _Language()
    tl.uint16, tl.uint32, tl.float16 = np.uint16, np.uint32, np.float16
    tl.join = lambda a, b: _value(np.stack((a, b), axis=-1))
    program = 0
    tl.program_id = lambda _: _value(program)
    env = _cpu_kernels("union_cache.py", {"_decode_e8m0", "_decode_e2m1", "_restore_pages", "_scatter_current"}, tl)

    def page_layout(array):
        return array.swapaxes(1, 2) if is_hnd else array

    rng = np.random.default_rng(73)
    page_axes = (heads, 128) if is_hnd else (128, heads)
    k_pool = rng.integers(0, 256, size=(3, k_step, *page_axes, dim // 2), dtype=np.uint8)
    if k_step == v_step == 2:
        v_pool = k_pool
    else:
        v_pool = rng.integers(0, 256, size=(3, v_step, *page_axes, dim // 2), dtype=np.uint8)
    k, v = page_layout(k_pool[:, 0]), page_layout(v_pool[:, -1])
    ks = rng.integers(124, 131, size=(3, 128, heads, dim // 32), dtype=np.uint8)
    channels = rng.integers(124, 131, size=(3, 1, heads, dim, 1), dtype=np.uint8)
    vs = np.broadcast_to(channels, (3, 2, heads, dim, 2)).copy()
    pages = np.array([2, 1, 0], dtype=np.int64)
    # Only history pages 0 and 2 are live; -1 is the padded launch entry.
    restore = np.array([2, 0, -1], dtype=np.int32)
    out_k = np.zeros((len(pages), *page_axes, dim), dtype=np.float32)
    out_v = np.zeros_like(out_k)
    ptrs = [
        _Pointer(pages),
        _Pointer(restore),
        _Pointer(k_pool.ravel()),
        _Pointer(v_pool.ravel(), (v_step - 1) * v[0].size),
    ]
    ptrs.extend(_Pointer(x.ravel()) for x in (page_layout(ks), page_layout(vs), out_k, out_v))
    width = 1 << (dim - 1).bit_length()
    for program in range(len(pages) * 4 * heads):
        env["_restore_pages"](*ptrs, 128, 32, k.strides[0], v.strides[0], heads, is_hnd, dim, width, 32, True)

    # The two projection views have independent, non-dense head/column strides.
    k_base = rng.normal(size=(3, heads * 2, dim)).astype(np.float32)
    v_base = rng.normal(size=(3, heads, dim * 3)).astype(np.float32)
    fresh_k, fresh_v = k_base[:, ::2], v_base[:, :, ::3]
    dest = np.array([3, -1, 130], dtype=np.int64)
    ptrs = [_Pointer(x.ravel()) for x in (dest, k_base, v_base, out_k, out_v)]
    strides = [x.strides[axis] // x.itemsize for axis in range(3) for x in (fresh_k, fresh_v)]
    for program in range(len(dest) * heads):
        env["_scatter_current"](*ptrs, *strides, heads, is_hnd, 128, dim, width)

    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)

    def decode(packed):
        bits = np.stack([packed & 15, packed >> 4], axis=-1).reshape(*packed.shape[:-1], dim)
        return levels[bits & 7] * np.where(bits < 8, 1, -1)

    ref_k = np.ascontiguousarray((decode(k) * np.exp2(ks.astype(np.float32) - 127).repeat(32, axis=-1))[pages])
    ref_v = np.ascontiguousarray((decode(v) * np.exp2(channels[..., 0].astype(np.float32) - 127))[pages])
    ref_k[1] = ref_v[1] = 0
    ref_k.reshape(-1, heads, dim)[dest[[0, 2]]] = fresh_k[[0, 2]]
    ref_v.reshape(-1, heads, dim)[dest[[0, 2]]] = fresh_v[[0, 2]]
    np.testing.assert_array_equal(page_layout(out_k), ref_k)
    np.testing.assert_array_equal(page_layout(out_v), ref_v)
