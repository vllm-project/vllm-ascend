# SPDX-License-Identifier: Apache-2.0
import ast
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from tests.ut.models.qwen4_exp.test_gbsa_preparation import _Language, _Pointer, _value
from vllm_ascend.models.qwen4_exp import gbsa


@pytest.mark.parametrize("dim", [192, 256])
def test_mxfp4_gbsa_packed_inputs_use_logical_head_dimension(monkeypatch, dim):
    pages = torch.zeros((1, 1), dtype=torch.int32)
    prepare = Mock(return_value=(pages, pages, torch.tensor([4]), torch.tensor([0, 1]), pages))
    meta = Mock(return_value=torch.empty(0, dtype=torch.int32))
    output = torch.empty(1, 12, dim, dtype=torch.bfloat16)
    run = Mock(return_value=(torch.ones_like(output), torch.empty(0)))
    monkeypatch.setattr(gbsa, "prepare_qsa_gbsa_inputs", prepare)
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
        torch.zeros(1, 4, dtype=torch.int32),
        pages,
        torch.tensor([0]),
        torch.tensor([3]),
        torch.tensor([4]),
        output,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )

    assert meta.call_args.args[4] == dim
    assert meta.call_args.kwargs["quant_mode"] == run.call_args.kwargs["quant_mode"] == 4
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


@pytest.mark.parametrize("dim", [192, 256])
def test_mxfp4_static_value_uses_each_local_head_scale(dim):
    tl = _Language()
    tl.uint8, tl.uint32, tl.abs = np.uint8, np.uint32, np.abs
    kernels = _cpu_kernels("mxfp4.py", {"_e2m1_rne", "_pack_static_value"}, tl)
    midpoints = np.array([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -8.0], np.float32)
    value = np.zeros((3, 4, dim * 2), np.float32)
    view = value[:, ::2, ::2]
    inv = np.exp2(np.arange(2 * dim).reshape(2, dim) % 5 - 2).astype(np.float32)
    view[:] = np.tile(midpoints, dim // 8) / inv
    packed = np.zeros((3, 2, dim // 2), dtype=np.uint8)
    ptrs = [_Pointer(x.ravel()) for x in (value, inv, packed)]
    for tl.row in range(6):
        kernels["_pack_static_value"](*ptrs, *(s // view.itemsize for s in view.strides), 2, dim, 128)
    expected = np.tile(np.array([0xA0, 0xC2, 0xE4, 0xF6], np.uint8), (3, 2, dim // 8))
    np.testing.assert_array_equal(packed, expected)


@pytest.mark.parametrize("dim", [192, 256])
@pytest.mark.parametrize("heads", [1, 2])
def test_union_mxfp4_materializes_each_head_and_strided_current_rows(dim, heads):
    # Run the Triton indexing and FP4 decode on the CPU with the preparation
    # tests' NumPy-backed memory model.
    tl = _Language()
    tl.uint32 = np.uint32
    tl.program_id = lambda axis: _value(grid[axis])
    env = _cpu_kernels("union_cache.py", {"_scale", "_decode_e2m1", "_restore_pages", "_scatter_current"}, tl)

    rng = np.random.default_rng(73)
    shape = (3, 128, heads, dim // 2)
    k, v = rng.integers(0, 256, size=(2, *shape), dtype=np.uint8)
    ks = rng.integers(124, 131, size=(*shape[:-1], dim // 32), dtype=np.uint8)
    channels = rng.integers(124, 131, size=(3, 1, heads, dim, 1), dtype=np.uint8)
    vs = np.broadcast_to(channels, (3, 2, heads, dim, 2)).copy()
    pages = np.array([2, 0], dtype=np.int64)
    out_k = np.zeros((len(pages), 128, heads, dim), dtype=np.float32)
    out_v = np.zeros_like(out_k)
    ptrs = [_Pointer(x.ravel()) for x in (pages, k, v, ks, vs, out_k, out_v)]
    width = 1 << (dim - 1).bit_length()
    for grid in np.ndindex(len(pages) * 4, heads):
        env["_restore_pages"](*ptrs, heads, dim, width, 32, True)

    # The two projection views have independent, non-dense head/column strides.
    k_base = rng.normal(size=(3, heads * 2, dim)).astype(np.float32)
    v_base = rng.normal(size=(3, heads, dim * 3)).astype(np.float32)
    fresh_k, fresh_v = k_base[:, ::2], v_base[:, :, ::3]
    dest = np.array([3, -1, 130], dtype=np.int64)
    ptrs = [_Pointer(x.ravel()) for x in (dest, k_base, v_base, out_k, out_v)]
    strides = [s // x.itemsize for x in (fresh_k, fresh_v) for s in x.strides]
    for grid in np.ndindex(len(dest), heads):
        env["_scatter_current"](*ptrs, *strides, heads, dim, width)

    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)

    def decode(packed):
        bits = np.stack([packed & 15, packed >> 4], axis=-1).reshape(*packed.shape[:-1], dim)
        return levels[bits & 7] * np.where(bits < 8, 1, -1)

    ref_k = (decode(k) * np.exp2(ks.astype(np.float32) - 127).repeat(32, axis=-1))[pages]
    ref_v = (decode(v) * np.exp2(channels[..., 0].astype(np.float32) - 127))[pages]
    ref_k.reshape(-1, heads, dim)[dest[[0, 2]]] = fresh_k[[0, 2]]
    ref_v.reshape(-1, heads, dim)[dest[[0, 2]]] = fresh_v[[0, 2]]
    np.testing.assert_array_equal(out_k, ref_k)
    np.testing.assert_array_equal(out_v, ref_v)
