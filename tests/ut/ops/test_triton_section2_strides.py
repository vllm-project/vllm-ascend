# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import pytest
import torch

import vllm_ascend.ops.triton.quantize_mxfp4_indexer as mxfp4_mod
import vllm_ascend.ops.triton.qwen4_exp.ple_lookup as ple_mod
import vllm_ascend.ops.triton.qwen4_exp.store_qsa_c8_kv_rows as c8_kv_mod


class _FakeKernel:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            resolved_grid = grid(kwargs) if callable(grid) else grid
            self.launches.append((resolved_grid, args, kwargs))

        return launch


@pytest.mark.parametrize("hnd", [False, True])
def test_store_qsa_c8_kv_rows_handles_unit_and_strided_cache_and_vscale(monkeypatch, hnd):
    fake = _FakeKernel()
    monkeypatch.setattr(c8_kv_mod, "_store_c8_kv_rows", fake)
    monkeypatch.setattr(c8_kv_mod, "get_vectorcore_num", lambda: 40)
    monkeypatch.setattr(c8_kv_mod.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False)

    # 1. Production unit-stride cache writes directly without staging and normalizes v_scale.
    shape_u = (1, 2, 128, 128) if hnd else (1, 128, 2, 128)
    kc_u = torch.zeros(shape_u, dtype=torch.int8)
    vc_u = torch.zeros(shape_u, dtype=torch.int8)
    ks = torch.zeros((1, 2, 128, 1), dtype=torch.float32)
    slots = torch.tensor([0], dtype=torch.int64)
    keys = torch.ones((1, 2, 128), dtype=torch.bfloat16)
    values = torch.ones((1, 2, 128), dtype=torch.bfloat16)
    v_scale_strided = torch.ones((2, 256), dtype=torch.float32)[:, ::2]

    c8_kv_mod.store_qsa_c8_kv_rows(kc_u, vc_u, ks, slots, keys, values, v_scale_strided)
    assert len(fake.launches) == 1
    _grid, args, _kwargs = fake.launches[0]
    assert args[3].data_ptr() == kc_u.data_ptr()
    assert args[6].is_contiguous()
    assert args[23] == 128  # vs_head_stride

    # 2. 1D flattened (HEADS * DIM,) v_scale steps by dim (not 0).
    v_scale_flat = torch.ones((2 * 128,), dtype=torch.float32)
    c8_kv_mod.store_qsa_c8_kv_rows(kc_u, vc_u, ks, slots, keys, values, v_scale_flat)
    assert fake.launches[1][1][23] == 128

    # 3. Non-unit last-dim cache strides stage through contiguous buffers and preserve skipped bytes.
    sentinel = -55
    shape_s = (1, 2, 128, 256) if hnd else (1, 128, 2, 256)
    kc_backing = torch.full(shape_s, sentinel, dtype=torch.int8)
    vc_backing = torch.full(shape_s, sentinel, dtype=torch.int8)

    def _fill_stage(_grid):
        def _launch(*args, **kwargs):
            args[3][0, 0].fill_(7)
            args[4][0, 0].fill_(9)
            args[5][0, 0].fill_(1.5)

        return _launch

    monkeypatch.setattr(
        c8_kv_mod, "_store_c8_kv_rows", type("_Filler", (), {"__getitem__": staticmethod(_fill_stage)})()
    )
    c8_kv_mod.store_qsa_c8_kv_rows(kc_backing[..., ::2], vc_backing[..., ::2], ks, slots, keys, values, v_scale_strided)
    kc_tok = kc_backing.transpose(1, 2) if hnd else kc_backing
    vc_tok = vc_backing.transpose(1, 2) if hnd else vc_backing
    assert (kc_tok[0, 0, :, ::2] == 7).all() and (kc_tok[0, 0, :, 1::2] == sentinel).all()
    assert (vc_tok[0, 0, :, ::2] == 9).all() and (vc_tok[0, 0, :, 1::2] == sentinel).all()
    assert (ks[0, :, 0, 0] == 1.5).all()


def test_write_mxfp4_indexer_cache_forwards_last_dim_strides(monkeypatch):
    fake = _FakeKernel()
    monkeypatch.setattr(mxfp4_mod, "_write_mxfp4_indexer_cache_kernel", fake)

    x = torch.randn((2, 128), dtype=torch.bfloat16)
    slots = torch.tensor([[0, 0], [0, 1]], dtype=torch.int32)
    data_cache = torch.zeros((1, 8, 1, 128), dtype=torch.uint8)[..., ::2]
    scale_cache = torch.zeros((1, 8, 1, 8), dtype=torch.uint8)[..., ::2]

    mxfp4_mod.write_mxfp4_indexer_cache(x, slots, data_cache, scale_cache)

    assert len(fake.launches) == 1
    _grid, args, _kwargs = fake.launches[0]
    assert args[11:17] == (
        data_cache.stride(0),
        data_cache.stride(1),
        data_cache.stride(3),
        scale_cache.stride(0),
        scale_cache.stride(1),
        scale_cache.stride(3),
    )
    assert args[13] == 2
    assert args[16] == 2


def test_ple_lookup_stride_resolution_and_edge_cases(monkeypatch):
    fake = _FakeKernel()
    monkeypatch.setattr(ple_mod, "_lookup", fake)
    monkeypatch.setattr(ple_mod, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(ple_mod.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False)

    ptrs = torch.zeros((1,), dtype=torch.int64)

    # 2D row-padded view: (2, 32) inside (2, 64)
    ids = torch.tensor([0, 1], dtype=torch.int64)
    out_view = torch.zeros((2, 64), dtype=torch.bfloat16)[:, :32]
    ple_mod.lookup(ptrs, ids, out_view, 0, 16, 16)
    assert fake.launches[-1][1][5:7] == (64, 1)

    # Contiguous empty leading dimensions must skip launch without raising.
    ple_mod.lookup(
        ptrs, torch.empty((2, 0), dtype=torch.int64), torch.empty((2, 0, 32), dtype=torch.bfloat16), 0, 16, 16
    )
    ple_mod.lookup(
        ptrs, torch.empty((2, 0, 3), dtype=torch.int64), torch.empty((2, 0, 3, 32), dtype=torch.bfloat16), 0, 16, 16
    )
    assert len(fake.launches) == 1

    # Contiguous 3D with size-1 inner dim (e.g. transposed (1, 4, 32) -> (4, 1, 32)) must succeed.
    out_size1 = torch.empty((1, 4, 32), dtype=torch.bfloat16).transpose(0, 1)
    assert out_size1.is_contiguous() and out_size1.shape == (4, 1, 32)
    ple_mod.lookup(ptrs, torch.zeros((4, 1), dtype=torch.int64), out_size1, 0, 16, 16)
    assert fake.launches[-1][1][5:7] == (32, 1)

    # Uniformly strided slice with size-1 dim: (4, 16, 32)[:, :1, :] has row stride 16*32=512.
    out_slice_s1 = torch.empty((4, 16, 32), dtype=torch.bfloat16)[:, :1, :]
    ple_mod.lookup(ptrs, torch.zeros((4, 1), dtype=torch.int64), out_slice_s1, 0, 16, 16)
    assert fake.launches[-1][1][5:7] == (512, 1)

    # Non-uniform leading strides and broadcast (zero-stride) outputs must raise ValueError.
    bad_3d = torch.zeros((2, 4, 64), dtype=torch.bfloat16)[:, :2, :32]
    with pytest.raises(ValueError, match="uniform row stride"):
        ple_mod.lookup(ptrs, torch.zeros((2, 2), dtype=torch.int64), bad_3d, 0, 16, 16)
    broadcast_out = torch.zeros((1, 32), dtype=torch.bfloat16).expand(4, 32)
    with pytest.raises(ValueError, match="positive strides"):
        ple_mod.lookup(ptrs, torch.zeros((4,), dtype=torch.int64), broadcast_out, 0, 16, 16)
