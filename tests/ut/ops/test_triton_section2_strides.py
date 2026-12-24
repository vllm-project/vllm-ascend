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


def test_store_qsa_c8_kv_rows_forwards_inner_dim_and_vscale_strides(monkeypatch):
    fake = _FakeKernel()
    monkeypatch.setattr(c8_kv_mod, "_store_c8_kv_rows", fake)
    monkeypatch.setattr(c8_kv_mod, "get_vectorcore_num", lambda: 40)
    monkeypatch.setattr(c8_kv_mod.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False)

    kc_backing = torch.zeros((1, 128, 1, 256), dtype=torch.int8)
    vc_backing = torch.zeros((1, 128, 1, 256), dtype=torch.int8)
    kc = kc_backing[..., ::2]  # shape (1, 128, 1, 128), stride(3)=2
    vc = vc_backing[..., ::2]
    ks = torch.zeros((1, 1, 128, 1), dtype=torch.float32)
    slots = torch.tensor([0], dtype=torch.int64)
    keys = torch.ones((1, 1, 128), dtype=torch.bfloat16)
    values = torch.ones((1, 1, 128), dtype=torch.bfloat16)
    v_scale = torch.ones((1, 256), dtype=torch.float32)[:, ::2]

    c8_kv_mod.store_qsa_c8_kv_rows(kc, vc, ks, slots, keys, values, v_scale)

    assert len(fake.launches) == 1
    _grid, args, _kwargs = fake.launches[0]
    # Stride args: slot(1) + keys(3) + values(3) + kc(4) + vc(4) + ks(3) + v_scale(2)
    assert args[17] == kc.stride(3) == 2
    assert args[21] == vc.stride(3) == 2
    assert args[25] == v_scale.stride(0)
    assert args[26] == v_scale.stride(1) == 2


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


def test_ple_lookup_forwards_strided_output_and_rejects_nonuniform_leading_dims(monkeypatch):
    fake = _FakeKernel()
    monkeypatch.setattr(ple_mod, "_lookup", fake)
    monkeypatch.setattr(ple_mod, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(ple_mod.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False)

    ptrs = torch.zeros((1,), dtype=torch.int64)
    ids = torch.tensor([0, 1], dtype=torch.int64)
    backing = torch.zeros((2, 64), dtype=torch.bfloat16)
    out_view = backing[:, :32]  # row_stride=64, col_stride=1

    ple_mod.lookup(ptrs, ids, out_view, 0, 16, 16)

    assert len(fake.launches) == 1
    grid, args, _kwargs = fake.launches[0]
    assert grid == (2,)
    assert args[5] == 64  # out_row_stride
    assert args[6] == 1  # out_col_stride

    # Non-uniform leading strides must raise ValueError instead of corrupting padding.
    bad_3d = torch.zeros((2, 4, 64), dtype=torch.bfloat16)[:, :2, :32]
    with pytest.raises(ValueError, match="uniform row stride"):
        ple_mod.lookup(ptrs, torch.zeros((2, 2), dtype=torch.int64), bad_3d, 0, 16, 16)
