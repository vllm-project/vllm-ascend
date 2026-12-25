# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.models.deepseek_v41 import flashinfer_mla_3op as fi3op


@pytest.mark.parametrize(
    ("available", "cube_cores", "flashmla_avail", "deepgemm_wo", "expected"),
    [
        (False, 28, False, False, False),
        (True, 28, True, True, True),
        (True, 32, True, True, False),
        (True, 32, False, True, True),
        (True, 32, True, False, True),
    ],
)
def test_should_use_flashinfer_mla_3op_routing(
    monkeypatch, available, cube_cores, flashmla_avail, deepgemm_wo, expected
):
    monkeypatch.setattr(fi3op, "is_flashinfer_mla_3op_available", lambda: available)
    monkeypatch.setattr(fi3op, "get_npu_cube_core_num", lambda: cube_cores)
    assert (
        fi3op.should_use_flashinfer_mla_3op(
            flashmla_available=flashmla_avail,
            deepgemm_fused_wo_supported=deepgemm_wo,
        )
        is expected
    )


def test_prepare_qkv_weights_and_wo_scale():
    attn = SimpleNamespace(
        is_native_flashmla_draft=False,
        wq_a=SimpleNamespace(
            weight=torch.zeros((1280, 5120), dtype=torch.float8_e4m3fn),
            weight_scale=torch.full((1280 // 32, 5120 // 32), 2.0, dtype=torch.float32),
        ),
        wkv=SimpleNamespace(
            weight=torch.zeros((5120, 512), dtype=torch.float8_e4m3fn),
            weight_scale=torch.ones((512, 5120 // 32), dtype=torch.uint8),
        ),
        wq_b=SimpleNamespace(
            weight=torch.zeros((32768, 1280), dtype=torch.float8_e4m3fn),
            weight_scale=torch.ones((32768, 1280 // 64, 2), dtype=torch.uint8),
        ),
        q_norm=SimpleNamespace(weight=torch.ones(1280, dtype=torch.bfloat16), variance_epsilon=1e-6),
        kv_norm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16)),
    )
    fi3op.prepare_qkv_weights(attn)
    assert attn._fi3op_wqa.shape == (1280, 5120)
    assert attn._fi3op_sa.shape == (1280, 5120 // 64, 2)
    assert attn._fi3op_sa.dtype == torch.float8_e8m0fnu
    assert attn._fi3op_wkv.shape == (512, 5120)
    assert attn._fi3op_skv.shape == (512, 5120 // 64, 2)
    assert attn._fi3op_wqb.shape == (32768, 1280)
    assert attn._fi3op_sb.shape == (32768, 1280 // 64, 2)

    wo_layer = SimpleNamespace()
    fi3op.prepare_wo_scale(wo_layer, torch.ones((8, 1024, 4096 // 32), dtype=torch.uint8), 4096)
    assert wo_layer._fi3op_wo_scale.shape == (8192, 4096 // 32)
    assert wo_layer._fi3op_wo_scale.dtype == torch.float8_e8m0fnu


def test_cu_seqlens_q_step_cache_and_uniform_aclgraph_seeding(monkeypatch):
    swa = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4, 8, 12], dtype=torch.int64),
        max_query_len=4,
    )
    mla_kernels = SimpleNamespace(
        _metadata_cache_key=lambda t: (t.data_ptr(), t.shape),
        _INT_LIST_CACHE={},
    )
    monkeypatch.setattr(fi3op, "_is_stream_capturing", lambda: True)
    step_cache: dict = {}

    cu_q_first = fi3op._get_cu_seqlens_q(swa, tokens=12, num_reqs=3, step_cache=step_cache, mla_kernels=mla_kernels)
    cu_q_second = fi3op._get_cu_seqlens_q(swa, tokens=12, num_reqs=3, step_cache=step_cache, mla_kernels=mla_kernels)

    assert cu_q_first is cu_q_second
    assert cu_q_first.dtype == torch.int32
    ckey = mla_kernels._metadata_cache_key(cu_q_first)
    assert mla_kernels._INT_LIST_CACHE[ckey] == (cu_q_first, [0, 4, 8, 12])


def test_project_decode_qkv_and_project_wo_dispatch(monkeypatch):
    prolog_run = MagicMock(return_value=(torch.ones((2, 64, 512), dtype=torch.bfloat16), None, None))
    epilogue_run = MagicMock()

    root_mod: Any = ModuleType("flashinfer")
    catlass_mod: Any = ModuleType("flashinfer.catlass_dsl")
    models_mod: Any = ModuleType("flashinfer.catlass_dsl.models")
    dsv41_mod: Any = ModuleType("flashinfer.catlass_dsl.models.deepseek_v4_1")
    prolog_mod: Any = ModuleType("flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950")
    prolog_kernels_mod: Any = ModuleType("flashinfer.catlass_dsl.models.deepseek_v4_1.mla_prolog_950.kernels")
    prolog_kernels_mod.run = prolog_run
    prolog_mod.kernels = prolog_kernels_mod
    epilogue_mod: Any = ModuleType("flashinfer.catlass_dsl.models.deepseek_v4_1.mla_epilogue_950")
    epilogue_op_mod: Any = ModuleType("flashinfer.catlass_dsl.models.deepseek_v4_1.mla_epilogue_950.mla_epilogue_950")
    epilogue_op_mod.run = epilogue_run
    epilogue_mod.mla_epilogue_950 = epilogue_op_mod
    root_mod.catlass_dsl = catlass_mod
    catlass_mod.models = models_mod
    models_mod.deepseek_v4_1 = dsv41_mod
    dsv41_mod.mla_prolog_950 = prolog_mod
    dsv41_mod.mla_epilogue_950 = epilogue_mod

    monkeypatch.setattr(fi3op, "_patch_runtime_stream_id", lambda: None)
    monkeypatch.setattr(fi3op, "_get_step_cache", lambda: {})
    for mod in (
        root_mod,
        catlass_mod,
        models_mod,
        dsv41_mod,
        prolog_mod,
        prolog_kernels_mod,
        epilogue_mod,
        epilogue_op_mod,
    ):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    impl = SimpleNamespace(role=SimpleNamespace(is_index_source=False))
    attn = SimpleNamespace(
        _fi3op_wqa=torch.empty(1),
        _fi3op_sa=torch.empty(1),
        _fi3op_wkv=torch.empty(1),
        _fi3op_skv=torch.empty(1),
        _fi3op_wqb=torch.empty(1),
        _fi3op_sb=torch.empty(1),
        _fi3op_gamma_qr=torch.empty(1),
        _fi3op_gamma_kv=torch.empty(1),
        _fi3op_norm_eps=1e-6,
        indexer=SimpleNamespace(fused_prologue_qw=None),
        dsa_attn=SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=torch.zeros((2, 528), dtype=torch.uint8))),
    )
    swa = SimpleNamespace(
        is_runtime_idle_dp=False,
        flashmla_write_slots=torch.tensor([0, 1], dtype=torch.int32),
        flat_slot_mapping=None,
    )
    hidden = torch.zeros((2, 5120), dtype=torch.bfloat16)
    packed = (torch.zeros((2, 5120), dtype=torch.float8_e4m3fn), torch.zeros((2, 80), dtype=torch.int16))
    cos = torch.ones((2, 64), dtype=torch.float32)
    sin = torch.zeros((2, 64), dtype=torch.float32)

    q, qr = fi3op.project_decode_qkv(impl, attn, hidden, cos, sin, swa, packed_input=packed)
    assert q.shape == (2, 64, 512)
    assert qr is None
    prolog_run.assert_called_once()
    assert prolog_run.call_args.kwargs["skip_qr_bf16"] is True
    assert prolog_run.call_args.kwargs["return_qr_quant"] is False

    out = torch.empty((2, 5120), dtype=torch.bfloat16)
    projector = SimpleNamespace(
        wo_a=SimpleNamespace(weight=torch.empty(1), _fi3op_wo_scale=torch.empty(1)),
        wo_b=SimpleNamespace(weight=torch.empty(1), _fi3op_wo_scale=torch.empty(1)),
    )
    fi3op.project_wo(projector, q, cos, sin, out)
    epilogue_run.assert_called_once()
    assert epilogue_run.call_args.kwargs["out"] is out
