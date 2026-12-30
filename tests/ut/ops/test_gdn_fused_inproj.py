# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for fusing non-packed Qwen3.5 GDN qkvz/ba projections."""

from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

import vllm_ascend.attention.gdn as gdn
from vllm_ascend.attention.gdn import _mark_gdn_fused_in_proj_skip_nz
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import supports_gdn_prepare


class _UnquantizedMethod(UnquantizedLinearMethod):
    pass


class _FakeLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, *, method=None, bias: bool = False, lora: bool = False):
        super().__init__()
        self.weight = nn.Parameter(weight.clone())
        self.quant_method = method if method is not None else _UnquantizedMethod()
        self.bias = nn.Parameter(torch.zeros(weight.shape[0])) if bias else None
        if lora:
            self.base_layer = nn.Module()


def _make_attn(
    *,
    qkvz_rows: int = 8192,
    ba_rows: int = 32,
    hidden: int = 2048,
    dtype: torch.dtype = torch.bfloat16,
    **overrides,
) -> nn.Module:
    attn = nn.Module()
    attn.gqa_interleaved_layout = False
    attn.use_packed_gdn = False
    attn.disable_tp_for_ba_proj = False
    attn.tp_size = 1
    attn.key_dim = 4096
    attn.value_dim = 4096
    attn.num_v_heads = ba_rows // 2
    attn.head_v_dim = 128
    attn.vllm_config = SimpleNamespace(lora_config=None)
    attn.in_proj_qkvz = _FakeLinear(torch.randn(qkvz_rows, hidden, dtype=dtype))
    attn.in_proj_ba = _FakeLinear(torch.randn(ba_rows, hidden, dtype=dtype))
    # Bind the patched hook explicitly: CPU UTs do not import the worker patch
    # module that installs it on QwenGatedDeltaNetAttention at runtime.
    attn.process_weights_after_loading = MethodType(
        gdn.AscendGatedDeltaNetAttention.process_weights_after_loading, attn
    )
    for key, value in overrides.items():
        setattr(attn, key, value)
    return attn


@pytest.fixture(autouse=True)
def _isolate_runtime(monkeypatch):
    import vllm.model_executor.offloader.base as offloader_base

    monkeypatch.setattr(gdn, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(offloader_base, "get_offloader", lambda: offloader_base.NoopOffloader())


def test_fuse_non_packed_qkvz_ba_weights():
    attn = _make_attn()
    qkvz_before = attn.in_proj_qkvz.weight.detach().clone()
    ba_before = attn.in_proj_ba.weight.detach().clone()

    _mark_gdn_fused_in_proj_skip_nz(attn)
    assert attn.in_proj_qkvz.skip_weight_nz_conversion is True
    assert attn.in_proj_ba.skip_weight_nz_conversion is True
    attn.process_weights_after_loading()

    fused = attn._gdn_fused_in_proj_weight
    assert fused.shape == (8224, 2048)
    assert fused.dtype == torch.bfloat16
    assert fused.is_contiguous()
    assert attn._gdn_fused_in_proj_split == 8192
    assert torch.equal(attn.in_proj_qkvz.weight, qkvz_before)
    assert torch.equal(attn.in_proj_ba.weight, ba_before)
    assert attn.in_proj_qkvz.weight.data_ptr() == fused.data_ptr()
    assert attn.in_proj_ba.weight.data_ptr() == fused.data_ptr() + 8192 * fused.stride(0) * fused.element_size()
    assert attn.in_proj_qkvz.skip_weight_nz_conversion is True
    assert attn.in_proj_ba.skip_weight_nz_conversion is True
    assert set(attn.state_dict()) == {"in_proj_qkvz.weight", "in_proj_ba.weight"}


def test_fused_projection_matches_two_gemms_and_gdn_prepare():
    attn = _make_attn()
    qkvz_before = attn.in_proj_qkvz.weight.detach().clone()
    ba_before = attn.in_proj_ba.weight.detach().clone()
    attn.process_weights_after_loading()

    x = torch.randn(7, 2048, dtype=torch.bfloat16)
    projected = torch.nn.functional.linear(x, attn._gdn_fused_in_proj_weight, None)
    mixed_qkvz = projected[:, : attn._gdn_fused_in_proj_split]
    ba = projected[:, attn._gdn_fused_in_proj_split :]

    assert torch.allclose(mixed_qkvz, torch.nn.functional.linear(x, qkvz_before), atol=5e-2, rtol=2e-2)
    assert torch.allclose(ba, torch.nn.functional.linear(x, ba_before), atol=5e-2, rtol=2e-2)
    # qkvz width splits into 6144 QKV + 2048 Z (16 v heads x 128 head dim).
    assert supports_gdn_prepare(mixed_qkvz, ba, 8192 - 16 * 128, 16, 128)
    assert mixed_qkvz.stride(0) == 8224 and ba.stride(0) == 8224


def test_upstream_unquantized_linear_method_is_eligible():
    """Real MergedColumnParallelLinear carries the upstream base method."""
    attn = _make_attn(
        in_proj_qkvz=_FakeLinear(torch.randn(8192, 2048, dtype=torch.bfloat16), method=UnquantizedLinearMethod()),
        in_proj_ba=_FakeLinear(torch.randn(32, 2048, dtype=torch.bfloat16), method=UnquantizedLinearMethod()),
    )
    attn.process_weights_after_loading()
    assert attn._gdn_fused_in_proj_weight.shape == (8224, 2048)


@pytest.mark.parametrize(
    "overrides",
    [
        {"gqa_interleaved_layout": True},
        {"use_packed_gdn": True},
        {"disable_tp_for_ba_proj": True},
        {"vllm_config": SimpleNamespace(lora_config=object())},
        {"in_proj_qkvz": _FakeLinear(torch.randn(8192, 2048, dtype=torch.bfloat16), bias=True)},
        {"in_proj_ba": _FakeLinear(torch.randn(32, 2048, dtype=torch.bfloat16), lora=True)},
        {"in_proj_qkvz": _FakeLinear(torch.randn(8192, 2048, dtype=torch.float16))},
    ],
)
def test_ineligible_paths_keep_two_projections(overrides):
    attn = _make_attn(**overrides)
    _mark_gdn_fused_in_proj_skip_nz(attn)
    assert not getattr(attn.in_proj_qkvz, "skip_weight_nz_conversion", False)
    assert not getattr(attn.in_proj_ba, "skip_weight_nz_conversion", False)
    attn.process_weights_after_loading()
    assert not hasattr(attn, "_gdn_fused_in_proj_weight")


def test_nz_weight_skips_fusion(monkeypatch):
    """If NZ conversion already happened, fall back to the two-GEMM path."""
    attn = _make_attn()
    # Simulate the is_internal_npu_format rejection on NPU weights.
    monkeypatch.setattr(gdn, "_gdn_weight_is_nd_contiguous_bf16", lambda w: False)
    attn.process_weights_after_loading()
    assert not hasattr(attn, "_gdn_fused_in_proj_weight")


def test_reload_refreshes_fused_storage(monkeypatch):
    attn = _make_attn()
    attn.process_weights_after_loading()
    fused = attn._gdn_fused_in_proj_weight
    assert attn.in_proj_qkvz.weight.data_ptr() == fused.data_ptr()

    # Simulate a reload that rebinds the registered parameters to new buffers.
    new_qkvz = torch.full((8192, 2048), 0.25, dtype=torch.bfloat16)
    new_ba = torch.full((32, 2048), 0.75, dtype=torch.bfloat16)
    attn.in_proj_qkvz.weight.data = new_qkvz
    attn.in_proj_ba.weight.data = new_ba
    attn.process_weights_after_loading()

    assert attn._gdn_fused_in_proj_weight is fused
    assert torch.equal(fused[:8192], new_qkvz)
    assert torch.equal(fused[8192:], new_ba)
    assert attn.in_proj_qkvz.weight.data_ptr() == fused.data_ptr()
