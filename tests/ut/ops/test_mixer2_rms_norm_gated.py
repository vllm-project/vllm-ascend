# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Tests for Ascend fused Mamba-2 / EKA-1 grouped gated RMSNorm."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.ops import layernorm as ascend_ln
from vllm_ascend.ops.triton import layernorm_gated


def _reference_mixer2_rms_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    group_size: int,
    eps: float,
) -> torch.Tensor:
    input_dtype = x.dtype
    xf = x.float() * torch.nn.functional.silu(gate.float())
    *prefix, hidden = xf.shape
    ngroups = hidden // group_size
    xg = xf.view(*prefix, ngroups, group_size)
    var = xg.pow(2).mean(dim=-1, keepdim=True)
    y = (xg * torch.rsqrt(var + eps)).view(*prefix, hidden)
    return (y * weight.float()).to(input_dtype)


class _FakeNpuTensor:
    def __init__(self, element_size_bytes: int = 2) -> None:
        self.device = types.SimpleNamespace(type="npu")
        self._element_size = element_size_bytes

    def element_size(self) -> int:
        return self._element_size


def _make_mixer_stub(
    *,
    use_rms_norm: bool = True,
    n_groups: int = 8,
    tp_size: int = 1,
    group_size: int = 512,
    eps: float = 1e-5,
):
    stub = types.SimpleNamespace(
        use_rms_norm=use_rms_norm,
        n_groups=n_groups,
        tp_size=tp_size,
        group_size=group_size,
        variance_epsilon=eps,
        weight=torch.ones(group_size * (n_groups // max(1, tp_size) if n_groups % tp_size == 0 else 1)),
        forward_native=MagicMock(return_value="native_out"),
    )
    return stub


@pytest.mark.parametrize(
    ("n_groups", "tp_size", "group_size"),
    [
        (1, 1, 4096),
        (1, 1, 8192),
        (8, 1, 512),
        (8, 2, 512),
        (8, 4, 512),
        (8, 8, 512),
    ],
)
def test_mixer2_forward_oot_dispatches_to_layer_norm_fn(n_groups, tp_size, group_size):
    stub = _make_mixer_stub(n_groups=n_groups, tp_size=tp_size, group_size=group_size)
    x = _FakeNpuTensor(element_size_bytes=2)
    gate = _FakeNpuTensor(element_size_bytes=2)
    sentinel = object()

    with patch.object(ascend_ln.LayerNormFn, "apply", return_value=sentinel) as apply_mock:
        out = ascend_ln._mixer2_rms_norm_gated_forward_oot(stub, x, gate)

    assert out is sentinel
    stub.forward_native.assert_not_called()
    assert apply_mock.call_args.args == (
        x,
        stub.weight,
        None,
        gate,
        stub.variance_epsilon,
        group_size,
        False,
        True,
        "swish",
        None,
    )


@pytest.mark.parametrize(
    ("kwargs", "x_device_type", "elem_bytes"),
    [
        ({"use_rms_norm": False, "n_groups": 8, "tp_size": 1, "group_size": 512}, "npu", 2),
        ({"use_rms_norm": True, "n_groups": 1, "tp_size": 2, "group_size": 4096}, "npu", 2),
        ({"use_rms_norm": True, "n_groups": 8, "tp_size": 3, "group_size": 512}, "npu", 2),
        ({"use_rms_norm": True, "n_groups": 8, "tp_size": 1, "group_size": 512}, "cpu", 2),
        ({"use_rms_norm": True, "n_groups": 1, "tp_size": 1, "group_size": 16384}, "npu", 2),
        ({"use_rms_norm": True, "n_groups": 1, "tp_size": 1, "group_size": 65536}, "npu", 2),
    ],
)
def test_mixer2_forward_oot_falls_back_to_native(kwargs, x_device_type, elem_bytes):
    stub = _make_mixer_stub(**kwargs)
    x = _FakeNpuTensor(element_size_bytes=elem_bytes)
    x.device = types.SimpleNamespace(type=x_device_type)
    gate = _FakeNpuTensor(element_size_bytes=elem_bytes)

    with patch.object(ascend_ln.LayerNormFn, "apply") as apply_mock:
        out = ascend_ln._mixer2_rms_norm_gated_forward_oot(stub, x, gate)

    assert out == "native_out"
    apply_mock.assert_not_called()
    stub.forward_native.assert_called_once_with(x, gate)


def test_layer_norm_fwd_npu_empty_input_skips_kernel():
    x = torch.empty((0, 4096), dtype=torch.bfloat16)
    z = torch.empty((0, 4096), dtype=torch.bfloat16)
    w = torch.ones((4096,), dtype=torch.bfloat16)
    with patch.object(layernorm_gated, "_layer_norm_fwd_1pass_kernel_npu") as kernel_mock:
        out, mean, rstd = layernorm_gated.layer_norm_fwd_npu(
            x,
            w,
            None,
            1e-5,
            z=z,
            group_size=512,
            norm_before_gate=False,
            is_rms_norm=True,
            activation="swish",
        )
    kernel_mock.__getitem__.assert_not_called()
    assert out.shape == (0, 4096)
    assert mean is None
    assert rstd.shape == (0,)


@pytest.mark.parametrize(
    ("group_size", "expected_block_m", "expected_block_n"),
    [
        (64, 64, 64),
        (128, 32, 128),
        (512, 8, 512),
        (4096, 1, 4096),
        (8192, 1, 8192),
    ],
)
def test_layer_norm_fwd_npu_ub_bounded_block_m(group_size, expected_block_m, expected_block_n):
    x = torch.zeros((4, group_size), dtype=torch.bfloat16)
    w = torch.ones((group_size,), dtype=torch.bfloat16)
    captured = {}

    def fake_launch(*args, **kwargs):
        captured.update(kwargs)

    fake_kernel = MagicMock()
    fake_kernel.__getitem__.return_value = fake_launch
    with patch.object(layernorm_gated, "_layer_norm_fwd_1pass_kernel_npu", fake_kernel):
        layernorm_gated.layer_norm_fwd_npu(
            x,
            w,
            None,
            1e-5,
            group_size=group_size,
            norm_before_gate=False,
            is_rms_norm=True,
            activation="swish",
        )

    assert captured["BLOCK_M"] == expected_block_m
    assert captured["BLOCK_N"] == expected_block_n


def test_get_ascend_eka_mixer2_cls_handles_present_and_absent():
    class _DummyEkaNorm:
        pass

    fn = ascend_ln.get_ascend_eka_mixer2_rms_norm_gated_cls

    def _clear_cache():
        if hasattr(fn, "_cached_cls"):
            delattr(fn, "_cached_cls")

    fake_mod = types.ModuleType("vllm.model_executor.models.eka_v1")
    fake_mod.EkaMixer2RMSNormGated = _DummyEkaNorm
    try:
        _clear_cache()
        with patch.dict(sys.modules, {"vllm.model_executor.models.eka_v1": fake_mod}):
            cls = fn()
            assert cls is not None
            assert issubclass(cls, _DummyEkaNorm)
            assert hasattr(cls, "forward_oot")

        _clear_cache()
        with patch.dict(sys.modules, {"vllm.model_executor.models.eka_v1": None}):
            assert fn() is None
    finally:
        _clear_cache()


def test_register_ascend_customop_preserves_mixer2_custom_op_name():
    from vllm.model_executor.custom_op import CustomOp

    from vllm_ascend import utils as ascend_utils

    class _DummyMixer(CustomOp):
        pass

    _DummyMixer.name = "mixer2_gated_rms_norm"

    def _fake_register_oot(*, _decorated_op_cls, name):
        _decorated_op_cls.name = name
        return _decorated_op_cls

    with patch.object(CustomOp, "register_oot", side_effect=_fake_register_oot):
        registered_cls = ascend_utils._register_oot_op("Mixer2RMSNormGated", _DummyMixer)
    assert registered_cls.name == "mixer2_gated_rms_norm"


def _has_npu() -> bool:
    if not hasattr(torch, "npu"):
        from importlib import import_module
        from importlib.util import find_spec

        if find_spec("torch_npu") is None:
            return False
        import_module("torch_npu")
    return hasattr(torch, "npu") and torch.npu.is_available()


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize(
    ("M", "N", "group_size", "dtype"),
    [
        (32, 4096, 512, torch.bfloat16),  # EKA-1 (n_groups=8)
        (17, 4096, 512, torch.float16),   # non-aligned rows
        (32, 4096, 4096, torch.bfloat16), # Mamba-2 single-group
        (8, 2048, 256, torch.bfloat16),   # TP=2 sharded EKA-1 (4 local groups)
        (0, 4096, 512, torch.bfloat16),   # empty input boundary
    ],
)
def test_layer_norm_fwd_npu_mamba2_parity_and_npugraph(M, N, group_size, dtype):
    dev = torch.device("npu:0")
    torch.manual_seed(123)
    x = torch.randn((M, N), device=dev, dtype=dtype)
    z = torch.randn((M, N), device=dev, dtype=dtype)
    w = torch.randn((N,), device=dev, dtype=dtype)

    out, _, _ = layernorm_gated.layer_norm_fwd_npu(
        x,
        w,
        None,
        1e-5,
        z=z,
        group_size=group_size,
        norm_before_gate=False,
        is_rms_norm=True,
        activation="swish",
    )
    torch.npu.synchronize()
    if M == 0:
        assert out.shape == (0, N)
        return

    ref = _reference_mixer2_rms_norm_gated(x.cpu(), z.cpu(), w.cpu(), group_size=group_size, eps=1e-5)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert (out.cpu().float() - ref.float()).abs().max().item() < tol

    # Capture NPUGraph and replay twice with mutated inputs
    x_buf = x.clone()
    z_buf = z.clone()
    y_buf = torch.empty_like(x_buf)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        layernorm_gated.layer_norm_fwd_npu(
            x_buf,
            w,
            None,
            1e-5,
            z=z_buf,
            out=y_buf,
            group_size=group_size,
            norm_before_gate=False,
            is_rms_norm=True,
            activation="swish",
        )
    torch.npu.synchronize()
    for seed in (7, 19):
        torch.manual_seed(seed)
        x_new = torch.randn((M, N), device=dev, dtype=dtype)
        z_new = torch.randn((M, N), device=dev, dtype=dtype)
        x_buf.copy_(x_new)
        z_buf.copy_(z_new)
        g.replay()
        torch.npu.synchronize()
        ref_new = _reference_mixer2_rms_norm_gated(
            x_new.cpu(), z_new.cpu(), w.cpu(), group_size=group_size, eps=1e-5
        )
        assert (y_buf.cpu().float() - ref_new.float()).abs().max().item() < tol
