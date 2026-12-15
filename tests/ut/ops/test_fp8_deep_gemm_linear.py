# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Unit tests for the opt-in DeepGEMM FP8 linear kernel.

Everything runs on ``meta`` tensors or plain CPU tensors with the DeepGEMM
module mocked, so these tests need no NPU. They pin the contract the kernel
relies on: the opt-in gate, the kernel-table key, the UE8M0 property of the
scales, the one-time weight-scale pack, and that nothing is registered when
the kernel is disabled.
"""

import importlib
import inspect
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_ascend.ops.fp8_deep_gemm_linear as mod

from vllm.config import VllmConfig, set_current_vllm_config

from vllm.platforms.interface import PlatformEnum

@pytest.fixture
def vllm_config():
    """The base class builds a QuantFP8, which reads the current vLLM config."""
    with set_current_vllm_config(VllmConfig()) as config:
        yield config


@pytest.fixture
def deep_gemm(monkeypatch):
    """A stand-in ``deep_gemm`` module whose pack helper records its inputs."""
    pack = Mock(side_effect=lambda sf, *a, **k: sf.to(torch.int16))
    gemm = Mock()
    module = ModuleType("deep_gemm")
    module.transform_sf_into_required_layout = pack
    module.fp8_gemm_nt = gemm
    monkeypatch.setitem(sys.modules, "deep_gemm", module)
    mod._deep_gemm.cache_clear()
    yield SimpleNamespace(module=module, pack=pack, gemm=gemm)
    mod._deep_gemm.cache_clear()


@pytest.fixture
def linear_table(monkeypatch):
    """Isolate the real kernel table so registration never leaks across tests."""
    tables = importlib.import_module("vllm.model_executor.kernels.linear")
    saved = dict(tables._POSSIBLE_FP8_KERNELS)
    tables._POSSIBLE_FP8_KERNELS.clear()
    yield tables._POSSIBLE_FP8_KERNELS
    tables._POSSIBLE_FP8_KERNELS.clear()
    tables._POSSIBLE_FP8_KERNELS.update(saved)


def _config(**over):
    base = SimpleNamespace(
        out_dtype=torch.bfloat16,
        input_dtype=torch.bfloat16,
        weight_shape=(248320, 2048),
        activation_quant_key=SimpleNamespace(scale=SimpleNamespace(static=False, group_shape=mod.GroupShape(1, -1))),
        weight_quant_key=SimpleNamespace(scale=SimpleNamespace(static=True, group_shape=mod.GroupShape(-1, 1))),
    )
    for key, value in over.items():
        setattr(base, key, value)
    return base


# --------------------------------------------------------------------------
# opt-in gate
# --------------------------------------------------------------------------


@pytest.fixture
def ue8m0_hook(monkeypatch):
    """Pretend the installed vLLM carries the UE8M0 weight-scale hook (#73352)."""
    monkeypatch.setattr(mod, "_vllm_supports_ue8m0_scale", lambda: True)


@pytest.mark.parametrize(("enabled", "has_module", "expected"), [(False, True, False), (True, False, False), (True, True, True)])
def test_register_is_opt_in(monkeypatch, deep_gemm, linear_table, ue8m0_hook, enabled, has_module, expected):
    monkeypatch.setenv(mod.ENV_ENABLE, "1" if enabled else "0")
    if not has_module:
        deep_gemm.pack.side_effect = ImportError("no deep_gemm")
        monkeypatch.setattr(mod, "_deep_gemm", Mock(return_value=None))

    mod.register_fp8_deep_gemm_linear()

    registered = [k for k in linear_table.get(PlatformEnum.OOT, []) if k is mod.AscendDeepGemmFp8LinearKernel]
    assert bool(registered) is expected


def test_disabled_kernel_reports_why(monkeypatch, deep_gemm):
    monkeypatch.setenv(mod.ENV_ENABLE, "0")
    monkeypatch.setattr(mod.current_platform, "_enum", PlatformEnum.OOT)

    ok, reason = mod.AscendDeepGemmFp8LinearKernel.is_supported()

    assert not ok and mod.ENV_ENABLE in reason


def test_missing_ue8m0_contract_rejected(monkeypatch, deep_gemm):
    monkeypatch.setenv(mod.ENV_ENABLE, "1")
    monkeypatch.setattr(mod.current_platform, "_enum", PlatformEnum.OOT)
    monkeypatch.setattr(mod, "_vllm_supports_ue8m0_scale", lambda: False)

    ok, reason = mod.AscendDeepGemmFp8LinearKernel.is_supported()

    assert not ok and "73352" in reason


def test_supported_when_enabled_and_capable(monkeypatch, deep_gemm):
    monkeypatch.setenv(mod.ENV_ENABLE, "1")
    monkeypatch.setattr(mod.current_platform, "_enum", PlatformEnum.OOT)
    monkeypatch.setattr(mod, "_vllm_supports_ue8m0_scale", lambda: True)

    ok, reason = mod.AscendDeepGemmFp8LinearKernel.is_supported()

    assert ok and reason is None


def test_other_platform_is_rejected(monkeypatch, deep_gemm):
    monkeypatch.setenv(mod.ENV_ENABLE, "1")
    monkeypatch.setattr(mod.current_platform, "_enum", PlatformEnum.CUDA)

    ok, reason = mod.AscendDeepGemmFp8LinearKernel.is_supported()

    assert not ok and "Ascend NPU" in reason


# --------------------------------------------------------------------------
# can_implement: only the per-token x per-channel recipe
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("over", "expected"),
    [
        ({}, True),
        ({"out_dtype": torch.float16}, False),
        ({"input_dtype": torch.float32}, False),
        ({"weight_shape": (248320, 2047)}, False),
        ({"activation_quant_key": SimpleNamespace(scale=SimpleNamespace(static=False, group_shape=mod.GroupShape(1, 128)))}, False),
        ({"weight_quant_key": SimpleNamespace(scale=SimpleNamespace(static=True, group_shape=mod.GroupShape(128, 128)))}, False),
    ],
)
def test_can_implement(deep_gemm, over, expected):
    ok, _ = mod.AscendDeepGemmFp8LinearKernel.can_implement(_config(**over))

    assert ok is expected


def test_batch_invariant_rejected(monkeypatch, deep_gemm):
    monkeypatch.setattr(mod, "_batch_invariant_enabled", lambda: True)

    ok, reason = mod.AscendDeepGemmFp8LinearKernel.can_implement(_config())

    assert not ok and "VLLM_BATCH_INVARIANT" in reason


# --------------------------------------------------------------------------
# UE8M0 scales
# --------------------------------------------------------------------------


def _is_power_of_two(t):
    return bool(torch.all((t.view(torch.int32) & 0x7FFFFF) == 0))


def test_scale_is_power_of_two_and_covers_amax():
    amax = torch.tensor([[1e-6], [0.3828], [183.5], [448.0]])

    scale = mod._ue8m0_scale(amax)

    assert _is_power_of_two(scale)
    assert torch.all(scale * 448.0 >= amax), "scale must never clip amax"


def test_scale_divides_by_scalar_not_a_device_tensor():
    """ACL graph capture rejects host-to-device copies; a Python scalar avoids one."""
    src = inspect.getsource(mod._ue8m0_scale)

    assert "torch.tensor(" not in src


def test_quantized_activation_is_in_fp8_range():
    x = torch.randn(7, 2048, dtype=torch.bfloat16) * 3.7

    q, scale = mod._quantize_activation(x)

    assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
    assert scale.shape == (7, 2048 // mod._GRAN_K) and scale.dtype == torch.float32
    assert torch.all(scale[:, 0:1] == scale), "per-token scale is replicated over K/32 blocks"
    # E4M3 carries 3 mantissa bits: rounding error is relative to the value
    # (~2**-4), not an absolute fraction of the row scale.
    dequant = q.float() * scale[:, 0:1]
    rel_err = (dequant - x.float()).abs() / x.float().abs().clamp_min(1e-3)
    assert rel_err.max() < 0.07, rel_err.max()
    # and the row's largest value lands inside the fp8 range, not clipped
    assert torch.all(x.float().abs().amax(dim=1) <= 448.0 * scale[:, 0])


# --------------------------------------------------------------------------
# weights: pack once, lay out as [N, K]
# --------------------------------------------------------------------------


def _kernel(deep_gemm, names=("weight", "weight_scale", "input_scale", "input_scale_ub")):
    with set_current_vllm_config(VllmConfig()):
        return mod.AscendDeepGemmFp8LinearKernel(_config(), names)


def test_weight_scale_is_packed_once_at_load(deep_gemm, vllm_config, ue8m0_hook, monkeypatch):
    monkeypatch.setenv(mod.ENV_ENABLE, "1")
    monkeypatch.setattr(mod.current_platform, "_enum", PlatformEnum.OOT)

    # The online method stores [K, N] fp8 plus a [N, 1] fp32 power-of-two scale.
    n, k = 64, 128
    weight = torch.zeros(k, n, dtype=torch.float8_e4m3fn)
    scale = mod._ue8m0_scale(torch.rand(n, 1) * 448.0)
    layer = SimpleNamespace(weight=weight, weight_scale=scale, input_scale=None)

    _kernel(deep_gemm).process_weights_after_loading(layer)

    assert layer.weight.shape == (n, k) and layer.weight.is_contiguous()
    assert deep_gemm.pack.call_count == 1
    packed_arg = deep_gemm.pack.call_args.args[0]
    assert packed_arg.shape == (n, k // mod._GRAN_K) and _is_power_of_two(packed_arg)
    assert deep_gemm.pack.call_args.args[1:4] == (n, k, (1, 1, mod._GRAN_K))


def test_weight_scale_is_not_repacked_in_apply(deep_gemm, vllm_config, ue8m0_hook, monkeypatch):
    monkeypatch.setenv(mod.ENV_ENABLE, "1")
    monkeypatch.setattr(mod.current_platform, "_enum", PlatformEnum.OOT)

    n, k = 64, 128
    layer = SimpleNamespace(
        weight=torch.zeros(n, k, dtype=torch.float8_e4m3fn),
        weight_scale=torch.zeros(n, k // mod._GRAN_K, dtype=torch.int16),
    )
    kernel = _kernel(deep_gemm)
    op = Mock(return_value=torch.empty(2, n))
    monkey = pytest.MonkeyPatch()
    monkey.setattr(torch.ops.vllm_ascend, mod._OP_NAME, op, raising=False)
    try:
        out = kernel.apply_weights(layer, torch.zeros(2, k, dtype=torch.bfloat16))
    finally:
        monkey.undo()

    assert out.shape == (2, n)
    op.assert_called_once()
    deep_gemm.pack.assert_not_called()
    x_arg, w_arg, s_arg, dtype_arg = op.call_args.args
    assert w_arg is layer.weight and s_arg is layer.weight_scale
    assert dtype_arg is torch.bfloat16


# --------------------------------------------------------------------------
# fake impl: the shape contract dynamo relies on
# --------------------------------------------------------------------------


def test_fake_impl_reports_output_shape():
    x = torch.empty(4, 2048, dtype=torch.bfloat16, device="meta")
    weight = torch.empty(248320, 2048, dtype=torch.float8_e4m3fn, device="meta")
    scale = torch.empty(248320, 64, dtype=torch.int16, device="meta")

    out = mod._fp8_linear_fake(x, weight, scale, torch.bfloat16)

    assert out.shape == (4, 248320) and out.dtype == torch.bfloat16


def test_kernel_declares_ue8m0_weight_scale():
    assert mod.AscendDeepGemmFp8LinearKernel.wants_ue8m0_weight_scale is True
