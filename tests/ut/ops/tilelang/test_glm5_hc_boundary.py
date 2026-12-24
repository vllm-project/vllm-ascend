# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops import tilelang
from vllm_ascend.ops.tilelang import glm5_hc_boundary as hc


@pytest.mark.parametrize(
    ("rows", "fused"),
    [
        (0, False),
        *((rows, True) for rows in (1, 5, 6, 360, 512)),
        (513, False),
        (4097, False),
    ],
)
def test_mhc_tilelang_row_selection(rows, fused):
    assert hc.prefers_tilelang_boundary(rows) is fused


def _hc_inputs(rows, device="meta"):
    with torch.device(device):
        x = torch.empty(rows, 4096, dtype=torch.bfloat16)
        residual = torch.empty(rows, 4, 4096, dtype=x.dtype)
        post = torch.empty(rows, 4, 1)
        comb = torch.empty(rows, 4, 4)
    return x, residual, post, comb


@pytest.mark.parametrize(
    ("rows", "parts", "square_chunk"),
    [
        *((rows, 32, 512) for rows in (1, 5, 6, 32)),
        (33, 32, 320),
        (49, 32, 256),
        *((rows, 32, 192) for rows in (65, 80)),
        *((rows, 32, 128) for rows in (81, 113, 128)),
        *((rows, 32, 64) for rows in (129, 256)),
        *((rows, 16, 64) for rows in (257, 360, 385, 512)),
    ],
)
def test_mhc_projection_workspace_matches_warmup(monkeypatch, rows, parts, square_chunk):
    project, finish = Mock(), Mock()
    kernel = Mock(wraps=hc._BoundaryKernel(), side_effect=[project, finish])
    monkeypatch.setattr(hc, "_device_kernel", lambda device: kernel)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    hc.register_boundary_warmup(20, 1e-5, 1e-6, 1e-5, keep_norm_for_quant=True)
    warmed = {key for call in kernel.register_warmup.call_args_list for key in kernel.get_warmup_keys(*call.args)}

    monkeypatch.setattr(torch.npu, "current_device", lambda: None)
    monkeypatch.setattr(hc, "supports_boundary", lambda *args: True)
    inputs = _hc_inputs(rows)
    with torch.device("meta"):
        weight = torch.empty(24, 16384)
        scale = torch.empty(3)
        base = torch.empty(24)
        gamma = torch.empty(4096, dtype=torch.bfloat16)
    hc._hc_boundary(*inputs, weight, scale, base, gamma, 20, 1e-5, 1e-6, 1e-5, apply_norm=False)

    partial = project.call_args.args[-1]
    assert partial is finish.call_args.args[1]
    assert partial.shape == (rows, parts, 32) and partial.dtype == torch.float32
    project_key, finish_key = (call.args[0] for call in kernel.call_args_list)
    assert {project_key, finish_key} <= warmed
    assert (project_key.stage, finish_key.stage) == ("project", "finish")
    assert project_key.args == (4096, parts, 32, square_chunk)
    assert finish_key.args[:3] == (4096, parts, 32)
    assert finish_key.args[-1] is False


@pytest.mark.parametrize("rows", [513, 4097])
def test_mhc_quantized_boundary_preserves_native_input(monkeypatch, rows):
    x, residual, post, comb = _hc_inputs(rows)
    monkeypatch.setattr(hc, "supports_boundary", lambda *args: True)
    native_post = Mock(return_value=residual.unsqueeze(0))
    native_pre = Mock(return_value=(x, post.squeeze(-1), comb))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post", native_post, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_pre_v2", native_pre, raising=False)
    kernel = Mock()
    monkeypatch.setattr(hc, "_device_kernel", kernel)

    updated, new_post, new_comb, y = hc._hc_boundary(
        x, residual, post, comb, None, None, None, None, 20, 1e-5, 1e-6, 1e-5, apply_norm=False
    )
    native_post.assert_called_once()
    native_pre.assert_called_once_with(updated, None, None, None, 4, 20, 1e-5, 1e-6)
    kernel.assert_not_called()
    assert new_post.shape == post.shape and new_comb is comb and y is x


def test_mhc_empty_shard_skips_both_backends():
    x, residual, post, comb = _hc_inputs(0, device="cpu")
    outputs = hc._hc_boundary(x, residual, post, comb, None, None, None, None, 20, 1e-5, 1e-6, 1e-5)
    torch.testing.assert_close(outputs, (residual, post, comb, x))


@pytest.fixture
def hc_runtime(monkeypatch):
    monkeypatch.setattr(tilelang, "HAS_TILELANG", True)
    monkeypatch.setattr(tilelang, "find_spec", lambda name: object())
    monkeypatch.setattr(hc.envs, "VLLM_BATCH_INVARIANT", False)
    profile = SimpleNamespace(supports=lambda capability: True)
    monkeypatch.setattr(tilelang, "get_current_hardware_profile", lambda: profile)
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
        kv_transfer_config=None,
    )


@pytest.mark.parametrize(
    ("pcp", "producer", "eligible"), [(1, True, True), (4, True, False), (8, False, True), (8, True, False)]
)
def test_mhc_tilelang_kv_transfer(hc_runtime, pcp, producer, eligible):
    hc_runtime.parallel_config.prefill_context_parallel_size = pcp
    hc_runtime.kv_transfer_config = SimpleNamespace(is_kv_producer=producer)
    assert hc.can_use_tilelang_hc(hc_runtime, 4, 4096, 20) is eligible


def test_mhc_tilelang_requirements(monkeypatch, hc_runtime):
    assert hc.can_use_tilelang_hc(hc_runtime, 4, 4096, 20)
    for shape in ((2, 4096, 20), (4, 2048, 20), (4, 4096, 10)):
        assert not hc.can_use_tilelang_hc(hc_runtime, *shape)
    for target, name, value in (
        (tilelang, "HAS_TILELANG", False),
        (tilelang, "find_spec", lambda name: None),
        (hc.envs, "VLLM_BATCH_INVARIANT", True),
        (hc_runtime.model_config, "dtype", torch.float16),
        (hc_runtime.kernel_config, "enable_jit_warmup", False),
        (tilelang.get_current_hardware_profile(), "supports", lambda capability: False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            assert not hc.can_use_tilelang_hc(hc_runtime, 4, 4096, 20)
