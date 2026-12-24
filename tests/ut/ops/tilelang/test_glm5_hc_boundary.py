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
        (1, True),
        (5, True),
        (6, True),
        (360, True),
        (512, True),
        (513, False),
        (4097, False),
    ],
)
def test_mhc_tilelang_row_selection(rows, fused):
    assert hc.prefers_tilelang_boundary(rows) is fused


@pytest.mark.parametrize(
    ("rows", "parts", "square_chunk"),
    [
        (1, 32, 512),
        (5, 32, 512),
        (6, 32, 512),
        (32, 32, 512),
        (33, 32, 320),
        (49, 32, 256),
        (65, 32, 192),
        (80, 32, 192),
        (81, 32, 128),
        (113, 32, 128),
        (128, 32, 128),
        (129, 32, 64),
        (256, 32, 64),
        (257, 16, 64),
        (360, 16, 64),
        (385, 16, 64),
        (512, 16, 64),
    ],
)
def test_mhc_projection_workspace_matches_warmup(monkeypatch, rows, parts, square_chunk):
    kernel = Mock(wraps=hc._BoundaryKernel())
    monkeypatch.setattr(hc, "_device_kernel", lambda device: kernel)
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    hc.register_boundary_warmup(20, 1e-5, 1e-6, 1e-5, keep_norm_for_quant=True)
    warmed = {key for call in kernel.register_warmup.call_args_list for key in kernel.get_warmup_keys(*call.args)}

    monkeypatch.setattr(torch.npu, "current_device", lambda: None)
    monkeypatch.setattr(hc, "supports_boundary", lambda *args: True)
    project, finish = Mock(), Mock()
    kernel.side_effect = [project, finish]
    with torch.device("meta"):
        x = torch.empty(rows, 4096, dtype=torch.bfloat16)
        residual = torch.empty(rows, 4, 4096, dtype=torch.bfloat16)
        post = torch.empty(rows, 4, 1)
        comb = torch.empty(rows, 4, 4)
        weight = torch.empty(24, 16384)
        scale = torch.empty(3)
        base = torch.empty(24)
        gamma = torch.empty(4096, dtype=torch.bfloat16)
    hc._hc_boundary(x, residual, post, comb, weight, scale, base, gamma, 20, 1e-5, 1e-6, 1e-5, apply_norm=False)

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
    x = torch.empty(rows, 4096, dtype=torch.bfloat16, device="meta")
    residual = torch.empty(rows, 4, 4096, dtype=x.dtype, device=x.device)
    post = torch.empty(rows, 4, 1, device=x.device)
    comb = torch.empty(rows, 4, 4, device=x.device)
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
    x = torch.empty(0, 4096, dtype=torch.bfloat16)
    residual = torch.empty(0, 4, 4096, dtype=torch.bfloat16)
    post = torch.empty(0, 4, 1)
    comb = torch.empty(0, 4, 4)
    outputs = hc._hc_boundary(x, residual, post, comb, None, None, None, None, 20, 1e-5, 1e-6, 1e-5)
    for actual, expected in zip(outputs, (residual, post, comb, x), strict=True):
        assert actual.shape == expected.shape and actual.dtype == expected.dtype


@pytest.fixture
def hc_runtime(monkeypatch):
    monkeypatch.setattr(tilelang, "HAS_TILELANG", True)
    monkeypatch.setattr(tilelang, "find_spec", lambda name: object())
    monkeypatch.setattr(hc.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(tilelang, "get_current_hardware_profile", lambda: Mock(supports=Mock(return_value=True)))
    return SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_sequence_parallel_moe=False),
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
        kv_transfer_config=None,
        lora_config=None,
        cache_config=None,
        quant_config=object(),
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
        (tilelang, "get_current_hardware_profile", lambda: Mock(supports=Mock(return_value=False))),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            assert not hc.can_use_tilelang_hc(hc_runtime, 4, 4096, 20)
