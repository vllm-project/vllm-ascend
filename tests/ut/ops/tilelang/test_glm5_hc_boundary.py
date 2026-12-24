# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops import tilelang
from vllm_ascend.ops.tilelang import glm5_hc_boundary as hc


@pytest.mark.parametrize(("rows", "fused"), [(0, False), (1, True), (512, True), (513, False)])
def test_mhc_tilelang_row_selection(rows, fused):
    assert hc.prefers_tilelang_boundary(rows) is fused


def _hc_inputs(rows):
    with torch.device("meta"):
        x = torch.empty(rows, 4096, dtype=torch.bfloat16)
        residual = torch.empty(rows, 4, 4096, dtype=x.dtype)
        return x, residual, torch.empty(rows, 4, 1), torch.empty(rows, 4, 4)


@pytest.mark.parametrize(
    ("rows", "parts", "square_chunk", "group"),
    [
        (1, 32, 512, 1),
        (33, 32, 320, 1),
        (49, 32, 256, 1),
        (65, 32, 192, 2),
        (81, 32, 128, 2),
        (129, 32, 64, 4),
        (384, 16, 64, 3),
        (385, 16, 64, 4),
    ],
)
def test_mhc_projection_workspace(monkeypatch, rows, parts, square_chunk, group):
    project, finish = Mock(), Mock()
    kernel = Mock(wraps=hc._BoundaryKernel(), side_effect=[project, finish])
    monkeypatch.setattr(hc, "_device_kernel", lambda device: kernel)
    monkeypatch.setattr(torch.npu, "current_device", lambda: None)
    monkeypatch.setattr(hc, "supports_boundary", lambda *args: True)
    with torch.device("meta"):
        params = (torch.empty(24, 16384), torch.empty(3), torch.empty(24), torch.empty(4096, dtype=torch.bfloat16))
    hc._hc_boundary(*_hc_inputs(rows), *params, 20, 1e-5, 1e-6, 1e-5, apply_norm=False)

    partial = project.call_args.args[-1]
    assert partial is finish.call_args.args[1]
    assert partial.shape == (rows, parts, 32) and partial.dtype == torch.float32
    project_key, finish_key = (call.args[0] for call in kernel.call_args_list)
    assert project_key == ("project", (4096, parts, 32, square_chunk))
    assert finish_key.args[-2:] == (group, False)


def test_mhc_quantized_boundary_preserves_native_input(monkeypatch):
    x, residual, post, comb = _hc_inputs(513)
    monkeypatch.setattr(hc, "supports_boundary", lambda *args: True)
    native_post = Mock(return_value=residual.unsqueeze(0))
    native_pre = Mock(return_value=(x, post.squeeze(-1), comb))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post", native_post, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_pre_v2", native_pre, raising=False)
    updated, new_post, new_comb, y = hc._hc_boundary(
        x, residual, post, comb, None, None, None, None, 20, 1e-5, 1e-6, 1e-5, apply_norm=False
    )
    native_post.assert_called_once()
    assert native_pre.call_args.args[0] is updated
    assert new_post.shape == post.shape and new_comb is comb and y is x


def test_mhc_empty_shard_skips_both_backends():
    x, residual, post, comb = _hc_inputs(0)
    outputs = hc._hc_boundary(x, residual, post, comb, None, None, None, None, 20, 1e-5, 1e-6, 1e-5)
    torch.testing.assert_close(outputs, (residual, post, comb, x))


def test_mhc_tilelang_requirements(monkeypatch):
    monkeypatch.setattr(tilelang, "HAS_TILELANG", True)
    monkeypatch.setattr(tilelang, "find_spec", lambda name: object())
    monkeypatch.setattr(hc.envs, "VLLM_BATCH_INVARIANT", False)
    profile = SimpleNamespace(supports=lambda capability: True)
    monkeypatch.setattr(tilelang, "get_current_hardware_profile", lambda: profile)
    config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1),
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
        kv_transfer_config=None,
    )
    assert hc.can_use_tilelang_hc(config, 4, 4096, 20)
    for shape in ((2, 4096, 20), (4, 2048, 20), (4, 4096, 10)):
        assert not hc.can_use_tilelang_hc(config, *shape)
    for target, name, value in (
        (tilelang, "HAS_TILELANG", False),
        (tilelang, "find_spec", lambda name: None),
        (hc.envs, "VLLM_BATCH_INVARIANT", True),
        (config.model_config, "dtype", torch.float16),
        (config.kernel_config, "enable_jit_warmup", False),
        (profile, "supports", lambda capability: False),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, name, value)
            assert not hc.can_use_tilelang_hc(config, 4, 4096, 20)

    for pcp, producer, eligible in ((1, True, True), (4, True, False), (8, False, True)):
        config.parallel_config.prefill_context_parallel_size = pcp
        config.kv_transfer_config = SimpleNamespace(is_kv_producer=producer)
        assert hc.can_use_tilelang_hc(config, 4, 4096, 20) is eligible
