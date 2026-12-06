# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for the A3 Next RecoverSSM provider and Triton fallback."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CompilationConfig, CompilationMode
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from vllm_ascend.attention import gdn as gdn_module
from vllm_ascend.attention import recoverssm_gdn as recoverssm_gdn_module
from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
from vllm_ascend.models import qwen_gdn_recoverssm_backend as provider
from vllm_ascend.ops.triton.gdn import gdn_recoverssm_commit as commit_module
from vllm_ascend.ops.triton.mamba import compact_conv_state as compact_module
from vllm_ascend.platform import _setup_compile_backend

_FAKE_TRITON = SimpleNamespace(
    cdiv=lambda a, b: (a + b - 1) // b,
    next_power_of_2=lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length(),
)


def _make_dummy_gdn_layer(blocks: int = 3, num_k_heads: int = 8, num_v_heads: int = 24, spec_query_len: int = 4):
    dk = dv = 128
    channels = 2 * num_k_heads * dk + num_v_heads * dv
    conv_shape = (
        (blocks, channels, spec_query_len + 2) if is_conv_state_dim_first() else (blocks, spec_query_len + 2, channels)
    )
    conv = torch.zeros(conv_shape, dtype=torch.bfloat16)
    checkpoint = torch.zeros((blocks, num_v_heads, dv, dk), dtype=torch.bfloat16)
    replay = torch.zeros((blocks, num_v_heads, spec_query_len, dv + dk + 1), dtype=torch.float32)
    return SimpleNamespace(
        kv_cache=(conv, checkpoint, replay),
        num_k_heads=num_k_heads,
        tp_size=1,
    )


def test_initialize_gdn_recoverssm_backend_refreshes_exp_a_log_in_place(monkeypatch):
    from vllm_ascend.device.hardware_profile import GDNRecoverSSMTileLangFamily

    verify_fn = Mock()
    fake_kernels = SimpleNamespace(
        verify=verify_fn,
        bind_commit=None,
        wrap_compact=Mock(),
        wrap_commit=Mock(),
        compact=None,
        commit=None,
        supports_fused_norm=True,
        needs_exp_a_log=True,
        needs_step_meta=True,
        prepare_exp_a_log=Mock(),
        prepare_step_meta=Mock(),
    )
    fake_pkg = SimpleNamespace(resolve_tilelang_ops=Mock(return_value=fake_kernels))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang.qwen.gdn_recoverssm", fake_pkg)

    class DummyGDNLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.use_gdn_recoverssm = True
            self.vllm_config = SimpleNamespace()
            self.A_log = torch.nn.Parameter(torch.tensor([0.0, 1.0], dtype=torch.float32), requires_grad=False)
            self.dt_bias = torch.nn.Parameter(torch.tensor([0.5, -0.5], dtype=torch.float32), requires_grad=False)

    from vllm_ascend.models import qwen_gdn_recoverssm as policy

    fake_contract = SimpleNamespace(family=GDNRecoverSSMTileLangFamily.A3, state_dtype="bfloat16")
    monkeypatch.delenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", raising=False)
    monkeypatch.setattr(policy, "resolve_recovery_contract", lambda *args, **kw: fake_contract)
    layer = DummyGDNLayer()
    layer.head_k_dim = layer.head_v_dim = 128
    provider.initialize_gdn_recoverssm_backend(layer)
    assert layer._gdn_recoverssm_ops.supports_fused_norm is True
    assert layer._gdn_recoverssm_ops.needs_exp_a_log is True
    assert layer._gdn_recoverssm_ops.needs_step_meta is True
    assert layer._gdn_recoverssm_verify is verify_fn
    initial_ptr = layer._recoverssm_exp_A_log_fp32.data_ptr()
    torch.testing.assert_close(layer._recoverssm_exp_A_log_fp32, torch.exp(layer.A_log))

    with torch.no_grad():
        layer.A_log.copy_(torch.tensor([2.0, -1.0], dtype=torch.float32))
    gdn_module._refresh_recurrent_gate_bias(layer)
    assert layer._recoverssm_exp_A_log_fp32.data_ptr() == initial_ptr
    torch.testing.assert_close(layer._recoverssm_exp_A_log_fp32, torch.exp(layer.A_log))


@pytest.mark.parametrize("fused", [False, True])
def test_verify_norm_applies_the_layer_norm_exactly_once(monkeypatch, fused):
    out = torch.zeros(3, 1, 2)
    z = torch.ones_like(out)

    def core(*args, norm_z):
        assert norm_z is z
        out.fill_(5 if fused else 2)
        return fused

    norm = Mock(side_effect=lambda x, gate: x + 3 * gate)
    layer = SimpleNamespace(_forward_core=core, norm=norm)
    monkeypatch.setattr(gdn_module, "get_forward_context", lambda: SimpleNamespace(no_compile_layers={"gdn": layer}))
    gdn_module._ascend_qwen_gdn_verify_norm(out, out, out, z, out, "gdn")
    assert norm.call_count == int(not fused)
    torch.testing.assert_close(out, torch.full_like(out, 5))


@pytest.mark.parametrize(
    ("mode", "expected_present"),
    [
        (CUDAGraphMode.PIECEWISE, True),
        (CUDAGraphMode.FULL_AND_PIECEWISE, True),
        (CUDAGraphMode.FULL, False),
    ],
)
def test_setup_compile_backend_registers_verify_norm_in_piecewise_splitting_ops(mode, expected_present):
    compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=mode,
        splitting_ops=["vllm::mla_forward"],
        cudagraph_capture_sizes=[8, 16],
    )
    config = SimpleNamespace(
        compilation_config=compilation_config,
        additional_config={"ascend_compilation_config": {}},
        model_config=SimpleNamespace(enforce_eager=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            all2all_backend="allgather_reducescatter",
            use_sequence_parallel_moe=False,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        _set_cudagraph_sizes=lambda: None,
    )

    _setup_compile_backend(config, compile_backend="test_backend")

    assert ("vllm::ascend_qwen_gdn_verify_norm" in compilation_config.splitting_ops) is expected_present
