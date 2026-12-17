# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for the GDN quantization switches, guards and pool descriptors.

Switch-combination matrix over the three environment switches, the RecoverSSM
guard semantics under quantization, the quantized pool shape/dtype/copy-func
descriptors and the fused-op dispatch observability counter -- all on CPU with
mock configs, no device or operator required.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend import envs
from vllm_ascend.models.qwen_gdn_recoverssm import (
    _uses_gdn_recoverssm,
    gdn_mamba_state_copy_func_from_config,
    gdn_mamba_state_dtype_from_config,
    gdn_mamba_state_shape_from_config,
    is_gdn_model,
)
from vllm_ascend.ops.gdn_fused_recurrent import (
    fused_recurrent_decode,
    gdn_fused_recurrent_dispatch_count,
    gdn_fused_recurrent_enabled,
)
from vllm_ascend.ops.gdn_state_quant import gdn_state_quant_enabled

# ---------------------------------------------------------------------------
# switch combination matrix
# ---------------------------------------------------------------------------


def test_switch_matrix_all_off(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_GDN_STATE_QUANT", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_GDN_STATE_BITS", raising=False)
    monkeypatch.delenv("VLLM_ASCEND_GDN_FUSED_RECURRENT", raising=False)
    assert gdn_state_quant_enabled() is False
    assert gdn_fused_recurrent_enabled() is False
    assert envs.VLLM_ASCEND_GDN_STATE_BITS == 8


def test_switch_matrix_quant_only(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "1")
    monkeypatch.delenv("VLLM_ASCEND_GDN_FUSED_RECURRENT", raising=False)
    assert gdn_state_quant_enabled() is True
    # fused stays off unless explicitly requested (quant alone = scratch cycle)
    assert gdn_fused_recurrent_enabled() is False


def test_switch_matrix_fused_requires_quant_flag_independently(monkeypatch):
    # The fused switch is only consulted on quant-enabled legs; its own env
    # flag is independent of the quant flag (the layer enforces the pairing).
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "1")
    monkeypatch.setenv("VLLM_ASCEND_GDN_FUSED_RECURRENT", "1")
    assert gdn_state_quant_enabled() is True
    assert gdn_fused_recurrent_enabled() is True


def test_switch_matrix_bits_values(monkeypatch):
    for bits, qmax in ((4, 7), (6, 31), (8, 127)):
        monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_BITS", str(bits))
        from vllm_ascend.ops.gdn_state_quant import gdn_state_qmax

        assert gdn_state_qmax() == qmax


# ---------------------------------------------------------------------------
# mock config helpers
# ---------------------------------------------------------------------------


def _gdn_config(*, num_spec=2, use_replayssm=True, mamba_ssm_dtype="float32", tp=1):
    hf = SimpleNamespace(
        model_type="qwen3_5_text",
        linear_num_key_heads=4,
        linear_num_value_heads=8,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=hf,
        hf_config=SimpleNamespace(architectures=["Qwen3_5ForCausalLM"]),
    )
    cache_config = SimpleNamespace(
        use_replayssm=use_replayssm,
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype=mamba_ssm_dtype,
    )
    spec_config = SimpleNamespace(num_speculative_tokens=num_spec) if num_spec is not None else None
    return SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        speculative_config=spec_config,
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
    )


def test_is_gdn_model_recognizes_mock_config():
    assert is_gdn_model(_gdn_config()) is True
    other = _gdn_config()
    other.model_config.hf_text_config.model_type = "llama"
    assert is_gdn_model(other) is False


# ---------------------------------------------------------------------------
# RecoverSSM guard semantics under quantization
# ---------------------------------------------------------------------------


def test_uses_recoverssm_off_quant_keeps_stock_semantics(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_GDN_STATE_QUANT", raising=False)
    config = _gdn_config(num_spec=2, use_replayssm=True)
    assert _uses_gdn_recoverssm(config) is True
    no_spec = _gdn_config(num_spec=0, use_replayssm=True)
    assert _uses_gdn_recoverssm(no_spec) is False


def test_uses_recoverssm_quant_disables(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "1")
    config = _gdn_config(num_spec=2, use_replayssm=True)
    # Quantized pools never carry the RecoverSSM replay state.
    assert _uses_gdn_recoverssm(config) is False


# ---------------------------------------------------------------------------
# quantized pool descriptors
# ---------------------------------------------------------------------------


def test_dtype_descriptor_off_quant(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_GDN_STATE_QUANT", raising=False)
    # num_spec=0 keeps the RecoverSSM replay state out of the tuple.
    dtypes = gdn_mamba_state_dtype_from_config(_gdn_config(num_spec=0))
    assert len(dtypes) == 2
    assert dtypes[1] in (torch.float32, torch.bfloat16)


def test_dtype_descriptor_quant_inserts_int8_and_scale(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "1")
    dtypes = gdn_mamba_state_dtype_from_config(_gdn_config(mamba_ssm_dtype="float32"))
    # conv=[0], ssm(int8)=[1], scale(fp32)=[2]
    assert len(dtypes) == 3
    assert dtypes[1] == torch.int8
    assert dtypes[2] == torch.float32


def test_shape_descriptor_quant_appends_scale_pool(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "1")
    shapes = gdn_mamba_state_shape_from_config(_gdn_config(tp=1))
    assert len(shapes) == 3
    conv_shape, ssm_shape, scale_shape = shapes
    # one fp scale per (state row, value head, Dv) group: the ssm shape with
    # the innermost Dk axis collapsed to 1
    assert scale_shape == (*ssm_shape[:-1], 1)
    assert ssm_shape[-1] > 1


def test_shape_descriptor_quant_with_recoverssm_order(monkeypatch):
    # Recoverssm is disabled under quant, but the descriptor must keep the
    # replay shape LAST so layout indices stay conv=[0], ssm=[1], scale=[2].
    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "1")
    shapes = gdn_mamba_state_shape_from_config(_gdn_config(num_spec=2))
    assert len(shapes) == 3  # replay state never appears under quantization


def test_copy_func_descriptor_adds_temporal_entry_under_quant(monkeypatch):
    from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec

    monkeypatch.delenv("VLLM_ASCEND_GDN_STATE_QUANT", raising=False)
    off_funcs = gdn_mamba_state_copy_func_from_config()
    assert len(off_funcs) == 2  # conv + temporal

    monkeypatch.setenv("VLLM_ASCEND_GDN_STATE_QUANT", "1")
    on_funcs = gdn_mamba_state_copy_func_from_config()
    # the scale pool migrates like a temporal (whole-block) state
    assert len(on_funcs) == 3
    assert on_funcs[-1] is get_temporal_copy_spec
    assert on_funcs[:2] == off_funcs


# ---------------------------------------------------------------------------
# dispatch observability
# ---------------------------------------------------------------------------


def test_dispatch_count_starts_at_zero_and_wrapper_validates_before_dispatch():
    count = gdn_fused_recurrent_dispatch_count()
    assert count == 0
    # A precondition failure must not bump the counter.
    query = torch.randn(2, 1, 8).to(torch.bfloat16)
    key = torch.randn(2, 1, 8).to(torch.bfloat16)
    value = torch.randn(2, 2, 4).to(torch.bfloat16)
    beta = torch.rand(2, 2).to(torch.bfloat16)
    asl = torch.tensor([0, 1, 2], dtype=torch.int32)
    indices = torch.tensor([1, 2], dtype=torch.int32)
    fp_state = torch.zeros(8, 2, 4, 8)
    scale = torch.ones(8, 2, 4, 1)
    with pytest.raises(RuntimeError, match="int8 quantized pool"):
        fused_recurrent_decode(query, key, value, beta, fp_state, scale, asl, indices)
    assert gdn_fused_recurrent_dispatch_count() == count
