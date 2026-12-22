# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""flashinfer-ascend KDA prefill: capability resolution and GLM dispatch."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_ascend.models.glm5next.ops.kda as glm_kda_ops
import vllm_ascend.ops.kda_flashinfer as kda_flashinfer
from vllm_ascend.device.hardware_profile import AscendDeviceType, get_hardware_profile

HEADS = 8
LOWER_BOUND = -5.0


@pytest.fixture
def a3_profile(monkeypatch):
    monkeypatch.setattr(
        kda_flashinfer,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A3),
    )


def test_unavailable_reasons_empty_on_servable_layer(a3_profile, monkeypatch):
    monkeypatch.setattr(kda_flashinfer, "_flashinfer_kda_probed", True)
    assert kda_flashinfer.unavailable_reasons(HEADS, LOWER_BOUND) == ()


@pytest.mark.parametrize(
    "heads,lower_bound,probed",
    [
        (8, -5.0, False),
        (16, -5.0, True),
        (8, None, True),
        (8, 0.0, True),
    ],
)
def test_unavailable_reasons_report_blocking_contracts(a3_profile, monkeypatch, heads, lower_bound, probed):
    monkeypatch.setattr(kda_flashinfer, "_flashinfer_kda_probed", probed)
    assert kda_flashinfer.unavailable_reasons(heads, lower_bound)


def test_unavailable_reasons_report_missing_soc_capability(monkeypatch):
    monkeypatch.setattr(kda_flashinfer, "_flashinfer_kda_probed", True)
    monkeypatch.setattr(
        kda_flashinfer,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType._310P),
    )
    assert kda_flashinfer.unavailable_reasons(HEADS, LOWER_BOUND)


def test_resolve_keeps_default_backends_without_probing(a3_profile):
    assert kda_flashinfer.resolve_flashinfer_kda_prefill("auto", HEADS, LOWER_BOUND) is False
    assert kda_flashinfer.resolve_flashinfer_kda_prefill("triton", 16, None) is False
    assert kda_flashinfer._flashinfer_kda_probed is None


def test_resolve_fails_fast_on_unservable_explicit_request(a3_profile, monkeypatch):
    monkeypatch.setattr(kda_flashinfer, "_flashinfer_kda_probed", False)
    with pytest.raises(ValueError, match="kda_prefill_backend=flashinfer"):
        kda_flashinfer.resolve_flashinfer_kda_prefill("flashinfer", 16, LOWER_BOUND)


def test_resolve_accepts_servable_explicit_request(a3_profile, monkeypatch):
    monkeypatch.setattr(kda_flashinfer, "_flashinfer_kda_probed", True)
    assert kda_flashinfer.resolve_flashinfer_kda_prefill("flashinfer", HEADS, LOWER_BOUND) is True


def _prefill_inputs(tokens=64, heads=HEADS):
    torch.manual_seed(0)
    shape = (1, tokens, heads, 128)
    q, k, v = (torch.randn(shape, dtype=torch.bfloat16) for _ in range(3))
    gate = torch.randn(shape, dtype=torch.float32)
    beta = torch.randn((1, tokens, heads), dtype=torch.float32)
    a_log = torch.randn((1, 1, heads, 1), dtype=torch.float32)
    dt_bias = torch.randn(heads * 128, dtype=torch.float32)
    state = torch.zeros(4, heads, 128, 128, dtype=torch.float32)
    state[3] = 1.0
    indices = torch.tensor([1, 3])
    has_state = torch.tensor([False, True])
    metadata = SimpleNamespace(
        keep_meta=None,
        cu_seqlens_host=(0, 32, tokens),
        cu_seqlens_kern=None,
        chunk_indices_chunk64_host=(0, 32, 1, 32, 32, 1),
    )
    return q, k, v, gate, beta, state, indices, has_state, metadata, a_log, dt_bias


def test_chunk_kda_forwards_raw_beta_to_flashinfer(monkeypatch):
    seen: dict = {}

    def fake_prefill(q, k, v, raw_gate, raw_beta, initial_state, cu_seqlens, a_log, dt_bias, *, lower_bound):
        seen.update(beta=raw_beta, gate=raw_gate, cu=cu_seqlens, a_log=a_log, dt=dt_bias, init=initial_state)
        out = torch.zeros(1, q.shape[1], q.shape[2], 128, dtype=q.dtype)
        final = torch.full((2, q.shape[2], 128, 128), 7.0)
        return out, final

    monkeypatch.setattr(glm_kda_ops, "chunk_kda_prefill", fake_prefill)
    fallback = Mock()
    monkeypatch.setattr(glm_kda_ops, "run_chunk_kda", fallback)

    q, k, v, gate, beta, state, indices, has_state, metadata, a_log, dt_bias = _prefill_inputs()
    glm_kda_ops.chunk_kda(
        q,
        k,
        v,
        gate,
        beta,
        state,
        indices,
        has_state,
        metadata,
        a_log,
        dt_bias,
        LOWER_BOUND,
        use_flashinfer=True,
    )

    fallback.assert_not_called()
    # The kernel applies sigmoid(beta) itself: the logits must arrive unchanged.
    torch.testing.assert_close(seen["beta"], beta, rtol=0, atol=0)
    torch.testing.assert_close(seen["gate"], gate, rtol=0, atol=0)
    assert seen["cu"] == (0, 32, 64)
    # chunk_kda forwards the raw [1, 1, H, 1] parameter; chunk_kda_prefill
    # flattens it to [H] for the operator contract (mocked out above).
    assert seen["a_log"].shape == (1, 1, HEADS, 1)
    assert seen["dt"].shape == (HEADS * 128,)
    # gather_initial_states zeroes fresh rows and reads the cached row otherwise.
    assert torch.all(seen["init"][0] == 0)
    assert torch.all(seen["init"][1] == 1)
    # final_state is scattered back into the selected cache slots only.
    assert torch.all(state[1] == 7.0) and torch.all(state[3] == 7.0)
    assert torch.all(state[0] == 0) and torch.all(state[2] == 0)


def test_chunk_kda_default_path_keeps_host_sigmoid(monkeypatch):
    seen: dict = {}

    def fake_run_chunk(q, k, v, raw_gate, beta, initial_state, cu_seqlens, chunk_indices, a_log, dt_bias, **kwargs):
        seen["beta"] = beta
        out = torch.zeros(1, q.shape[1], q.shape[2], 128, dtype=q.dtype)
        final = torch.full((2, q.shape[2], 128, 128), 3.0)
        return out, final

    monkeypatch.setattr(glm_kda_ops, "run_chunk_kda", fake_run_chunk)
    flashinfer_call = Mock()
    monkeypatch.setattr(glm_kda_ops, "chunk_kda_prefill", flashinfer_call)

    q, k, v, gate, beta, state, indices, has_state, metadata, a_log, dt_bias = _prefill_inputs()
    glm_kda_ops.chunk_kda(q, k, v, gate, beta, state, indices, has_state, metadata, a_log, dt_bias, LOWER_BOUND)

    flashinfer_call.assert_not_called()
    torch.testing.assert_close(seen["beta"], beta.float().sigmoid(), rtol=0, atol=0)


def test_chunk_kda_falls_back_beyond_operator_token_limit(monkeypatch):
    monkeypatch.setattr(glm_kda_ops, "FLASHINFER_KDA_MAX_TOKENS", 8)
    fallback = Mock(
        return_value=(
            torch.zeros(1, 64, HEADS, 128, dtype=torch.bfloat16),
            torch.zeros(2, HEADS, 128, 128),
        )
    )
    monkeypatch.setattr(glm_kda_ops, "run_chunk_kda", fallback)
    flashinfer_call = Mock()
    monkeypatch.setattr(glm_kda_ops, "chunk_kda_prefill", flashinfer_call)

    q, k, v, gate, beta, state, indices, has_state, metadata, a_log, dt_bias = _prefill_inputs()
    glm_kda_ops.chunk_kda(
        q,
        k,
        v,
        gate,
        beta,
        state,
        indices,
        has_state,
        metadata,
        a_log,
        dt_bias,
        LOWER_BOUND,
        use_flashinfer=True,
    )

    flashinfer_call.assert_not_called()
    fallback.assert_called_once()
