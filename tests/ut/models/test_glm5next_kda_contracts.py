# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_ascend.models.glm5next.ops.kda as kda
import vllm_ascend.ops.kda as kda_ops


@pytest.mark.parametrize(
    "accepted,qkv_padding,direct_output",
    [(None, 0, False), (None, 64, False), ([1, 2, 1], 0, False), ([1, 2, 1], 64, False), (None, 64, True)],
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_recurrent_raw_gates_rollback_slots_and_padding(monkeypatch, accepted, qkv_padding, direct_output, state_dtype):
    q, k, v = (torch.ones(1, 4, 1, 128 + qkv_padding * i, dtype=torch.bfloat16)[..., :128] for i in (1, 2, 3))
    gate = q * 2
    beta = torch.zeros(1, 4, 1, dtype=torch.bfloat16)
    state = torch.zeros(8, 1, 128, 128, dtype=state_dtype)
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    slots = torch.tensor([[2, 3], [5, 6], [0, 0]], dtype=torch.int32)
    accepted_tensor = None if accepted is None else torch.tensor(accepted, dtype=torch.int32)

    def recurrent(q_arg, k_arg, v_arg, gate_arg, beta_arg, state_arg, *, cu_seqlens, ssm_state_indices, **kwargs):
        # Preserve each view's strides and storage without materializing Q/K/V.
        assert q_arg is q and k_arg is k and v_arg is v
        assert kwargs["use_gate_in_kernel"] and kwargs["use_beta_sigmoid_in_kernel"]
        assert kwargs["safe_gate"] and kwargs["lower_bound"] == -4.0
        assert state_arg is state
        torch.testing.assert_close(gate_arg, gate)
        torch.testing.assert_close(beta_arg, beta)
        assert cu_seqlens is starts
        torch.testing.assert_close(ssm_state_indices, slots[:2])
        assert kwargs["state_v_first"] and kwargs["inplace_final_state"]
        assert not kwargs["output_final_state"]
        if accepted_tensor is not None:
            torch.testing.assert_close(kwargs["num_accepted_tokens"], accepted_tensor[:2])
        result = q_arg.clone()
        result[:, 3:] = float("nan")
        return result, None

    monkeypatch.setattr(kda_ops, "recurrent_kda", recurrent)
    destination = torch.full((1, 8, 1, 128), float("nan"), dtype=q.dtype) if direct_output else None

    def writeback(source: torch.Tensor, target: torch.Tensor, ends: torch.Tensor) -> None:
        assert destination is not None
        assert target is destination and ends is starts
        assert torch.isnan(source[:, 3:]).all()
        target.zero_()
        target[:, :3].copy_(source[:, :3])

    monkeypatch.setattr(kda, "write_recurrent_output", writeback)
    out = kda.recurrent_kda(
        q,
        k,
        v,
        gate,
        beta,
        state,
        starts,
        slots,
        torch.zeros(1),
        torch.zeros(128),
        -4,
        accepted_tensor,
        output_buffer=destination,
    )
    if direct_output:
        assert out is destination
    torch.testing.assert_close(out[:, :3], q[:, :3])
    if direct_output:
        # write_recurrent_output zeroes the captured buffer before copying.
        assert torch.count_nonzero(out[:, 3:]) == 0
    else:
        # The recurrent kernel writes valid rows only; padding rows are owned
        # by the caller (index_copy_ / write_recurrent_output), so the sentinel
        # NaNs written by the kernel must survive unchanged.
        assert torch.isnan(out[:, 3:]).all()


@pytest.mark.parametrize("direct_output", [False, True])
def test_upstream_recurrent_preserves_previous_checkpoint_for_shorter_verification(monkeypatch, direct_output):
    q, k, v, gate = torch.ones(4, 1, 2, 1, 128, dtype=torch.bfloat16).unbind()
    beta = torch.zeros(1, 2, 1, dtype=torch.bfloat16)
    state = torch.zeros(7, 1, 128, 128)
    starts = torch.tensor([0, 2], dtype=torch.int32)
    # Verify two tokens from checkpoint five. The second request is graph padding.
    slots = torch.tensor([[1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    accepted = torch.tensor([5, 1], dtype=torch.int32)
    a_log, bias = torch.zeros(1), torch.zeros(128)
    expected = torch.empty_like(q)
    upstream = MagicMock()
    upstream.fused_recurrent_kda.return_value = (expected, state)
    monkeypatch.setitem(sys.modules, "vllm.models.glm5next.nvidia.ops.third_party.kda", upstream)
    destination = torch.empty(1, 4, 1, 128, dtype=q.dtype) if direct_output else None
    writeback = MagicMock()
    monkeypatch.setattr(kda, "write_recurrent_output", writeback)

    out = kda.recurrent_kda(
        q,
        k,
        v,
        gate,
        beta,
        state,
        starts,
        slots,
        a_log,
        bias,
        -4.0,
        accepted,
        output_buffer=destination,
        use_upstream_recurrent=True,
    )

    if direct_output:
        assert out is destination
        writeback.assert_called_once_with(expected, destination, starts)
    else:
        assert out is expected
        writeback.assert_not_called()
    upstream.fused_recurrent_kda.assert_called_once()
    args = upstream.fused_recurrent_kda.call_args.kwargs
    assert args["q"] is q and args["k"] is k and args["v"] is v
    assert args["initial_state"] is state and args["cu_seqlens"] is starts
    torch.testing.assert_close(args["ssm_state_indices"], slots[:1])
    torch.testing.assert_close(args["num_accepted_tokens"], torch.tensor([5], dtype=torch.int32))
    assert args["g"] is gate and args["beta"] is beta
    assert args["a_log"] is a_log and args["g_bias"] is bias
    assert args["compute_gate"] and args["sigmoid_beta"] and args["lower_bound"] == -4.0


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact", [False, True])
def test_chunk_uses_host_descriptors_and_preserves_vk_cache(monkeypatch, state_dtype, compact):
    q = torch.ones(1, 3, 1, 128, dtype=torch.bfloat16)
    state = torch.arange(4 * 128 * 128, dtype=torch.float32).reshape(4, 1, 128, 128).to(state_dtype)
    saved = state.clone()
    indices = torch.tensor([3, 1], dtype=torch.int32)
    has_initial = torch.tensor([True, False])
    keep = torch.tensor([0]) if compact else None
    metadata = SimpleNamespace(
        keep_meta=keep,
        cu_seqlens_host=(0, 3) if compact else (0, 1, 3),
        cu_seqlens_kern=None,
        chunk_indices_chunk64_host=(0, 0) if compact else (0, 0, 1, 0),
    )

    def chunk(q_arg, k_arg, v, g, beta, scale, chunk_size, **kwargs):
        assert kwargs["state_v_first"] and kwargs["use_gate_in_kernel"] and kwargs["safe_gate"]
        assert kwargs["cu_seqlens"] is metadata.cu_seqlens_host
        assert kwargs["chunk_indices"] is metadata.chunk_indices_chunk64_host
        assert kwargs["initial_state"].dtype == torch.float32
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        assert l2norm.call_count == 0
        torch.testing.assert_close(kwargs["initial_state"][0], saved[3].float())
        if not compact:
            assert torch.count_nonzero(kwargs["initial_state"][1]) == 0
        torch.testing.assert_close(beta, torch.full_like(beta, 0.5))
        return v, torch.full_like(kwargs["initial_state"], 17)

    monkeypatch.setattr(kda_ops, "chunk_kda_fwd", chunk)
    l2norm = MagicMock(side_effect=lambda x: x)
    monkeypatch.setattr("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", l2norm)
    out = kda.chunk_kda(
        q, q, q, q, torch.zeros(1, 3, 1), state, indices, has_initial, metadata, torch.zeros(1), torch.zeros(128), -4
    )
    for call in l2norm.call_args_list:
        assert call.args[0].is_contiguous()
        torch.testing.assert_close(call.args[0], q)
    torch.testing.assert_close(out, q)
    assert (state[3] == 17).all()
    torch.testing.assert_close(state[0], saved[0])
    torch.testing.assert_close(state[2], saved[2])
    if compact:
        torch.testing.assert_close(state[1], saved[1])
    else:
        assert (state[1] == 17).all()


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("tokens,compact", [(4, False), (8, False), (9, False), (8, True)])
def test_short_prefill_reuses_offsets_and_keeps_state_ownership(monkeypatch, state_dtype, tokens, compact):
    q = torch.ones(1, tokens, 1, 2, dtype=torch.bfloat16)
    starts = torch.tensor([0, 1, 1, tokens - 1] if compact else [0, 1, tokens - 1], dtype=torch.int32)
    slots = torch.tensor([3, 2, 1] if compact else [3, 1], dtype=torch.int32)
    initial = torch.tensor([True, True, False] if compact else [True, False])
    state = torch.arange(16, dtype=torch.float32).reshape(4, 1, 2, 2).to(state_dtype)
    saved = state.clone()
    metadata = SimpleNamespace(
        keep_meta=torch.tensor([True, False, True]) if compact else None,
        cu_seqlens_host=tuple(starts.tolist()),
        cu_seqlens_kern=(0, 1, tokens - 1) if compact else None,
        chunk_indices_chunk64_host=(),
    )
    calls = []

    def check_scratch(scratch):
        assert scratch.dtype == torch.float32 and scratch.is_contiguous()
        assert scratch.shape[0] == 2
        torch.testing.assert_close(scratch[0], saved[3].float())
        assert torch.count_nonzero(scratch[1]) == 0
        assert scratch.data_ptr() != state.data_ptr()

    def ascendc_recurrent(q_arg, k_arg, v_arg, gate_arg, beta_arg, scratch, *, cu_seqlens, ssm_state_indices, **kwargs):
        calls.append("recurrent")
        assert cu_seqlens is starts  # No new tensor or host upload in the layer.
        assert ssm_state_indices is None
        assert scratch.shape[0] == cu_seqlens.numel() - 1
        assert kwargs["inplace_final_state"] is True
        assert kwargs["output_final_state"] is False
        assert kwargs["state_v_first"] is True
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        assert kwargs["use_gate_in_kernel"] is True
        assert kwargs["use_beta_sigmoid_in_kernel"] is True
        assert kwargs["num_accepted_tokens"] is None
        assert kwargs["safe_gate"] is True and kwargs["lower_bound"] == -5
        check_scratch(scratch)
        # AscendC recurrent_kda updates scratch[batch_idx] in place when
        # ssm_state_indices=None and leaves padded output rows uninitialized.
        scratch[0].fill_(17.0)
        scratch[1].fill_(23.0)
        out = q_arg.clone()
        out[:, tokens - 1 :] = float("nan")
        return out, None

    def ascendc_chunk(q_arg, k_arg, v_arg, g_arg, beta_arg, scale, chunk_size, **kwargs):
        calls.append("chunk")
        scratch = kwargs["initial_state"]
        check_scratch(scratch)
        assert kwargs["output_final_state"] is True
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        assert kwargs["cu_seqlens"] == (0, 1, tokens - 1)
        final_state = torch.empty_like(scratch)
        final_state[0].fill_(17.0)
        final_state[1].fill_(23.0)
        return q_arg, final_state

    monkeypatch.setattr(kda_ops, "recurrent_kda", ascendc_recurrent)
    monkeypatch.setattr(kda_ops, "chunk_kda_fwd", ascendc_chunk)
    out = kda.chunk_kda(
        q,
        q,
        q,
        q,
        torch.zeros(1, tokens, 1, dtype=torch.bfloat16),
        state,
        slots,
        initial,
        metadata,
        torch.zeros(1),
        torch.zeros(2),
        -5,
        query_start_loc=starts,
    )
    use_recurrent = tokens <= 8 and not compact
    assert calls == ["recurrent" if use_recurrent else "chunk"]
    torch.testing.assert_close(state[[0, 2]], saved[[0, 2]])
    assert (state[3] == 17).all()
    assert (state[1] == 23).all()
    torch.testing.assert_close(out[:, : tokens - 1], q[:, : tokens - 1])
    if use_recurrent:
        assert torch.count_nonzero(out[:, tokens - 1 :]) == 0
