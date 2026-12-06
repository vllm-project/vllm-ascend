# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm_ascend.models.glm5next.ops.kda as kda
import vllm_ascend.ops.kda as kda_ops
import vllm_ascend.ops.triton.kda.kda as triton_kda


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


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("use_triton_chunk32", [False, True])
def test_chunk_dispatch_preserves_vk_cache(monkeypatch, state_dtype, compact, use_triton_chunk32):
    q = torch.ones(1, 3, 1, 128, dtype=torch.bfloat16)
    state = torch.arange(4 * 128 * 128, dtype=torch.float32).reshape(4, 1, 128, 128).to(state_dtype)
    saved = state.clone()
    indices = torch.tensor([3, 1], dtype=torch.int32)
    has_initial = torch.tensor([True, False])
    keep = torch.tensor([True, False]) if compact else None
    cu_seqlens = (0, 3) if compact else (0, 1, 3)
    kda_chunk32 = SimpleNamespace(cu_seqlens=torch.tensor(cu_seqlens)) if use_triton_chunk32 else None
    metadata = SimpleNamespace(
        keep_meta=keep,
        cu_seqlens_host=(0, 3, 3) if compact else cu_seqlens,
        cu_seqlens_kern=cu_seqlens if compact else None,
        chunk_indices_chunk64_host=(0, 0) if compact else (0, 0, 1, 0),
        kda_chunk32=kda_chunk32,
    )

    def assert_state_and_beta(initial_state, beta):
        assert initial_state.dtype == torch.float32
        assert initial_state.is_contiguous()
        torch.testing.assert_close(initial_state[0], saved[3].float())
        if not compact:
            assert torch.count_nonzero(initial_state[1]) == 0
        torch.testing.assert_close(beta, torch.full_like(beta, 0.5))

    def chunk(q_arg, k_arg, v, g, beta, scale, chunk_size, **kwargs):
        assert chunk_size == 64
        assert kwargs["state_v_first"] and kwargs["use_gate_in_kernel"] and kwargs["safe_gate"]
        assert kwargs["cu_seqlens"] is cu_seqlens
        assert kwargs["chunk_indices"] is metadata.chunk_indices_chunk64_host
        assert kwargs["use_qk_l2norm_in_kernel"] is True
        assert_state_and_beta(kwargs["initial_state"], beta)
        return v, torch.full_like(kwargs["initial_state"], 17)

    def chunk32(**kwargs):
        assert kda_chunk32 is not None
        assert kwargs["cu_seqlens"] is kda_chunk32.cu_seqlens
        assert kwargs["prebuilt_meta"] is kda_chunk32
        assert kwargs["chunk_size"] == 32 and kwargs["output_final_state"]
        assert kwargs["safe_gate"] and kwargs["lower_bound"] == -4
        assert not kwargs.get("use_qk_l2norm_in_kernel", False)
        torch.testing.assert_close(kwargs["q"], q * 2)
        torch.testing.assert_close(kwargs["k"], q * 2)
        assert kwargs["v"].data_ptr() != q.data_ptr()
        assert_state_and_beta(kwargs["initial_state"], kwargs["beta"])
        return kwargs["v"], torch.full_like(kwargs["initial_state"], 17)

    native_chunk = MagicMock(side_effect=chunk)
    triton_chunk = MagicMock(side_effect=chunk32)
    monkeypatch.setattr(kda_ops, "chunk_kda_fwd", native_chunk)
    monkeypatch.setattr(triton_kda, "chunk_kda_with_fused_gate", triton_chunk)
    l2norm = MagicMock(side_effect=lambda x: x * 2)
    monkeypatch.setattr("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", l2norm)
    out = kda.chunk_kda(
        q, q, q, q, torch.zeros(1, 3, 1), state, indices, has_initial, metadata, torch.zeros(1), torch.zeros(128), -4
    )
    assert native_chunk.call_count == int(not use_triton_chunk32)
    assert triton_chunk.call_count == int(use_triton_chunk32)
    assert l2norm.call_count == 2 * int(use_triton_chunk32)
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
