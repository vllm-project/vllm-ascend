# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

from vllm_ascend.ops.kda import run_chunk_kda
from vllm_ascend.ops.kimi_kda import AscendKimiK3DeltaAttention


@pytest.mark.parametrize(
    ("dtype", "contiguous"),
    [
        (torch.bfloat16, True),
        (torch.bfloat16, False),
        (torch.float16, True),
        (torch.float16, False),
        (torch.float32, False),
    ],
)
def test_run_chunk_kda_normalizes_initial_state_to_contiguous_fp32(
    dtype: torch.dtype,
    contiguous: bool,
) -> None:
    """Non-FP32 or non-contiguous initial_state inputs become contiguous FP32 for chunk_kda_fwd."""
    q = torch.randn(1, 4, 2, 16, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    raw_gate = torch.randn_like(q)
    beta = torch.randn(1, 4, 2, dtype=torch.float32)
    a_log = torch.randn(2, dtype=torch.float32)
    dt_bias = torch.randn(32, dtype=torch.float32)
    if contiguous:
        initial_state = torch.randn(1, 2, 16, 16, dtype=dtype)
        assert initial_state.is_contiguous()
    else:
        initial_state = torch.randn(1, 2, 16, 24, dtype=dtype)[..., :16]
        assert not initial_state.is_contiguous()

    expected_output = torch.randn_like(v)
    expected_final = torch.randn(1, 2, 16, 16, dtype=torch.float32)
    chunk_kda_fwd = MagicMock(return_value=(expected_output, expected_final, *([None] * 10)))

    with (
        patch("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", side_effect=lambda x: x),
        patch("vllm_ascend.ops.kda.chunk_kda_fwd", new=chunk_kda_fwd),
    ):
        output, final_state = run_chunk_kda(
            q,
            k,
            v,
            raw_gate,
            beta,
            initial_state,
            cu_seqlens=(0, 4),
            chunk_indices=(0, 0),
            a_log=a_log,
            dt_bias=dt_bias,
            lower_bound=-4.0,
        )

    assert output is expected_output
    assert final_state is expected_final
    passed_state = chunk_kda_fwd.call_args.kwargs["initial_state"]
    assert passed_state.dtype == torch.float32
    assert passed_state.is_contiguous()
    torch.testing.assert_close(passed_state, initial_state.float())


def test_run_chunk_kda_preserves_fp32_and_none_initial_state_zero_copy() -> None:
    """Contiguous FP32 initial_state passes through without copying, and None stays None."""
    q = torch.randn(1, 4, 1, 16, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    raw_gate = torch.randn_like(q)
    beta = torch.randn(1, 4, 1, dtype=torch.float32)
    a_log = torch.randn(1, dtype=torch.float32)
    dt_bias = torch.randn(16, dtype=torch.float32)
    expected_output = torch.randn_like(v)
    expected_final = torch.randn(1, 1, 16, 16, dtype=torch.float32)

    fp32_state = torch.randn(1, 1, 16, 16, dtype=torch.float32)
    assert fp32_state.is_contiguous()
    for initial_state in (fp32_state, None):
        chunk_kda_fwd = MagicMock(return_value=(expected_output, expected_final, *([None] * 10)))
        with (
            patch("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", side_effect=lambda x: x),
            patch("vllm_ascend.ops.kda.chunk_kda_fwd", new=chunk_kda_fwd),
        ):
            output, final_state = run_chunk_kda(
                q,
                k,
                v,
                raw_gate,
                beta,
                initial_state,
                cu_seqlens=(0, 4),
                chunk_indices=(0, 0),
                a_log=a_log,
                dt_bias=dt_bias,
                lower_bound=None,
            )
        assert output is expected_output
        assert final_state is expected_final
        assert chunk_kda_fwd.call_args.kwargs["initial_state"] is initial_state


def test_kimi_kda_prefill_bf16_recurrent_state_roundtrip() -> None:
    """Kimi KDA prefill gathers BF16 state, upcasts to FP32 for chunk_kda_fwd, and scatters BF16."""
    attention: Any = AscendKimiK3DeltaAttention.__new__(AscendKimiK3DeltaAttention)
    nn.Module.__init__(attention)
    attention.head_dim = 16
    attention.gate_lower_bound = -4.0
    attention.A_log = nn.Parameter(torch.randn(2))
    attention.dt_bias = nn.Parameter(torch.randn(32))

    def _gather(state: torch.Tensor, indices: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
        packed = state[indices].contiguous().clone()
        packed[~flags.to(torch.bool)] = 0
        return packed

    attention._ascend_kda_state_copy = SimpleNamespace(
        gather=_gather,
        scatter=lambda state, packed, indices: state.__setitem__(indices, packed.to(state.dtype)),
    )
    attention._kda_state_copy_ready = True

    q = torch.randn(1, 6, 2, 16, dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    raw_gate = torch.randn_like(q)
    beta = torch.randn(1, 6, 2, dtype=torch.float32)

    recurrent_state = torch.randn(3, 2, 16, 16, dtype=torch.bfloat16)
    untouched_slot0 = recurrent_state[0].clone()
    expected_slot1_initial = recurrent_state[1].float().clone()
    state_indices = torch.tensor([1, 2], dtype=torch.int32)
    has_initial_state = torch.tensor([True, False])
    metadata = SimpleNamespace(
        cu_seqlens_host=(0, 3, 6),
        cu_seqlens_kern=None,
        keep_meta=None,
        chunk_indices_chunk64_host=(0, 0, 1, 0),
    )

    output = torch.randn_like(v)
    final_state_fp32 = torch.randn(2, 2, 16, 16, dtype=torch.float32)
    chunk_kda_fwd = MagicMock(return_value=(output, final_state_fp32, *([None] * 10)))

    with (
        patch("vllm.third_party.flash_linear_attention.ops.l2norm.l2norm_fwd", side_effect=lambda x: x),
        patch("vllm_ascend.ops.kda.chunk_kda_fwd", new=chunk_kda_fwd),
    ):
        actual = attention._run_prefill(
            q,
            k,
            v,
            raw_gate,
            beta,
            recurrent_state,
            state_indices,
            has_initial_state,
            metadata,
        )

    assert actual is output
    passed_state = chunk_kda_fwd.call_args.kwargs["initial_state"]
    assert passed_state.dtype == torch.float32
    assert passed_state.is_contiguous()
    torch.testing.assert_close(passed_state[0], expected_slot1_initial)
    assert torch.all(passed_state[1] == 0.0)
    assert recurrent_state.dtype == torch.bfloat16
    torch.testing.assert_close(recurrent_state[0], untouched_slot0)
    torch.testing.assert_close(recurrent_state[state_indices], final_state_fp32.to(torch.bfloat16))


def test_mamba_state_dtype_calculator_kda_bf16_contract() -> None:
    """MambaStateDtypeCalculator permits BF16 recurrent state while defaulting to FP32."""
    assert MambaStateDtypeCalculator.kda_state_dtype(torch.bfloat16, "auto", "bfloat16") == (
        torch.bfloat16,
        torch.bfloat16,
    )
    assert MambaStateDtypeCalculator.kda_state_dtype(torch.bfloat16, "auto", "auto") == (
        torch.bfloat16,
        torch.float32,
    )
    assert MambaStateDtypeCalculator.kda_state_dtype(torch.bfloat16, "auto", "float32") == (
        torch.bfloat16,
        torch.float32,
    )
    with pytest.raises(ValueError, match="KDA recurrent state supports only"):
        MambaStateDtypeCalculator.kda_state_dtype(torch.bfloat16, "auto", "float16")
