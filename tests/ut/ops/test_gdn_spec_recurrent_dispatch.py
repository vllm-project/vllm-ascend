# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.forward_context import ForwardContext, override_forward_context

from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
from vllm_ascend.attention.gdn_attn_builder import (
    GDNSpecCausalConv1dMetadata,
    GDNSpecDecodeMetadata,
)

from .test_gdn_mixed_batch import _make_layer, _make_mixed_metadata


@pytest.mark.parametrize(
    ("window", "dtype"),
    [
        (4, torch.float16),
        (9, torch.float16),
        (8, torch.bfloat16),
        (16, torch.bfloat16),
    ],
)
def test_spec_recurrent_dispatches_by_dtype_and_window(window: int, dtype: torch.dtype) -> None:
    expect_upstream = dtype == torch.float16
    metadata = _make_mixed_metadata()
    num_seqs = 2
    num_tokens = num_seqs * window
    layer = _make_layer(num_blocks=num_tokens + 1)
    layer.num_spec = window - 1
    state_indices = torch.arange(1, num_tokens + 1, dtype=torch.int32).view(num_seqs, window)
    query_start_loc = torch.arange(0, num_tokens + 1, window, dtype=torch.int32)
    num_accepted_tokens = torch.tensor([1, window], dtype=torch.int32)
    metadata.num_prefills = 0
    metadata.num_prefill_tokens = 0
    metadata.num_decodes = 0
    metadata.num_decode_tokens = 0
    metadata.num_actual_tokens = num_tokens
    metadata.num_spec_decodes = num_seqs
    metadata.num_spec_decode_tokens = num_tokens
    metadata.spec_sequence_masks = torch.ones(num_seqs, dtype=torch.bool)
    metadata.spec_state_indices_tensor = state_indices
    metadata.spec_decode_metadata = GDNSpecDecodeMetadata(
        spec_causal_conv1d=GDNSpecCausalConv1dMetadata(
            query_start_loc=query_start_loc,
            cache_indices=state_indices[:, 0],
            num_accepted_tokens=num_accepted_tokens,
        ),
        actual_seq_lengths=torch.tensor([0, window, window], dtype=torch.int32),
        use_native_2d_state_indices=True,
    )

    def ascendc(q, k, v, state, **kwargs):
        assert not expect_upstream
        assert kwargs["ssm_state_indices"] is state_indices
        return v.clone()

    def triton(q, k, v, g, beta, **kwargs):
        assert expect_upstream
        assert kwargs["cu_seqlens"] is query_start_loc
        assert kwargs["ssm_state_indices"] is state_indices
        assert kwargs["num_accepted_tokens"] is num_accepted_tokens
        return v.clone(), kwargs["initial_state"]

    packed = torch.zeros(num_tokens, 6, dtype=dtype)
    output = torch.empty(num_tokens, 1, 2, dtype=dtype)
    context = ForwardContext(
        no_compile_layers={layer.prefix: layer},
        attn_metadata={layer.prefix: metadata},
        slot_mapping={},
    )
    with (
        override_forward_context(context),
        patch("vllm_ascend.attention.gdn.get_pcp_group", return_value=SimpleNamespace(world_size=1)),
        patch(
            "vllm_ascend.attention.gdn.DeviceOperator.fused_gdn_gating",
            return_value=(torch.zeros(1, num_tokens, 1), torch.ones(1, num_tokens, 1)),
        ),
        patch("vllm_ascend.attention.gdn.l2norm_fwd", side_effect=lambda x: x),
        patch("vllm_ascend.attention.gdn.causal_conv1d_update", side_effect=lambda x, *a, **k: x.clone()) as conv,
        patch("vllm_ascend.attention.gdn.recurrent_gated_delta_rule", side_effect=ascendc) as ascendc_mock,
        patch("vllm_ascend.attention.gdn.fused_recurrent_gated_delta_rule", side_effect=triton) as triton_mock,
        patch("vllm_ascend.attention.gdn.maybe_save_kv_layer_to_connector"),
    ):
        AscendGatedDeltaNetAttention._forward_core(
            layer, packed, torch.zeros(num_tokens, 1), torch.zeros(num_tokens, 1), output
        )

    assert conv.call_args.kwargs["max_query_len"] == window
    assert ascendc_mock.called is not expect_upstream
    assert triton_mock.called is expect_upstream
