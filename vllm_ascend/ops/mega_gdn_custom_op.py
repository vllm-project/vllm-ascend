# SPDX-License-Identifier: Apache-2.0
"""Expose the complete A3 Mega GDN layer as one opaque vLLM operator."""

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.mega_gdn import forward_mega_gdn


def ascend_mega_gdn_decode(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
    layer = get_forward_context().no_compile_layers[layer_name]
    return forward_mega_gdn(layer, hidden_states)


def _fake_decode(hidden_states: torch.Tensor, layer_name: str) -> torch.Tensor:
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="ascend_mega_gdn_decode",
    op_func=ascend_mega_gdn_decode,
    mutates_args=[],
    fake_impl=_fake_decode,
)


@eager_break_during_capture
def ascend_mega_gdn_with_output(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    forward_mega_gdn(layer, hidden_states, output)


def _fake(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    # The caller supplies the output shape and storage. No layer/cache access here.
    return None


direct_register_custom_op(
    op_name="ascend_mega_gdn_with_output",
    op_func=ascend_mega_gdn_with_output,
    mutates_args=["output"],
    fake_impl=_fake,
)
