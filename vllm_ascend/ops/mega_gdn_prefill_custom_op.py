# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expose the A3 Mega GDN prefill dispatch as one opaque vLLM operator."""

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.attention.mega_gdn_prefill import try_mega_gdn_prefill


@eager_break_during_capture
def ascend_mega_gdn_prefill_with_output(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    layer = get_forward_context().no_compile_layers[layer_name]
    if try_mega_gdn_prefill(layer, hidden_states, output):
        logger.info_once("Mega GDN Prefill custom operator executed on NPU.", scope="process")
    else:
        layer._forward_default(hidden_states, output)


def _fake(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
    # The caller supplies the output shape and storage. No layer/cache access here.
    return None


direct_register_custom_op(
    op_name="ascend_mega_gdn_prefill_with_output",
    op_func=ascend_mega_gdn_prefill_with_output,
    mutates_args=["output"],
    fake_impl=_fake,
)
