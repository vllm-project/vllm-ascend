# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-local token ownership shared by recurrent decoders and MoE."""

from vllm.forward_context import get_forward_context, is_forward_context_available

PCP_BLOCK_CONTEXT_KEY = "ascend_pcp_replicated_block"


def is_pcp_block_replicated() -> bool:
    """Whether this decoder invocation owns a complete PCP token replica."""
    return is_forward_context_available() and bool(
        (getattr(get_forward_context(), "additional_kwargs", None) or {}).get(PCP_BLOCK_CONTEXT_KEY, False)
    )
