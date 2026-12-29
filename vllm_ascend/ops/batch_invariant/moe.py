# SPDX-License-Identifier: Apache-2.0
"""Choose a stable collective for ordinary, unquantized expert communication."""

from vllm_ascend import ascend_forward_context as context
from vllm_ascend.batch_invariant import use_batch_invariant_impl


@use_batch_invariant_impl("vllm_ascend.ascend_forward_context", "_MOE_COMM_SELECTORS", factory=True)
def make_moe_selector(original):
    """Wrap each hardware policy after native EP, LoRA and gather-only checks."""

    def select(
        num_tokens,
        vllm_config,
        mc2_tokens_capacity,
        is_draft_model=False,
        draft_moe_quant_type=context.QuantType.NONE,
    ):
        route = original(num_tokens, vllm_config, mc2_tokens_capacity, is_draft_model, draft_moe_quant_type)
        # Preserve specialized weight layouts, draft routing and unknown collectives.
        if (
            route not in (context.MoECommType.MC2, context.MoECommType.ALLGATHER, context.MoECommType.ALLTOALL)
            or is_draft_model
            or vllm_config.model_config.quantization is not None
            or vllm_config.speculative_config is not None
            or context.is_deepgemm_mega_moe_requested(vllm_config)
        ):
            return route

        # TODO: Use AllToAll for full graphs once capture supports the AllToAllV
        # host wait. Until then keep profiling, capture and replay on AllGather.
        mode = vllm_config.compilation_config.cudagraph_mode
        if mode is not None and mode.has_full_cudagraphs():
            return context.MoECommType.ALLGATHER
        return context.MoECommType.ALLTOALL

    return select
