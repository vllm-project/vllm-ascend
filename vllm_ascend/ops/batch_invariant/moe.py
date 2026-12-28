# SPDX-License-Identifier: Apache-2.0
"""Choose a stable collective for ordinary, unquantized expert communication."""

from vllm_ascend import ascend_forward_context as context
from vllm_ascend.batch_invariant import use_batch_invariant_impl


@use_batch_invariant_impl("vllm_ascend.ascend_forward_context", "select_moe_comm_method", factory=True, aliases=True)
def make_moe_selector(original):
    def select_moe_comm_method(
        num_tokens,
        vllm_config,
        is_draft_model=False,
        draft_moe_quant_type=context.QuantType.NONE,
        cudagraph_runtime_mode=None,
    ):
        # Preserve native eligibility (including dense layers) and dedicated
        # weight/communication pairs. Never redirect an unknown collective.
        route = original(num_tokens, vllm_config, is_draft_model, draft_moe_quant_type, cudagraph_runtime_mode)
        if (
            route not in (context.MoECommType.MC2, context.MoECommType.ALLGATHER, context.MoECommType.ALLTOALL)
            or is_draft_model
            or vllm_config.model_config.quantization is not None
            or vllm_config.speculative_config is not None
            or getattr(vllm_config, "lora_config", None) is not None
            or context.is_deepgemm_mega_moe_requested(vllm_config)
        ):
            return route

        # EP groups do not exist yet when init_batch_invariance runs.
        if not vllm_config.parallel_config.enable_expert_parallel or context.get_ep_group().world_size == 1:
            return context.MoECommType.ALLGATHER
        policy = context.get_current_hardware_profile().moe_comm_policy
        mode = vllm_config.compilation_config.cudagraph_mode
        if policy is context.MoECommPolicy.ALLGATHER or (mode is not None and mode.has_full_cudagraphs()):
            return context.MoECommType.ALLGATHER
        return context.MoECommType.ALLTOALL

    return select_moe_comm_method
