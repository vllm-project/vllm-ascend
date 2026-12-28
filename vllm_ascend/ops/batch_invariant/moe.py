# SPDX-License-Identifier: Apache-2.0
"""Keep the collective independent of token count for unquantized Qwen4 workers."""

from vllm_ascend import ascend_forward_context as context
from vllm_ascend.batch_invariant import use_batch_invariant_impl
from vllm_ascend.models.qwen4_exp.recoverssm_config import is_qwen4_exp_gdn_model


@use_batch_invariant_impl("moe", "select_moe_comm_method", factory=True)
def make_moe_selector(original):
    def select_moe_comm_method(
        num_tokens,
        vllm_config,
        is_draft_model=False,
        draft_moe_quant_type=context.QuantType.NONE,
        cudagraph_runtime_mode=None,
    ):
        # A packed expert backend owns its weight layout. Never redirect it to
        # generic AllGather/AllToAll, even if the graph mode would prefer one.
        if (
            is_draft_model
            or not is_qwen4_exp_gdn_model(vllm_config)
            or vllm_config.model_config.quantization is not None
            or vllm_config.speculative_config is not None
            or context.is_deepgemm_mega_moe_requested(vllm_config)
            or not context.is_moe_model(vllm_config)
        ):
            return original(num_tokens, vllm_config, is_draft_model, draft_moe_quant_type, cudagraph_runtime_mode)

        # EP groups do not exist yet when init_batch_invariance runs.
        if not vllm_config.parallel_config.enable_expert_parallel or context.get_ep_group().world_size == 1:
            return context.MoECommType.ALLGATHER
        policy = context.get_current_hardware_profile().moe_comm_policy
        mode = vllm_config.compilation_config.cudagraph_mode
        if policy is context.MoECommPolicy.ALLGATHER or (mode is not None and mode.has_full_cudagraphs()):
            return context.MoECommType.ALLGATHER
        return context.MoECommType.ALLTOALL

    return select_moe_comm_method
