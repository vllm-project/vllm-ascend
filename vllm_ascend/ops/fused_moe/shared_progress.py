# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Conservative opt-in policy for independent BF16 shared-expert progress."""


def is_small_pure_decode(metadata, max_tokens: int = 4) -> bool:
    todo, seen, found = [metadata], set(), False
    while todo:
        item = todo.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, dict):
            todo.extend(item.values())
            continue
        if isinstance(item, (tuple, list)):
            todo.extend(item)
            continue
        common = getattr(item, "common_metadata", None)
        if common is not None:
            todo.append(common)
        if hasattr(item, "num_prefills") and hasattr(item, "num_decode_tokens"):
            prefills, decode = item.num_prefills, item.num_decode_tokens
            if type(prefills) is not int or type(decode) is not int or prefills != 0 or not 1 <= decode <= max_tokens:
                return False
            found = True
    return found


def can_advance_shared_independently(method, value, quant_method) -> bool:
    """This skips optional routed-stage events, not input or output readiness."""
    from vllm.config import get_current_vllm_config
    from vllm.forward_context import get_forward_context

    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    ascend = get_ascend_config()
    if not ascend.enable_independent_shared_expert:
        return False
    if not ascend.multistream_overlap_shared_expert or not ascend.enable_shared_expert_dp:
        return False
    if type(method).__name__ != "MC2CommImpl" or type(quant_method).__name__ != "AscendUnquantizedFusedMoEMethod":
        return False
    config = get_current_vllm_config()
    text_config = getattr(config.model_config, "hf_text_config", None)
    if getattr(text_config, "model_type", None) not in ("qwen4_exp", "qwen4_exp_text"):
        # Other model runners can consume routed_dispatch_start for latent
        # projection dependencies, even when their shared weights are BF16.
        return False
    parallel = config.parallel_config
    if (
        parallel.tensor_parallel_size != 4
        or parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not parallel.enable_expert_parallel
        or getattr(parallel, "enable_eplb", False)
        or config.quant_config is not None
        or config.speculative_config is not None
        or config.lora_config is not None
        or getattr(method, "lora_context", None) is not None
        or value.lora_context is not None
        or value.quant.is_quant
        or value.quant.dispatch_with_quant
        or _EXTRA_CTX.in_profile_run
        or _EXTRA_CTX.is_draft_model
        or get_ascend_device_type() is not AscendDeviceType.A3
    ):
        return False
    moe = method.moe_config
    if not moe.is_sequence_parallel or moe.ep_group.world_size != 4 or moe.tp_group.world_size != 4:
        return False
    x = value.hidden_states
    if len(x.shape) != 2 or not 1 <= x.shape[0] <= 4 or str(x.dtype) != "torch.bfloat16":
        return False
    # Host metadata must prove Decode. A small shape or graph capture alone
    # does not prove that this is not Prefill, a draft, or a mixed batch.
    return is_small_pure_decode(get_forward_context().attn_metadata)
