import math
from bisect import bisect_right
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config_or_none, set_current_vllm_config
from vllm.distributed import get_dp_group, get_ep_group, get_tensor_model_parallel_world_size
from vllm.forward_context import BatchDescriptor, get_forward_context, set_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_config import (
    get_ascend_config,
    is_deepgemm_mega_moe_requested,
    is_mega_moe_supported,
)
from vllm_ascend.device.device_config import AscendDeviceType, get_ascend_device_type
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    MoECommPolicy,
    get_current_hardware_profile,
)
from vllm_ascend.quantization.quant_type import A5_SUPPORT_MEGA_MOE_QUANT_TYPES, QuantType
from vllm_ascend.utils import (
    get_pcp_profile_num_tokens,
    has_layer_idx,
    is_drafter_moe_model,
    is_moe_model,
    requires_per_route_post_gemm2,
)


class MoECommType(Enum):
    ALLGATHER = 0
    MC2 = 1
    ALLTOALL = 2
    FUSED_MC2 = 3


_MRV2_IN_PROFILE_RUN: ContextVar[bool] = ContextVar("_MRV2_IN_PROFILE_RUN", default=False)
_MRV2_DRAFT_ROUTING_CONFIG: ContextVar[VllmConfig | None] = ContextVar("_MRV2_DRAFT_ROUTING_CONFIG", default=None)


_MEGA_MOE_TOKENS_PER_RANK_LIMIT = 16384
_DISPATCH_FFN_COMBINE_TOKENS_PER_RANK_LIMIT = 512
_MC2_TOKENS_PER_RANK_LIMIT = 512


def _is_decode_only_node(vllm_config: VllmConfig) -> bool:
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is None:
        return False

    is_decode_bench = getattr(kv_transfer_config, "kv_connector", None) == "DecodeBenchConnector"
    kv_role = getattr(kv_transfer_config, "kv_role", None)
    is_kv_consumer = (
        kv_role == "kv_consumer"
        if kv_role is not None
        else bool(
            getattr(kv_transfer_config, "is_kv_consumer", False)
            and not getattr(kv_transfer_config, "is_kv_producer", False)
        )
    )
    if not (is_decode_bench or is_kv_consumer):
        return False

    scheduler_config = getattr(get_ascend_config(), "scheduler_config", None)
    # RecomputeScheduler is enabled only on D. It first tries to preserve the
    # preempted KV through offload; if that fails, the request is sent back to
    # P to redo prefill instead of running prefill locally on D.
    return bool(getattr(scheduler_config, "recompute_scheduler_enable", False))


@contextmanager
def override_mrv2_in_profile_run(enabled: bool):
    """Override MRv2's extra profile-run marker for one forward path.

    MRv2 builds the base forward context inside upstream vLLM, so Ascend's
    platform hook cannot tell whether the current forward is the extra MC2
    profile dummy run. A ContextVar keeps this MRv2-only state scoped to the
    current forward path without adding default fallback behavior.
    """
    token = _MRV2_IN_PROFILE_RUN.set(enabled)
    try:
        yield
    finally:
        _MRV2_IN_PROFILE_RUN.reset(token)


def get_mrv2_in_profile_run() -> bool:
    return _MRV2_IN_PROFILE_RUN.get()


@contextmanager
def mrv2_draft_routing_context(draft_vllm_config: VllmConfig):
    """Give the platform hook the draft config before upstream builds the forward context."""
    token = _MRV2_DRAFT_ROUTING_CONFIG.set(draft_vllm_config)
    try:
        yield
    finally:
        _MRV2_DRAFT_ROUTING_CONFIG.reset(token)


def get_mrv2_draft_routing_config() -> VllmConfig | None:
    return _MRV2_DRAFT_ROUTING_CONFIG.get()


def record_deepgemm_moe_layer(layer_name: str, enabled: bool) -> None:
    """Keep the layer setup decision on the model that owns its forward route."""
    # Loading an MTP draft can leave the target ModelConfig active. The
    # routing context identifies the draft even with a backend override.
    config = get_mrv2_draft_routing_config() or get_current_vllm_config_or_none()
    model_config = getattr(config, "model_config", None)
    if model_config is None:
        return
    if not enabled and not is_deepgemm_mega_moe_requested(config):
        return
    layers = model_config.__dict__.setdefault("deepgemm_moe_layers", {})
    layers[layer_name] = enabled


def draft_megamoe_requires_mxfp() -> bool:
    """Whether the active MRV2 draft needs MXFP weights for MegaMoE."""
    return get_mrv2_draft_routing_config() is not None and get_current_hardware_profile().supports(
        HardwareCapability.CANN_MEGAMOE_MXFP
    )


def use_cann_megamoe(
    vllm_config: VllmConfig, *, is_draft_model: bool = False, ep_world_size: int | None = None
) -> bool:
    if not is_mega_moe_supported():
        return False
    profile = get_current_hardware_profile()
    draft_config = get_mrv2_draft_routing_config()
    model_is_moe = is_moe_model
    if draft_config is not None and profile.supports(HardwareCapability.CANN_MEGAMOE_MXFP):
        # Loaders can pass the target config while loading draft experts.
        # Use the draft predicate as the target predicate caches its answer.
        vllm_config = draft_config
        is_draft_model = False
        model_is_moe = is_drafter_moe_model
    # TODO: drop the EP-size guard when MegaMoe supports larger EP sizes.
    return (
        profile.supports(HardwareCapability.CANN_MEGAMOE)
        and get_ascend_config().enable_fused_mc2 == 1
        and model_is_moe(vllm_config)
        and vllm_config.parallel_config.enable_expert_parallel
        and 1 < (get_ep_group().world_size if ep_world_size is None else ep_world_size) <= 64
        and getattr(vllm_config, "lora_config", None) is None
        and not requires_per_route_post_gemm2(vllm_config, is_draft_model)
    )


def limit_megamoe_token_budget(vllm_config: VllmConfig) -> int | None:
    """Bound scheduling and return the local PCP limit to recheck after graph planning."""
    parallel = vllm_config.parallel_config
    scheduler = vllm_config.scheduler_config
    requested = scheduler.max_num_batched_tokens
    tp = parallel.tensor_parallel_size
    pcp = parallel.prefill_context_parallel_size
    local_limit = _MEGA_MOE_TOKENS_PER_RANK_LIMIT * tp
    if pcp == 1 and requested <= local_limit:
        return None

    # EP groups do not exist at platform configuration time. Each pipeline
    # stage has its own group spanning DP, PCP and TP.
    ep_size = parallel.world_size_across_dp // parallel.pipeline_parallel_size
    if (
        get_current_hardware_profile().moe_comm_policy is not MoECommPolicy.CAPACITY_AND_WORLD_SIZE
        or is_deepgemm_mega_moe_requested(vllm_config)
        or not use_cann_megamoe(vllm_config, ep_world_size=ep_size)
    ):
        return None

    budget = local_limit
    if pcp > 1:
        # Invert the runner's monotonic PCP bound, including replicated
        # queries, per-request padding and the local prefill graph floor.
        alignment = tp * pcp

        def profile_tokens(tokens: int) -> int:
            return get_pcp_profile_num_tokens(vllm_config, tokens, scheduler.max_num_seqs)

        if profile_tokens(requested) <= local_limit:
            return local_limit
        budget = alignment * bisect_right(range(alignment, requested + 1, alignment), local_limit, key=profile_tokens)
        if not budget:
            raise ValueError(
                f"A5 CANN MegaMoE cannot fit the local prefill graph within {local_limit} tokens. "
                "Reduce prefill capture sizes or disable MegaMoE."
            )

    if budget < scheduler.max_num_seqs:
        raise ValueError(
            f"A5 CANN MegaMoE token budget ({budget}) is smaller than max_num_seqs ({scheduler.max_num_seqs}). "
            "Reduce max_num_seqs or disable MegaMoE."
        )
    # None inherits the batch budget. Keep an explicitly smaller scheduling
    # budget, including any headroom reserved for speculative decoding.
    scheduler.max_num_batched_tokens = budget
    if scheduler.max_num_scheduled_tokens is not None:
        scheduler.max_num_scheduled_tokens = min(scheduler.max_num_scheduled_tokens, budget)
    logger.warning_once(
        "A5 CANN MegaMoE reduced max_num_batched_tokens from %d to %d (%d tokens per rank, TP=%d, PCP=%d). "
        "Enable chunked prefill for prompts exceeding the step budget.",
        requested,
        budget,
        _MEGA_MOE_TOKENS_PER_RANK_LIMIT,
        tp,
        pcp,
    )
    return local_limit if pcp > 1 else None


def validate_megamoe_pcp_profile(vllm_config: VllmConfig, local_limit: int) -> None:
    """The final graph grid can raise the PCP-local profile above its eager bound."""
    scheduler = vllm_config.scheduler_config
    tokens = get_pcp_profile_num_tokens(vllm_config, scheduler.max_num_batched_tokens, scheduler.max_num_seqs)
    if tokens > local_limit:
        raise ValueError(
            f"A5 CANN MegaMoE local prefill profile ({tokens}) exceeds its budget ({local_limit}). "
            "Reduce prefill capture sizes or disable MegaMoE."
        )


def should_run_megamoe_for_batch(
    num_tokens: int | None, vllm_config: VllmConfig, *, is_draft_model: bool = False
) -> bool:
    """Determine whether the current batch should use CANN MegaMoE."""
    if not use_cann_megamoe(vllm_config, is_draft_model=is_draft_model):
        return False
    # Keep shared-expert fusion consistent across compiled batches.
    if (
        get_ascend_device_type() == AscendDeviceType.A2
        and vllm_config.kv_transfer_config is None
        and not get_ascend_config().megamoe_shared_expert_fusion
    ):
        speculative_config = getattr(vllm_config, "speculative_config", None)
        num_speculative_tokens = getattr(speculative_config, "num_speculative_tokens", 0) or 0
        token_bound = vllm_config.scheduler_config.max_num_seqs * (1 + num_speculative_tokens)
        return num_tokens is not None and 0 < num_tokens <= token_bound
    return True


@contextmanager
def set_ascend_forward_context(
    attn_metadata: Any,
    vllm_config: VllmConfig,
    num_tokens: int = 0,
    num_tokens_across_dp: torch.Tensor | None = None,
    in_profile_run: bool = False,
    num_actual_tokens: int | None = None,
    aclgraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    batch_descriptor: BatchDescriptor | None = None,
    model_instance: torch.nn.Module = None,
    is_draft_model=False,
    skip_compiled: bool = False,
    max_tokens_across_pcp: int = 0,
    draft_attn_metadatas=None,
    device_metadata_executor=None,
):
    """A context manager that stores the current forward context,
    can be attention metadata, etc.
    We add some additional param into forward_context.

    Also publish the process-global current vLLM config for this forward so
    CustomOps (RMSNorm, rotary, Linear, MoE) can call get_current_vllm_config()
    from ``__init__`` when they are first created during eager prefill.
    ``set_current_vllm_config`` is a context manager and restores ``None`` on
    exit, so wrapping only ``load_model`` is not enough; pin it here instead of
    in the Worker.
    """
    forward_context_kwargs = {
        "attn_metadata": attn_metadata,
        "vllm_config": vllm_config,
        "num_tokens": num_tokens,
        "num_tokens_across_dp": num_tokens_across_dp,
        "cudagraph_runtime_mode": aclgraph_runtime_mode,
        "batch_descriptor": batch_descriptor,
        "skip_compiled": skip_compiled,
    }
    with set_current_vllm_config(vllm_config), set_forward_context(**forward_context_kwargs):
        forward_context = get_forward_context()
        forward_context.draft_attn_metadatas = draft_attn_metadatas
        forward_context.device_metadata_executor = device_metadata_executor

        from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method

        max_num_tokens = int(num_tokens_across_dp.max().item()) if num_tokens_across_dp is not None else num_tokens
        if is_draft_model:
            draft_model_config = getattr(vllm_config.speculative_config, "draft_model_config", None)
            draft_moe_quant_type = getattr(draft_model_config, "draft_moe_quant_type", QuantType.NONE)
        else:
            draft_moe_quant_type = QuantType.NONE
        moe_comm_type = select_moe_comm_method(
            max_num_tokens,
            vllm_config,
            is_draft_model=is_draft_model,
            draft_moe_quant_type=draft_moe_quant_type,
            cudagraph_runtime_mode=aclgraph_runtime_mode,
        )

        forward_context.moe_comm_type = moe_comm_type
        # A target and its drafter may own different expert shapes. Resolve
        # model-owned communication state before graph execution; legacy
        # models retain the original singleton implementation.
        model_comm_methods = getattr(model_instance, "moe_comm_methods", None)
        forward_context.moe_comm_method = (
            model_comm_methods[moe_comm_type] if model_comm_methods is not None else get_moe_comm_method(moe_comm_type)
        )
        forward_context.is_decode_only_node = _is_decode_only_node(vllm_config)
        forward_context.use_mega_moe = should_run_megamoe_for_batch(
            max_num_tokens, vllm_config, is_draft_model=is_draft_model
        )
        forward_context.draft_moe_quant_type = draft_moe_quant_type

        tp_world_size = get_tensor_model_parallel_world_size()

        forward_context.in_profile_run = in_profile_run

        # NOTE: This cannot be set using set_forward_context
        # due to multiple warmups before actual capturing
        forward_context.capturing = False

        # TODO: remove it when torch_npu.npu_mm_reduce_scatter_base supports tp_size >= 16.
        mmrs_fusion = tp_world_size <= 8

        forward_context.mmrs_fusion = mmrs_fusion
        forward_context.num_tokens = num_tokens
        # set this for rope forward_oot using
        forward_context.is_first_layer = True

        # set layer_idx to enable optimization features that depend on this information.
        # This is only applicable to models that contain these necessary attributes.
        forward_context.layer_idx = None
        if has_layer_idx(model_instance):
            forward_context.layer_idx = model_instance.model.start_layer

        forward_context.prefetch_mlp_gate_up_proj = False
        forward_context.prefetch_mlp_down_proj = False
        forward_context.model_instance = model_instance
        forward_context.is_draft_model = is_draft_model
        forward_context.is_draft_model_prefill = False

        if num_tokens is None and attn_metadata is not None:
            num_tokens = attn_metadata.num_actual_tokens

        dp_world_size = get_dp_group().world_size
        if dp_world_size > 1 and forward_context.dp_metadata is not None:
            dp_meta = forward_context.dp_metadata
            max_tokens_across_dp = dp_meta.num_tokens_across_dp_cpu.max().item()
        else:
            max_tokens_across_dp = num_tokens

        forward_context.max_tokens_across_dp = max_tokens_across_dp
        forward_context.max_tokens_across_pcp = max_tokens_across_pcp
        forward_context.padded_length = (
            math.ceil(max_tokens_across_dp / tp_world_size) * tp_world_size
            if max_tokens_across_dp is not None
            else None
        )

        if num_tokens is not None:
            if num_actual_tokens is None:
                num_actual_tokens = num_tokens
            # NOTE: token num which need to pad to when mc2
            forward_context.padded_num_tokens = math.ceil(max_tokens_across_dp / tp_world_size) * tp_world_size
            reserved_mc2_mask = get_mc2_mask()
            if reserved_mc2_mask is not None:
                mc2_mask = reserved_mc2_mask[: forward_context.padded_num_tokens]
                mc2_mask[:num_actual_tokens] = True
                mc2_mask[num_actual_tokens:] = False
                forward_context.mc2_mask = mc2_mask
        try:
            yield
        finally:
            pass


_mc2_tokens_capacity: int | None = None
_reserved_mc2_mask: torch.Tensor | None = None


def set_mc2_tokens_capacity(vllm_config, max_num_reqs, uniform_decode_query_len):
    global _mc2_tokens_capacity
    if _mc2_tokens_capacity is not None:
        return

    ascend_config = get_ascend_config()
    use_mega_moe = use_cann_megamoe(vllm_config)

    # MegaMoe cannot fall back to another communication method per forward:
    # its symmetric buffer is a collective, EP-group-wide allocation whose
    # shape must match on every rank, and it consumes MegaMoe-specific
    # weight layouts.  A buffer that is too small therefore fails hard
    # instead of degrading, so it must cover every batch shape the node can
    # run -- including the scheduler-sized profile batch and the local
    # prefill paths (recompute / fallback / preempt) that decode-only nodes
    # still execute.
    use_scheduler_capacity = ascend_config.enable_prefill_mc2 or use_mega_moe
    if use_scheduler_capacity:
        max_num_tokens = get_pcp_profile_num_tokens(
            vllm_config, vllm_config.scheduler_config.max_num_batched_tokens, max_num_reqs
        )
    elif vllm_config.compilation_config.cudagraph_capture_sizes:
        max_num_tokens = vllm_config.compilation_config.max_cudagraph_capture_size
        compilation_config = vllm_config.compilation_config
        decode_sizes = compilation_config.decode_cudagraph_capture_request_sizes
        if decode_sizes is not None:
            # Main's shared token union also includes independent one-token
            # draft graphs up to max_num_seqs (#63406). Keep the communication
            # threshold tied to target graphs: wider draft batches use the
            # existing ALLTOALL fallback instead of enlarging the MC2 profile.
            # This helper is only available with the split-grid main API.
            from vllm.config.compilation import decode_cudagraph_capture_shapes

            decode_max_tokens = min(
                vllm_config.scheduler_config.max_num_batched_tokens,
                compilation_config.max_decode_cudagraph_capture_tokens
                or vllm_config.scheduler_config.max_num_batched_tokens,
            )
            target_shapes = decode_cudagraph_capture_shapes(
                decode_sizes,
                vllm_config.get_decode_cudagraph_query_lens(uniform_decode_query_len),
                decode_max_tokens,
            )
            max_num_tokens = max(
                compilation_config.max_prefill_cudagraph_capture_tokens or 0,
                max((num_reqs * query_len for num_reqs, query_len in target_shapes), default=0),
            )
    else:
        max_num_tokens = max_num_reqs * uniform_decode_query_len
    tp_size = vllm_config.parallel_config.tensor_parallel_size

    # Use integer arithmetic for ceiling division.
    num_tokens_per_tp_rank = (max_num_tokens + tp_size - 1) // tp_size
    # keep the num_tokens_per_tp_rank less than fused_mc2 (mega_moe) tokens per rank limit
    if ascend_config.enable_fused_mc2:
        if use_mega_moe:
            num_tokens_per_tp_rank = min(num_tokens_per_tp_rank, _MEGA_MOE_TOKENS_PER_RANK_LIMIT)
        else:
            num_tokens_per_tp_rank = min(num_tokens_per_tp_rank, _DISPATCH_FFN_COMBINE_TOKENS_PER_RANK_LIMIT)

    # keep the num_tokens_per_tp_rank less than mc2 tokens per rank limit
    else:
        num_tokens_per_tp_rank = min(num_tokens_per_tp_rank, _MC2_TOKENS_PER_RANK_LIMIT)
    _mc2_tokens_capacity = num_tokens_per_tp_rank * tp_size


def get_mc2_tokens_capacity():
    return _mc2_tokens_capacity


def get_standard_mc2_capacity(tp_size: int):
    """Cap the configured token budget at ordinary MC2's per-rank limit."""
    capacity = get_mc2_tokens_capacity()
    if capacity is None:
        return None
    return min(capacity, _MC2_TOKENS_PER_RANK_LIMIT * tp_size)


def set_mc2_mask(vllm_config, device):
    global _reserved_mc2_mask
    if _reserved_mc2_mask is not None:
        return
    if is_moe_model(vllm_config):
        _reserved_mc2_mask = torch.zeros(
            vllm_config.scheduler_config.max_num_batched_tokens, dtype=torch.bool, device=device
        )
    else:
        _reserved_mc2_mask = None


def get_mc2_mask():
    return _reserved_mc2_mask


def _select_capacity_and_expert_density_moe_comm_method(
    num_tokens: int,
    vllm_config: VllmConfig,
    mc2_tokens_capacity: int,
    is_draft_model: bool = False,
    draft_moe_quant_type: QuantType = QuantType.NONE,
) -> MoECommType:
    # Large batches bypass both MegaMoE and dispatch_ffn_combine
    # and fall back to the standard MC2/ALLGATHER policy.
    if use_cann_megamoe(vllm_config, is_draft_model=is_draft_model):
        if should_run_megamoe_for_batch(num_tokens, vllm_config, is_draft_model=is_draft_model):
            return MoECommType.FUSED_MC2
    elif get_ascend_config().enable_fused_mc2 == 1 and get_ep_group().world_size <= 32:
        return MoECommType.FUSED_MC2
    num_experts = vllm_config.model_config.get_num_experts()
    ep_world_size = (
        vllm_config.parallel_config.world_size_across_dp // vllm_config.parallel_config.pipeline_parallel_size
    )
    num_experts_per_device = num_experts // ep_world_size
    if (
        num_experts_per_device <= 24
        and ep_world_size >= 16
        and (num_tokens is None or num_tokens <= mc2_tokens_capacity)
    ):
        return MoECommType.MC2
    return MoECommType.ALLGATHER


def _select_fused_or_capacity_moe_comm_method(
    num_tokens: int,
    vllm_config: VllmConfig,
    mc2_tokens_capacity: int,
    is_draft_model: bool = False,
    draft_moe_quant_type: QuantType = QuantType.NONE,
) -> MoECommType:
    if use_cann_megamoe(vllm_config, is_draft_model=is_draft_model):
        return MoECommType.FUSED_MC2
    if get_ascend_config().enable_fused_mc2 == 1 and get_ep_group().world_size <= 32:
        return MoECommType.FUSED_MC2

    if num_tokens is None or num_tokens <= mc2_tokens_capacity:
        return MoECommType.MC2

    return MoECommType.ALLTOALL


def _select_capacity_and_world_size_moe_comm_method(
    num_tokens: int,
    vllm_config: VllmConfig,
    mc2_tokens_capacity: int,
    is_draft_model: bool = False,
    draft_moe_quant_type: QuantType = QuantType.NONE,
) -> MoECommType:
    if get_ascend_config().enable_fused_mc2 == 1:
        if is_mega_moe_supported():
            if is_draft_model and draft_moe_quant_type not in A5_SUPPORT_MEGA_MOE_QUANT_TYPES:
                # The A5 mega moe (FUSED_MC2) operator only supports a subset of
                # quantized weight layouts. An unquantized (or unsupported-quantized)
                # MTP draft MoE layer must skip FUSED_MC2 and fall through to the
                # original MoE path (MC2/ALLGATHER/ALLTOALL) below.
                pass
            else:
                return MoECommType.FUSED_MC2
    model_config = _moe_routing_model_config(vllm_config, is_draft_model) or vllm_config.model_config
    text_config = model_config.hf_text_config
    num_experts_per_tok = getattr(
        text_config,
        "num_experts_per_tok",
        getattr(text_config, "num_experts_per_token", None) or getattr(text_config, "top_k_experts", 1),
    )
    # The EP group spans DP x PCP x TP ranks and never includes PP (each PP
    # stage owns different layers), so divide out pipeline_parallel_size to get
    # the real EP group size.
    ep_world_size = (
        vllm_config.parallel_config.world_size_across_dp // vllm_config.parallel_config.pipeline_parallel_size
    )
    if (num_tokens is None or num_tokens <= mc2_tokens_capacity) and ep_world_size > 1:
        return MoECommType.MC2
    if ep_world_size <= num_experts_per_tok:
        return MoECommType.ALLGATHER
    return MoECommType.ALLTOALL


_MOE_COMM_SELECTORS = {
    MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY: _select_capacity_and_expert_density_moe_comm_method,
    MoECommPolicy.FUSED_OR_CAPACITY: _select_fused_or_capacity_moe_comm_method,
    MoECommPolicy.CAPACITY_AND_WORLD_SIZE: _select_capacity_and_world_size_moe_comm_method,
}


def select_moe_comm_method(
    num_tokens: int,
    vllm_config: VllmConfig,
    is_draft_model: bool = False,
    draft_moe_quant_type: QuantType = QuantType.NONE,
    cudagraph_runtime_mode: CUDAGraphMode | None = None,
    *,
    deepgemm_mega_moe: bool | None = None,
) -> MoECommType | None:
    """Select the MoE communication method from the active hardware policy,
    parallel settings, and token count.

    Args:
        num_tokens (int): The number of tokens in the current batch.
        vllm_config (VllmConfig): Runtime configuration for the model.
        is_draft_model (bool): Whether the model runs in MTP mode.
        draft_moe_quant_type (QuantType): Quantization type of the draft MoE experts.
        cudagraph_runtime_mode: Graph mode for this forward, or None for an out-of-forward policy query.
        deepgemm_mega_moe: Layer setup decision, or None for the model's default route.
    Returns:
        MoECommType | None: The selected MoE communication method.
    """
    speculative_config = getattr(vllm_config, "speculative_config", None) if is_draft_model else None
    if getattr(speculative_config, "draft_model_config", None) is not None:
        is_moe = is_drafter_moe_model(vllm_config)
    else:
        is_moe = is_moe_model(vllm_config)
    if not is_moe:
        return None

    mc2_tokens_capacity = get_standard_mc2_capacity(vllm_config.parallel_config.tensor_parallel_size)
    moe_comm_policy = get_current_hardware_profile().moe_comm_policy
    if deepgemm_mega_moe is None and moe_comm_policy is MoECommPolicy.CAPACITY_AND_WORLD_SIZE:
        layers = _deepgemm_moe_layers(_moe_routing_model_config(vllm_config, is_draft_model))
        deepgemm_mega_moe = bool(layers) and all(layers.values())
    lora_config = getattr(vllm_config, "lora_config", None)
    if not vllm_config.parallel_config.enable_expert_parallel or get_ep_group().world_size == 1:
        moe_comm_type = MoECommType.ALLGATHER
    elif lora_config is not None:
        if requires_per_route_post_gemm2(vllm_config, is_draft_model):
            raise NotImplementedError(
                "LoRA with expert parallelism is unsupported for per-route post-GEMM2 normalization."
            )
        # vLLM 0.34 and draft multi-step decode pass NONE while recording
        # FULL graphs. Only the recording stream captures AlltoAllV's host wait.
        full_graph = cudagraph_runtime_mode == CUDAGraphMode.FULL or (
            cudagraph_runtime_mode == CUDAGraphMode.NONE and torch.npu.is_current_stream_capturing()
        )
        # MC2 and FusedMC2 lack the routed expert LoRA hooks.
        moe_comm_type = MoECommType.ALLGATHER if full_graph else MoECommType.ALLTOALL
    elif moe_comm_policy is MoECommPolicy.ALLGATHER or requires_per_route_post_gemm2(vllm_config, is_draft_model):
        # Per-route finalization uses the all-gather routing metadata.
        moe_comm_type = MoECommType.ALLGATHER
    elif moe_comm_policy is MoECommPolicy.CAPACITY_AND_WORLD_SIZE and deepgemm_mega_moe:
        moe_comm_type = MoECommType.FUSED_MC2
    else:
        moe_comm_type = _MOE_COMM_SELECTORS[moe_comm_policy](
            num_tokens,
            vllm_config,
            mc2_tokens_capacity,
            is_draft_model,
            draft_moe_quant_type,
        )
    logger.debug(
        "MoE comm method selected: policy=%s, method=%s, num_tokens=%d, mc2_capacity=%s, "
        "is_draft_model=%s, draft_moe_quant_type=%r",
        moe_comm_policy,
        moe_comm_type,
        num_tokens,
        mc2_tokens_capacity,
        is_draft_model,
        draft_moe_quant_type,
    )
    return moe_comm_type


def _moe_routing_model_config(vllm_config: VllmConfig, is_draft_model: bool):
    spec = getattr(vllm_config, "speculative_config", None) if is_draft_model else None
    if spec is not None:
        return getattr(spec, "draft_model_config", None)
    return getattr(vllm_config, "model_config", None)


def _deepgemm_moe_layers(model_config) -> dict[str, bool]:
    return getattr(model_config, "__dict__", {}).get("deepgemm_moe_layers", {})


def select_target_moe_comm_routes(
    num_tokens: int, vllm_config: VllmConfig, cudagraph_runtime_mode: CUDAGraphMode | None = None
) -> tuple[MoECommType | None, dict[str, MoECommType | None]]:
    """Use the regular batch route for unpacked layers of a mixed target."""
    layers = _deepgemm_moe_layers(_moe_routing_model_config(vllm_config, is_draft_model=False))
    all_packed = bool(layers) and all(layers.values())
    route = select_moe_comm_method(
        num_tokens, vllm_config, cudagraph_runtime_mode=cudagraph_runtime_mode, deepgemm_mega_moe=all_packed
    )
    if all_packed or not any(layers.values()):
        return route, {}
    packed_route = select_moe_comm_method(
        num_tokens, vllm_config, cudagraph_runtime_mode=cudagraph_runtime_mode, deepgemm_mega_moe=True
    )
    return route, {name: packed_route for name, enabled in layers.items() if enabled}


def select_draft_moe_comm_routes(
    num_tokens: int, vllm_config: VllmConfig, cudagraph_runtime_mode: CUDAGraphMode | None = None
) -> tuple[MoECommType | None, dict[str, MoECommType | None]]:
    """Group layers by both final quantization and the backend chosen at setup."""
    model_config = _moe_routing_model_config(vllm_config, is_draft_model=True)
    layers = getattr(model_config, "draft_moe_quant_types", {})
    deepgemm = _deepgemm_moe_layers(model_config)

    def select(quant_type: QuantType, enabled: bool | None) -> MoECommType | None:
        return select_moe_comm_method(
            num_tokens,
            vllm_config,
            is_draft_model=True,
            draft_moe_quant_type=quant_type,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            deepgemm_mega_moe=enabled,
        )

    if not layers:
        return select(getattr(model_config, "draft_moe_quant_type", QuantType.NONE), None), {}
    layouts = {name: (quant, deepgemm.get(name, False)) for name, quant in layers.items()}
    unique = set(layouts.values())
    if len(unique) == 1:
        return select(*next(iter(unique))), {}
    default_route = select(QuantType.NONE, False)
    if not get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_MXFP):
        return default_route, {}
    routes = {layout: select(*layout) for layout in unique}
    return default_route, {name: routes[layout] for name, layout in layouts.items()}


_MOE_LAYER_NAME: ContextVar[str | None] = ContextVar("_MOE_LAYER_NAME", default=None)


@contextmanager
def bind_draft_moe_layer(layer_name: str):
    """Expose the preselected route to nested expert helpers for this layer."""
    token = _MOE_LAYER_NAME.set(layer_name)
    try:
        yield
    finally:
        _MOE_LAYER_NAME.reset(token)


def get_moe_comm_type_for_layer(context, layer_name: str | None) -> MoECommType | None:
    routes = getattr(context, "draft_moe_comm_types", None)
    if routes and layer_name in routes:
        return routes[layer_name]
    return context.moe_comm_type


class _ExtraForwardContextProxy:
    """Unified forward-context access for the Model Runner V2 pipeline."""

    extra_attrs = (
        "capturing",
        "moe_comm_type",
        "moe_comm_method",
        "draft_moe_comm_types",
        "is_decode_only_node",
        "use_mega_moe",
        "mmrs_fusion",
        "num_tokens",
        "padded_length",
        "num_tokens_across_dp",
        "mc2_mask",
        "is_draft_model",
        "is_draft_model_prefill",
        "draft_moe_quant_type",
        "prefetch_mlp_gate_up_proj",
        "prefetch_mlp_down_proj",
        "model_instance",
        "layer_idx",
        "max_tokens_across_dp",
        "max_tokens_across_pcp",
        "num_accept_tokens",
        "in_profile_run",
        "padded_num_tokens",
    )

    def check_extra_attr(self, name: str):
        if name not in self.extra_attrs:
            raise AttributeError(
                f"{name} is not extra forward context attribute, "
                "please get/set it from vllm's _forward_context directly."
            )

    @staticmethod
    def _ctx():
        return get_forward_context()

    def __getattr__(self, name: str) -> Any:
        self.check_extra_attr(name)
        ctx = self._ctx()
        if name == "moe_comm_type" and ctx.additional_kwargs.get("draft_moe_comm_types"):
            layer_name = _MOE_LAYER_NAME.get()
            if layer_name is not None:
                return ctx.additional_kwargs["draft_moe_comm_types"][layer_name]
        # Unset known extras default to None so optional flags can be read
        # with truthiness checks before the V2 path populates them.
        return ctx.additional_kwargs.get(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self.check_extra_attr(name)
        ctx = self._ctx()
        ctx.additional_kwargs[name] = value


# usage: from vllm_ascend.ascend_forward_context import _EXTRA_CTX
_EXTRA_CTX = _ExtraForwardContextProxy()
