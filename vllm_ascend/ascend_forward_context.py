import math
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from enum import Enum
from typing import Any, TypeGuard

import torch
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config_or_none, set_current_vllm_config
from vllm.distributed import get_dp_group, get_ep_group, get_tensor_model_parallel_world_size
from vllm.forward_context import (
    BatchDescriptor,
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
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
_SINGLE_NODE_ALLGATHER_MAX_EP_SIZE = 8
_SINGLE_NODE_LORA_ALLGATHER_MAX_TOKENS = 4096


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


def use_cann_megamoe(vllm_config: VllmConfig, *, is_draft_model: bool = False) -> bool:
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
        and 1 < get_ep_group().world_size <= 64
        and getattr(vllm_config, "lora_config", None) is None
        and not requires_per_route_post_gemm2(vllm_config, is_draft_model)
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


def _is_positive_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _get_model_num_experts(model_config: Any) -> int | None:
    get_num_experts = getattr(model_config, "get_num_experts", None)
    if callable(get_num_experts):
        num_experts = get_num_experts()
        if _is_positive_int(num_experts):
            return num_experts
    return None


def _get_model_top_k(model_config: Any) -> int | None:
    get_top_k = getattr(model_config, "get_num_experts_per_tok", None)
    if callable(get_top_k):
        value = get_top_k()
        if _is_positive_int(value):
            return value
    text_config = getattr(model_config, "hf_text_config", None)
    if text_config is None:
        return None
    for attr in ("num_experts_per_tok", "num_experts_per_token", "top_k_experts", "moe_k"):
        value = getattr(text_config, attr, None)
        if _is_positive_int(value):
            return value
    return None


def _is_non_negative_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_single_node_ep_group(vllm_config: VllmConfig, ep_group: Any, tp_size: int) -> bool:
    local_world_size = getattr(vllm_config.parallel_config, "local_world_size", None)
    if not _is_positive_int(local_world_size) or local_world_size < tp_size:
        return False
    ep_ranks = getattr(ep_group, "ranks", None)
    if not isinstance(ep_ranks, (list, tuple)) or len(ep_ranks) != tp_size:
        return False
    if not all(_is_non_negative_int(rank) for rank in ep_ranks):
        return False
    return len({rank // local_world_size for rank in ep_ranks}) == 1


def _is_linear_expert_map(
    owner: Any,
    expert_map: Any,
    ep_rank: int,
    num_experts: int,
    num_local_experts: int,
) -> bool:
    if expert_map is None:
        return False
    first_expert = ep_rank * num_local_experts
    last_expert = first_expert + num_local_experts
    if isinstance(expert_map, torch.Tensor):
        if expert_map.ndim != 1 or expert_map.numel() != num_experts:
            return False
        cache_key = (id(expert_map), getattr(expert_map, "_version", -1), ep_rank, num_experts, num_local_experts)
        cached = getattr(owner, "_allgather_linear_expert_map_cache", None)
        if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == cache_key:
            return bool(cached[1])
        if expert_map.device.type != "cpu" and torch.npu.is_current_stream_capturing():
            return False
        values = expert_map.detach().cpu().tolist()
        is_linear = values == [
            idx - first_expert if first_expert <= idx < last_expert else -1 for idx in range(num_experts)
        ]
        with suppress(AttributeError, TypeError):
            owner._allgather_linear_expert_map_cache = (cache_key, is_linear)
        return is_linear
    if isinstance(expert_map, (list, tuple)):
        if len(expert_map) != num_experts:
            return False
        return list(expert_map) == [
            idx - first_expert if first_expert <= idx < last_expert else -1 for idx in range(num_experts)
        ]
    return False


def _has_unsupported_allgather_moe_layers(vllm_config: VllmConfig, ep_group: Any, tp_size: int) -> bool:
    """Reject MoE layer layouts incompatible with non-SP AllGather dispatch.

    Guards against sequence-parallel layers (config- or model-forced),
    input-weighted routing (TokenDispatcherWithAllGather unpermute would apply
    router weights a second time), missing or non-linear expert ownership
    metadata, redundant experts, and target/draft registry key aliasing with
    different top-k widths.
    """
    if getattr(vllm_config.parallel_config, "use_sequence_parallel_moe", False):
        return True

    model_configs: list[Any] = [getattr(vllm_config, "model_config", None)]
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is not None:
        # Standalone AR drafting reserves extra correction slots per request,
        # which lets upstream GPUModelRunner._dummy_run truncate capacity-sized
        # profiling below reachable single-request AllGather batches.
        draft_slots = getattr(
            getattr(speculative_config, "speculator_config", None),
            "max_num_new_slots_for_drafting",
            None,
        )
        if draft_slots is None:
            draft_slots = getattr(speculative_config, "max_num_new_slots_for_drafting", 0)
        if _is_positive_int(draft_slots):
            return True
        model_configs.extend(
            (
                getattr(speculative_config, "target_model_config", None),
                getattr(speculative_config, "draft_model_config", None),
            )
        )
    topk_by_num_experts: dict[int, int] = {}
    for model_config in model_configs:
        num_experts = _get_model_num_experts(model_config)
        if num_experts is None:
            continue
        if num_experts % tp_size != 0:
            return True
        top_k = _get_model_top_k(model_config)
        if top_k is not None:
            prev_top_k = topk_by_num_experts.get(num_experts)
            if prev_top_k is not None and prev_top_k != top_k:
                return True
            topk_by_num_experts[num_experts] = top_k

    compilation_config = getattr(vllm_config, "compilation_config", None)
    static_ctx = getattr(compilation_config, "static_forward_context", None)
    moe_layers = getattr(compilation_config, "static_all_moe_layers", None)
    if not isinstance(static_ctx, dict) or not moe_layers:
        return True

    ep_rank_default = getattr(ep_group, "rank_in_group", None)
    topk_by_comm_key: dict[tuple[int, int, int], int] = {}
    for name in moe_layers:
        layer = static_ctx.get(name)
        if layer is None:
            return True
        routed = getattr(layer, "routed_experts", None) or layer
        if (
            getattr(layer, "apply_router_weight_on_input", False)
            or getattr(routed, "apply_router_weight_on_input", False)
            or getattr(layer, "enable_eplb", False)
            or getattr(routed, "enable_eplb", False)
            or getattr(getattr(layer, "router", None), "eplb_state", None) is not None
            or getattr(getattr(routed, "router", None), "eplb_state", None) is not None
            or bool(getattr(layer, "global_redundant_expert_num", 0))
            or bool(getattr(routed, "global_redundant_expert_num", 0))
            or getattr(layer, "_static_logical_to_local_slot", None) is not None
            or getattr(routed, "_static_logical_to_local_slot", None) is not None
        ):
            return True
        moe_config = getattr(layer, "moe_config", None) or getattr(routed, "moe_config", None)
        if moe_config is None:
            return True
        if getattr(moe_config, "is_sequence_parallel", False):
            return True
        num_experts = getattr(moe_config, "num_experts", None)
        num_local_experts = getattr(moe_config, "num_local_experts", None)
        if (
            not _is_positive_int(num_experts)
            or not _is_positive_int(num_local_experts)
            or num_experts % tp_size != 0
            or num_local_experts * tp_size != num_experts
        ):
            return True
        ep_rank = getattr(moe_config, "ep_rank", None)
        if (
            not _is_non_negative_int(ep_rank)
            or ep_rank >= tp_size
            or not _is_non_negative_int(ep_rank_default)
            or ep_rank != ep_rank_default
        ):
            return True
        expert_map = getattr(routed, "ascend_expert_map", None)
        if expert_map is None:
            expert_map = getattr(routed, "_expert_map", None)
        if expert_map is None:
            expert_map = getattr(layer, "ascend_expert_map", None)
        if expert_map is None:
            expert_map = getattr(layer, "_expert_map", None)
        if not _is_linear_expert_map(routed, expert_map, ep_rank, num_experts, num_local_experts):
            return True
        top_k = getattr(moe_config, "experts_per_token", None)
        if _is_positive_int(top_k):
            comm_key = (
                int(num_experts),
                int(num_local_experts),
                int(bool(getattr(moe_config, "deepgemm_mega_moe", False))),
            )
            prev_top_k = topk_by_comm_key.get(comm_key)
            if prev_top_k is not None and prev_top_k != top_k:
                return True
            topk_by_comm_key[comm_key] = top_k
    return False


def _should_use_single_node_allgather(vllm_config: VllmConfig) -> bool:
    """Use AllGather when EP coincides with a single-node non-SP TP group of size <= 8 (DP=1, PCP=1).

    In this topology (standard single-node Atlas A3 layout), every EP rank
    already holds identical full-batch inputs, so AllGather avoids
    prepare/finalize collectives and replaces MC2's dispatch, combine, routed
    TP AllGather, and separate shared-expert TP AllReduce with a single fused
    TP AllReduce.
    """
    parallel_config = vllm_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    if (
        getattr(parallel_config, "data_parallel_size", 1) != 1
        or getattr(parallel_config, "prefill_context_parallel_size", 1) != 1
        or not (1 < tp_size <= _SINGLE_NODE_ALLGATHER_MAX_EP_SIZE)
    ):
        return False
    ep_group = get_ep_group()
    ascend_config = get_ascend_config()
    return (
        ep_group.world_size == tp_size
        and _is_single_node_ep_group(vllm_config, ep_group, tp_size)
        and not getattr(parallel_config, "enable_eplb", False)
        and not getattr(parallel_config, "enable_fault_tolerance", False)
        and not getattr(ascend_config, "mix_placement", False)
        and not getattr(ascend_config, "enable_prefill_mc2", False)
        and not getattr(ascend_config, "mc2_comm_alg", "")
        and not getattr(ascend_config, "enable_shared_expert_dp", False)
        and getattr(parallel_config, "expert_placement_strategy", "linear") == "linear"
        and not _has_unsupported_allgather_moe_layers(vllm_config, ep_group, tp_size)
    )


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
        if _should_use_single_node_allgather(vllm_config):
            return MoECommType.ALLGATHER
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
        # On single-node non-SP Atlas A3 (DP=1, PCP=1, TP=EP<=8), eager batches
        # within the AllGather HBM token bound also use AllGather to avoid
        # AlltoAllV's per-layer host synchronization.
        eager_allgather = (
            cudagraph_runtime_mode != CUDAGraphMode.PIECEWISE
            and (num_tokens is None or num_tokens <= _SINGLE_NODE_LORA_ALLGATHER_MAX_TOKENS)
            and _should_use_single_node_allgather(vllm_config)
        )
        moe_comm_type = MoECommType.ALLGATHER if (full_graph or eager_allgather) else MoECommType.ALLTOALL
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
        "loop_pass",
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


@contextmanager
def loop_pass(index: int) -> Iterator[None]:
    """Expose the current replay to EPLB within this forward only."""
    if not is_forward_context_available():
        yield
        return
    previous = _EXTRA_CTX.loop_pass
    _EXTRA_CTX.loop_pass = index
    try:
        yield
    finally:
        _EXTRA_CTX.loop_pass = previous


def current_loop_pass() -> int | None:
    """Return the loop replay in progress, or ``None`` outside a loop block."""
    if not is_forward_context_available():
        return None
    return _EXTRA_CTX.loop_pass
