import math
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig, set_current_vllm_config
from vllm.distributed import get_dp_group, get_ep_group, get_tensor_model_parallel_world_size
from vllm.forward_context import BatchDescriptor, get_forward_context, set_forward_context
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config, is_mega_moe_decode_only, is_mega_moe_supported
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    MoECommPolicy,
    get_current_hardware_profile,
)
from vllm_ascend.quantization.quant_type import A5_SUPPORT_MEGA_MOE_QUANT_TYPES, QuantType
from vllm_ascend.utils import (
    get_pcp_profile_num_tokens,
    has_layer_idx,
    is_moe_model,
)


class MoECommType(Enum):
    ALLGATHER = 0
    MC2 = 1
    ALLTOALL = 2
    FUSED_MC2 = 3


_MRV2_IN_PROFILE_RUN: ContextVar[bool] = ContextVar("_MRV2_IN_PROFILE_RUN", default=False)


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


def use_cann_megamoe(vllm_config: VllmConfig) -> bool:
    # TODO: drop the EP-size guard when MegaMoe supports larger EP sizes.
    return (
        is_mega_moe_supported()
        and get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE)
        and get_ascend_config().enable_fused_mc2 == 1
        and is_moe_model(vllm_config)
        and vllm_config.parallel_config.enable_expert_parallel
        and 1 < get_ep_group().world_size <= 64
        and getattr(vllm_config, "lora_config", None) is None
    )


def _mega_moe_decode_token_bound(vllm_config: VllmConfig) -> int:
    """Upper bound of the token count of a pure decode step, rank-invariant.

    Decode emits at most ``1 + num_speculative_tokens`` queries per running
    sequence, so ``max_num_seqs * (1 + num_speculative_tokens)`` bounds the
    batch. The value depends only on compile-time config, which keeps every
    EP/DP rank on the same side of the gate for the same batch.
    """
    speculative_config = getattr(vllm_config, "speculative_config", None)
    num_speculative_tokens = 0
    if speculative_config is not None:
        num_speculative_tokens = int(getattr(speculative_config, "num_speculative_tokens", 0) or 0)
    return int(vllm_config.scheduler_config.max_num_seqs) * (1 + num_speculative_tokens)


def _read_attn_batch_split(attn_metadata: Any) -> tuple[int, int | None] | None:
    """Return (num_prefills, num_decodes) when the metadata exposes host counts."""
    if attn_metadata is None:
        return None
    metadata_values = attn_metadata.values() if isinstance(attn_metadata, dict) else [attn_metadata]
    for metadata in metadata_values:
        num_prefills = getattr(metadata, "num_prefills", None)
        num_decodes = getattr(metadata, "num_decodes", None)
        # Accept only host scalars: converting a device tensor here would sync.
        if isinstance(num_prefills, int) and not isinstance(num_prefills, bool):
            if isinstance(num_decodes, int) and not isinstance(num_decodes, bool):
                return num_prefills, num_decodes
            return num_prefills, None
    return None


def detect_decode_batch(
    attn_metadata: Any,
    batch_descriptor: BatchDescriptor | None,
    cudagraph_runtime_mode: CUDAGraphMode | None,
) -> bool | None:
    """Best-effort "is this a pure decode step" signal for the current batch.

    Returns None when the step type cannot be determined from the available
    inputs; callers then fall back to a token-count bound. Preference order:

    1. attention metadata request split (num_prefills / num_decodes);
    2. graph mode: FULL is the decode graph, PIECEWISE is prefill;
    3. the runner's ``batch_descriptor.uniform_decode`` — last because
       speculative decode with a variable accepted-token count reports False
       even though the step is a decode step.
    """
    result: bool | None = None
    reason = "no signal"
    split = _read_attn_batch_split(attn_metadata)
    if split is not None:
        num_prefills, num_decodes = split
        if num_prefills > 0:
            result, reason = False, f"attn num_prefills={num_prefills}"
        elif num_decodes is None:
            result, reason = True, "attn num_prefills=0 (decode count unavailable)"
        elif num_decodes > 0:
            result, reason = True, f"attn num_decodes={num_decodes}"
    if result is None and cudagraph_runtime_mode is not None:
        if cudagraph_runtime_mode == CUDAGraphMode.FULL:
            result, reason = True, "cudagraph FULL (decode graph)"
        elif cudagraph_runtime_mode != CUDAGraphMode.NONE:
            result, reason = False, f"cudagraph {cudagraph_runtime_mode} (prefill graph)"
    if result is None and batch_descriptor is not None:
        uniform_decode = getattr(batch_descriptor, "uniform_decode", None)
        if uniform_decode is not None:
            result, reason = bool(uniform_decode), f"batch_descriptor.uniform_decode={bool(uniform_decode)}"
    # Keep this at DEBUG: it runs once per forward. VLLM_LOGGING_LEVEL=DEBUG
    # makes the MoE decode/prefill decision auditable.
    logger.debug("MegaMoe decode-batch detection: %s -> %s", reason, result)
    return result


def use_cann_megamoe_for_batch(
    num_tokens: int | None,
    vllm_config: VllmConfig,
    is_decode_batch: bool | None = None,
) -> bool:
    """Whether MegaMoe runs for *this* batch.

    ``use_cann_megamoe`` answers "were the weights prepared for MegaMoe", which
    is decided once at load time. A2/A3 run the fused operator only on decode
    steps and keep the non-fused MC2/ALLGATHER path for prefill, so both weight
    layouts must exist (see the quant methods'
    ``process_weights_after_loading``). A5 keeps the fused operator for every
    batch because its MXFP weight layout is not retained.
    """
    if not use_cann_megamoe(vllm_config):
        return False
    if not is_mega_moe_decode_only():
        return True
    if is_decode_batch is None:
        # No step-type signal at this call site: fall back to the config-derived
        # decode-size bound. The forward path always passes an explicit value.
        if num_tokens is None or int(num_tokens) <= 0:
            return False
        is_decode_batch = int(num_tokens) <= _mega_moe_decode_token_bound(vllm_config)
    if not is_decode_batch:
        logger.info_once("MegaMoe decode-only: prefill batches use the non-fused MC2/ALLGATHER path.")
        return False
    logger.info_once("MegaMoe decode-only: decode batches use the CANN MegaMoe operator.")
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
    has_sinks=False,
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
        is_decode_batch = detect_decode_batch(attn_metadata, batch_descriptor, aclgraph_runtime_mode)
        moe_comm_type = select_moe_comm_method(
            max_num_tokens,
            vllm_config,
            is_draft_model=is_draft_model,
            draft_moe_quant_type=draft_moe_quant_type,
            is_decode_batch=is_decode_batch,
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
        forward_context.use_mega_moe = use_cann_megamoe_for_batch(max_num_tokens, vllm_config, is_decode_batch)
        forward_context.draft_moe_quant_type = draft_moe_quant_type

        tp_world_size = get_tensor_model_parallel_world_size()

        forward_context.in_profile_run = in_profile_run

        # NOTE: This cannot be set using set_forward_context
        # due to multiple warmups before actual capturing
        forward_context.capturing = False

        # TODO: remove it when fia merge in fiav2
        forward_context.sinks = has_sinks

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

    # Shared-expert MegaMoe also handles scheduler-sized profile runs on
    # decode-only nodes, so its symmetric buffer must cover the profile batch.
    use_scheduler_capacity = ascend_config.enable_prefill_mc2 or (
        use_mega_moe and (not _is_decode_only_node(vllm_config) or ascend_config.megamoe_shared_expert_fusion)
    )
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
    is_decode_batch: bool | None = None,
) -> MoECommType:
    # enable_fused_mc2 (1/2/3) opts into the fused path: w4a8/w8a8 weight prep
    # builds the per-expert MegaMoe lists whenever use_cann_megamoe() holds.
    # On A5 the standard weights are dropped, so the selector must not fall
    # through to MC2/ALLGATHER — the non-fused MLP path reads layer.w13_weight
    # and would crash. On A2/A3 decode-only both layouts are kept and this gate
    # only decides which operator runs the batch. MegaMoe vs
    # dispatch_ffn_combine is decided inside FusedMC2CommImpl by
    # _EXTRA_CTX.use_mega_moe.
    if use_cann_megamoe_for_batch(num_tokens, vllm_config, is_decode_batch):
        return MoECommType.FUSED_MC2
    # Plain dispatch_ffn_combine (enable_fused_mc2=1 without MegaMoe weights).
    # When MegaMoe weights were prepared but this batch is prefill, skip it:
    # the fused op cannot read the retained per-expert MegaMoe layout.
    if (
        get_ascend_config().enable_fused_mc2 == 1
        and not use_cann_megamoe(vllm_config)
        and get_ep_group().world_size <= 32
    ):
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
    is_decode_batch: bool | None = None,
) -> MoECommType:
    if use_cann_megamoe_for_batch(num_tokens, vllm_config, is_decode_batch):
        return MoECommType.FUSED_MC2
    # Plain dispatch_ffn_combine (enable_fused_mc2=1 without MegaMoe weights).
    # When MegaMoe weights were prepared but this batch is prefill, skip it:
    # the fused op cannot read the retained per-expert MegaMoe layout.
    if (
        get_ascend_config().enable_fused_mc2 == 1
        and not use_cann_megamoe(vllm_config)
        and get_ep_group().world_size <= 32
    ):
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
    is_decode_batch: bool | None = None,
) -> MoECommType:
    if get_ascend_config().enable_fused_mc2 == 1:
        if is_mega_moe_supported():
            if is_draft_model and draft_moe_quant_type not in A5_SUPPORT_MEGA_MOE_QUANT_TYPES:
                # The A5 mega moe (FUSED_MC2) operator only supports a subset of
                # quantized weight layouts. An unquantized (or unsupported-quantized)
                # MTP draft MoE layer must skip FUSED_MC2 and fall through to the
                # original MoE path (MC2/ALLGATHER/ALLTOALL) below.
                pass
            elif use_cann_megamoe_for_batch(num_tokens, vllm_config, is_decode_batch):
                return MoECommType.FUSED_MC2
    num_experts_per_tok = getattr(
        vllm_config.model_config.hf_text_config,
        "num_experts_per_tok",
        getattr(vllm_config.model_config.hf_text_config, "top_k_experts", 1),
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
    is_decode_batch: bool | None = None,
) -> MoECommType | None:
    """Select the MoE communication method from the active hardware policy,
    parallel settings, and token count.

    Args:
        num_tokens (int): The number of tokens in the current batch.
        vllm_config (VllmConfig): Runtime configuration for the model.
        is_draft_model (bool): Whether the model runs in MTP mode.
        draft_moe_quant_type (QuantType): The draft model's MoE quantization
            type, used on A5 to decide whether the draft can use mega moe.
        is_decode_batch (bool | None): Whether this batch is a pure decode
            step, from detect_decode_batch(). None falls back to a token-count
            bound on decode-only hardware.
    Returns:
        MoECommType | None: The selected MoE communication method.
    """
    if not is_moe_model(vllm_config):
        return None

    mc2_tokens_capacity = get_mc2_tokens_capacity()
    moe_comm_policy = get_current_hardware_profile().moe_comm_policy
    lora_config = getattr(vllm_config, "lora_config", None)
    if not vllm_config.parallel_config.enable_expert_parallel or get_ep_group().world_size == 1:
        moe_comm_type = MoECommType.ALLGATHER
    elif lora_config is not None and vllm_config.parallel_config.enable_expert_parallel:
        # LoRA + EP requires AlltoAll because the MC2/FusedMC2 paths
        # Ascend MoE LoRA cannot patch FusedMC2 path for dispatch_ffn_combine/mega_moe
        # is a single fused C++ op. This covers both normal model
        # forward and _dummy_run during profile_run.
        moe_comm_type = MoECommType.ALLTOALL
    elif moe_comm_policy is MoECommPolicy.ALLGATHER:
        moe_comm_type = MoECommType.ALLGATHER
    else:
        moe_comm_type = _MOE_COMM_SELECTORS[moe_comm_policy](
            num_tokens,
            vllm_config,
            mc2_tokens_capacity,
            is_draft_model,
            draft_moe_quant_type,
            is_decode_batch,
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


class _ExtraForwardContextProxy:
    """Unified forward-context access for the Model Runner V2 pipeline."""

    extra_attrs = (
        "capturing",
        "moe_comm_type",
        "moe_comm_method",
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
        "sinks",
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
        # Unset known extras default to None so optional flags (e.g. `sinks`)
        # can be read with truthiness checks before the V2 path populates them.
        return ctx.additional_kwargs.get(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self.check_extra_attr(name)
        ctx = self._ctx()
        ctx.additional_kwargs[name] = value


# usage: from vllm_ascend.ascend_forward_context import _EXTRA_CTX
_EXTRA_CTX = _ExtraForwardContextProxy()
