# 🕒 v3 · 2026-12-08 22:07 · dsh-agent ｜ 变更：r36：C003 只在 dict 层比对（传 attn_dict_id/attn_dict_type，不再跨类型比 metadata id） ｜ 上一版：v2 · 2026-12-08 20:12

import importlib.util
import math
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Any

import torch
import vllm.envs as envs_vllm
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_dp_group, get_ep_group, get_tensor_model_parallel_world_size
from vllm.forward_context import BatchDescriptor, DPMetadata, ForwardContext, get_forward_context, set_forward_context
from vllm.v1.worker.ubatch_utils import UBatchSlices
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.utils import (
    AscendDeviceType,
    enable_sp,
    get_ascend_device_type,
    has_layer_idx,
    is_drafter_moe_model,
    is_moe_model,
)


class MoECommType(Enum):
    ALLGATHER = 0
    MC2 = 1
    ALLTOALL = 2
    FUSED_MC2 = 3


_MRV2_IN_PROFILE_RUN: ContextVar[bool] = ContextVar("_MRV2_IN_PROFILE_RUN", default=False)
_CANN_MEGAMOE_SUPPORTED_QUANT_NAMES = {
    "w8a8",
    "w4a8",
    "w8a8_dynamic",
    "w4a8_dynamic",
    "quanttype.w8a8",
    "quanttype.w4a8",
}

_MEGA_MOE_SUPPORTED = importlib.util.find_spec("cann_ops_transformer") is not None
_MEGA_MOE_TOKENS_PER_RANK_LIMIT = 4096
_DISPATCH_FFN_COMBINE_TOKENS_PER_RANK_LIMIT = 512
_MC2_TOKENS_PER_RANK_LIMIT = 512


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


# Fields of vllm.forward_context.ForwardContext (dataclass). Microbatch child
# contexts are constructed from these, so the inheritance loop in
# create_ascend_forward_context() must not treat them as inherited state -- they
# are set explicitly (with microbatch-specific values) or intentionally left at
# their dataclass defaults. Everything the parent attaches OUTSIDE this set is
# per-step dynamic state and must be inherited, or ops reading it raise
# AttributeError inside the ubatch threads (2026-12-07: input_ids).
_FORWARD_CONTEXT_FIELDS = frozenset(
    {
        "no_compile_layers",
        "attn_metadata",
        "slot_mapping",
        "dp_metadata",
        "cudagraph_runtime_mode",
        "batch_descriptor",
        "ubatch_slices",
        "is_padding",
        "skip_compiled",
        "all_moe_layers",
        "moe_layer_index",
        "additional_kwargs",
    }
)


def _cann_megamoe_supported_by_config(vllm_config: VllmConfig) -> bool:
    hf_text_config = vllm_config.model_config.hf_text_config
    hidden_size = getattr(hf_text_config, "hidden_size", None)
    if hidden_size is None and hasattr(vllm_config.model_config, "get_hidden_size"):
        hidden_size = vllm_config.model_config.get_hidden_size()
    if hidden_size is None:
        return False
    hidden_size = int(hidden_size)
    # Hidden-size bounds come from the CANN MegaMoe kernel constraints:
    # the dispatch / FFN / combine cube tiles require hidden in the closed
    # range [1024, 8192] and a multiple of 512 (the cube K-step). Models
    # outside this range (e.g. small Qwen variants with hidden=896, or any
    # hidden=9216 LLaMA-style head) are silently routed back to MC2.
    if hidden_size < 1024 or hidden_size > 8192 or hidden_size % 512 != 0:
        return False

    quant_type = getattr(
        vllm_config.model_config.hf_text_config,
        "moe_quantize",
        getattr(vllm_config.model_config.hf_text_config, "quantize", None),
    )
    if quant_type is None:
        return True
    quant_name = str(getattr(quant_type, "name", quant_type)).lower()
    return quant_name in _CANN_MEGAMOE_SUPPORTED_QUANT_NAMES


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
    has_sinks=False,
    input_ids=None,
    eplb_heat_collection_status: bool = False,
    ubatch_slices: UBatchSlices | None = None,
):
    """A context manager that stores the current forward context,
    can be attention metadata, etc.
    We add some additional param into forward_context.
    """
    forward_context_kwargs = {
        "attn_metadata": attn_metadata,
        "vllm_config": vllm_config,
        "num_tokens": num_tokens,
        "num_tokens_across_dp": num_tokens_across_dp,
        "cudagraph_runtime_mode": aclgraph_runtime_mode,
        "batch_descriptor": batch_descriptor,
        "skip_compiled": skip_compiled,
        "ubatch_slices": ubatch_slices,
    }
    with set_forward_context(**forward_context_kwargs):
        forward_context = get_forward_context()
        forward_context.draft_attn_metadatas = draft_attn_metadatas

        forward_context.input_ids = input_ids

        from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method

        max_num_tokens = int(num_tokens_across_dp.max().item()) if num_tokens_across_dp is not None else num_tokens
        moe_comm_type = select_moe_comm_method(
            max_num_tokens,
            vllm_config,
        )

        forward_context.moe_comm_type = moe_comm_type
        forward_context.moe_comm_method = get_moe_comm_method(moe_comm_type)

        tp_world_size = get_tensor_model_parallel_world_size()

        forward_context.in_profile_run = in_profile_run

        # NOTE: This cannot be set using set_forward_context
        # due to multiple warmups before actual capturing
        forward_context.capturing = False

        # TODO: remove it when fia merge in fiav2
        forward_context.sinks = has_sinks

        # TODO: remove it when torch_npu.npu_mm_reduce_scatter_base supports tp_size >= 16.
        mmrs_fusion = tp_world_size <= 8

        # set for sequence parallelism, 1000 is the batch size concurrency threshold
        # for enabling the flashcomm_v1 or sequence_parallelism feature.
        # Currently, it is an empirical value. In normal scenarios, if the concurrency
        # exceeds this threshold, the performance benefits can be maximized.
        # Conversely, if the concurrency is below the threshold,
        # the performance may degrade due to the switching of communication methods.

        # main model and drafter model may have different architecture
        is_context_moe_model = is_drafter_moe_model(vllm_config) if is_draft_model else is_moe_model(vllm_config)
        if is_context_moe_model:
            flash_comm_v1_enabled = enable_sp(vllm_config) and num_tokens is not None
            mmrs_fusion = False
        elif is_draft_model:
            # TODO: for dense drafter, `sp` is redundant and is not compatible with `dp` and `graph`.
            # Disable it to avoid more problems.
            flash_comm_v1_enabled = False
        else:
            flash_comm_v1_enabled = enable_sp(vllm_config) and num_tokens is not None and num_tokens > 1000
        forward_context.mmrs_fusion = mmrs_fusion
        forward_context.num_tokens = num_tokens
        forward_context.flash_comm_v1_enabled = flash_comm_v1_enabled
        try:
            import time

            from vllm_ascend.dbo import recorder as _dbo_fr

            if _dbo_fr.enabled():
                _dbo_fr.event("FLASHCOMM", enabled=bool(flash_comm_v1_enabled),
                              num_tokens=num_tokens, ts=time.time())
        except Exception:  # noqa: BLE001 - 诊断绝不能抛
            pass
        # 2026-12-07 D3：create_ascend_forward_context() 会读 cur_forward_context.flashcomm_v2_enabled
        # 并原样拷进每个 ubatch 的上下文；但本栈（vllm-ascend 0.25.1 / 910B）既没有 v2 的实现，
        # 也没有任何生产代码给它赋值（research/src/vllm-ascend 里只出现在 tests/ut ×2）。
        # 不补这一行，profile_run 里第一个 ubatch 步就会 AttributeError（D1 之后的下一个启动即崩点）。
        # ⚠️ 这一行是**「能力占位」而不是「配置项」，不可删**：本栈没有 flashcomm v2 的 kernel/通信实现，
        #    唯一正确的语义是 False（= 退化为 0.25.1 原版 `if flash_comm_v1_enabled:` 的表达式）。
        #    将来若真引入 flashcomm v2，必须同时补①v2 的 kernel/通信实现 ②本处的协商取值（或配置开关），
        #    再把 False 换成真实协商结果；只删这一行会立刻让 ubatch 路径 AttributeError。
        forward_context.flashcomm_v2_enabled = False

        forward_context.pad_size = 0
        if forward_context.flash_comm_v1_enabled:
            pad_size = (tp_world_size - (num_tokens % tp_world_size)) % tp_world_size
            forward_context.pad_size = pad_size

        # set this for rope forward_oot using
        forward_context.is_first_layer = True
        # set this for record cos/sin cache when enabling dbo
        forward_context.cos = None
        forward_context.sin = None
        forward_context.cos_mla = None
        forward_context.sin_mla = None
        forward_context.dbo_enabled = False
        # set this for sync dbo in the first layer after embedding
        forward_context.dbo_first_layer_sync = True
        forward_context.dbo_template = None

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
            if forward_context.flash_comm_v1_enabled:
                padded_length = (max_tokens_across_dp + tp_world_size - 1) // tp_world_size * tp_world_size
                pad_size = padded_length - num_tokens
                forward_context.padded_length = padded_length
                forward_context.pad_size = pad_size
        else:
            max_tokens_across_dp = num_tokens

        forward_context.max_tokens_across_dp = max_tokens_across_dp
        forward_context.max_tokens_across_pcp = max_tokens_across_pcp

        forward_context.eplb_heat_collection_status = eplb_heat_collection_status

        if num_tokens is not None:
            if num_actual_tokens is None:
                num_actual_tokens = num_tokens
            # r45c：供模型侧 MTP copy 做「真实 token 不得被截断」的硬校验。
            # 只在非 UB 的父 context 设置；UB child 由 create_ascend_forward_context
            # 单独构造、不带该字段（模型侧 getattr 兜底 0），避免把总 actual 误当单 UB actual。
            forward_context.num_actual_tokens = num_actual_tokens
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


def create_ascend_forward_context(
    cur_forward_context: Any,
    attn_metadata: Any,
    vllm_config: VllmConfig,
    ubatch_slices: list[UBatchSlices],
    virtual_engine: int = 0,
    ubatch_num: int = 0,
    dp_metadata: DPMetadata | None = None,
    cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    batch_descriptor: BatchDescriptor | None = None,
    reserved_mc2_mask: torch.Tensor | None = None,
    positions: Any = None,
    dbo_template: Any = None,
    skip_compiled: bool = False,
):
    if vllm_config.compilation_config.fast_moe_cold_start:
        all_moe_layers = getattr(cur_forward_context, "all_moe_layers", None)
        if all_moe_layers is None:
            all_moe_layers = vllm_config.compilation_config.static_all_moe_layers
    else:
        # 2026-12-07 r17: do NOT populate all_moe_layers when vLLM disabled
        # fast_moe_cold_start (DSpark spec-decoding draft may contain MoE).
        # The compiled npugraph_ex graph then encodes explicit layer names;
        # populating the list here makes the trace-time context use
        # "from_forward_context" while the warmup/_dummy_run context (created
        # by set_ascend_forward_context -> create_forward_context) has None,
        # tripping moe_runner.get_layer_from_name()'s assert (first real
        # traceback, 2026-12-07 19:32).
        all_moe_layers = None

    new_forward_context = ForwardContext(
        no_compile_layers=vllm_config.compilation_config.static_forward_context,
        all_moe_layers=all_moe_layers,
        attn_metadata=attn_metadata,
        slot_mapping={},
        dp_metadata=dp_metadata,
        skip_compiled=skip_compiled,
        cudagraph_runtime_mode=cudagraph_runtime_mode,
        batch_descriptor=batch_descriptor,
        ubatch_slices=ubatch_slices,
    )

    new_forward_context.flash_comm_v1_enabled = cur_forward_context.flash_comm_v1_enabled

    new_forward_context.num_tokens = ubatch_slices[ubatch_num].num_tokens
    # r31：把「本 UB 的身份」写进 child context（每个 UB 一份，不依赖全局/thread-local）
    new_forward_context.dbo_ubatch_num = int(ubatch_num)
    new_forward_context.dbo_num_ubatches = len(ubatch_slices) if ubatch_slices else 0
    new_forward_context.dbo_slices = (
        [(int(s.token_slice.start), int(s.token_slice.stop)) for s in ubatch_slices]
        if ubatch_slices
        else None
    )
    new_forward_context.dbo_step_id = getattr(cur_forward_context, "dbo_step_id", None)

    tp_world_size = get_tensor_model_parallel_world_size()
    dp_world_size = get_dp_group().world_size

    new_forward_context.flashcomm_v2_enabled = cur_forward_context.flashcomm_v2_enabled
    if new_forward_context.flash_comm_v1_enabled or new_forward_context.flashcomm_v2_enabled:
        pad_size = (tp_world_size - (new_forward_context.num_tokens % tp_world_size)) % tp_world_size
        new_forward_context.pad_size = pad_size

    if dp_world_size > 1 and new_forward_context.dp_metadata is not None:
        dp_meta = new_forward_context.dp_metadata
        max_tokens_across_dp = dp_meta.num_tokens_across_dp_cpu.max().item()
        if new_forward_context.flash_comm_v1_enabled or new_forward_context.flashcomm_v2_enabled:
            new_forward_context.padded_length = (
                (max_tokens_across_dp + tp_world_size - 1) // tp_world_size * tp_world_size
            )
            new_forward_context.pad_size = new_forward_context.padded_length - new_forward_context.num_tokens
    else:
        max_tokens_across_dp = new_forward_context.num_tokens
    new_forward_context.max_tokens_across_dp = max_tokens_across_dp

    new_forward_context.moe_comm_type = cur_forward_context.moe_comm_type
    from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method

    # set for different microbatches
    new_forward_context.moe_comm_method = get_moe_comm_method(new_forward_context.moe_comm_type, ubatch_num)
    new_forward_context.in_profile_run = cur_forward_context.in_profile_run
    new_forward_context.capturing = cur_forward_context.capturing
    new_forward_context.mmrs_fusion = cur_forward_context.mmrs_fusion
    new_forward_context.is_first_layer = cur_forward_context.is_first_layer
    new_forward_context.layer_idx = cur_forward_context.layer_idx
    new_forward_context.model_instance = cur_forward_context.model_instance
    new_forward_context.prefetch_mlp_gate_up_proj = cur_forward_context.prefetch_mlp_gate_up_proj
    new_forward_context.prefetch_mlp_down_proj = cur_forward_context.prefetch_mlp_down_proj
    new_forward_context.is_draft_model = cur_forward_context.is_draft_model
    new_forward_context.dbo_template = dbo_template

    if new_forward_context.num_tokens:
        new_forward_context.padded_num_tokens = (
            math.ceil(new_forward_context.max_tokens_across_dp / tp_world_size) * tp_world_size
        )
        if get_mc2_mask() is not None:
            reserved_mc2_mask = torch.zeros(
                cur_forward_context.mc2_mask.shape,
                dtype=cur_forward_context.mc2_mask.dtype,
                device=cur_forward_context.mc2_mask.device,
            )
            mc2_mask = reserved_mc2_mask[: cur_forward_context.padded_num_tokens]
            mc2_mask[: new_forward_context.num_tokens] = True
            mc2_mask[new_forward_context.num_tokens :] = False
            new_forward_context.mc2_mask = mc2_mask

    new_forward_context.dbo_enabled = True
    new_forward_context.dbo_first_layer_sync = True

    # vllm-ascend use global cos/sin cache, which should be sliced when using dbo
    from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_mla, get_cos_and_sin_slice, update_cos_sin

    if ubatch_slices and ubatch_slices[ubatch_num]:
        token_slice = ubatch_slices[ubatch_num].token_slice
        positions = positions[: ubatch_slices[0].num_tokens + ubatch_slices[1].num_tokens]

        update_cos_sin(positions)
        cos_slice, sin_slice = get_cos_and_sin_slice()
        new_forward_context.cos = cos_slice.clone()[:, token_slice] if cos_slice is not None else None
        new_forward_context.sin = sin_slice.clone()[:, token_slice] if sin_slice is not None else None

        # r32 Flight Recorder：子上下文身份 + positions 覆盖 + cos/sin token 轴契约
        # （C003 metadata 身份 / C004 positions 覆盖 / C005 cos·sin 的 token 轴 == span）
        _fr = None
        try:
            from vllm_ascend.dbo import recorder as _fr
        except Exception:  # noqa: BLE001 - 诊断绝不能抛
            _fr = None
        if _fr is not None:
            try:
                _fr.forward_ctx(
                    ub=int(ubatch_num),
                    parent_id=id(cur_forward_context),
                    child_id=id(new_forward_context),
                    token_slice=(int(token_slice.start), int(token_slice.stop)),
                    span=int(new_forward_context.num_tokens),
                    positions_len=int(positions.shape[0]),
                    cos_cols=int(new_forward_context.cos.shape[1])
                    if new_forward_context.cos is not None
                    else -1,
                    sin_cols=int(new_forward_context.sin.shape[1])
                    if new_forward_context.sin is not None
                    else -1,
                    # r36：C003 只在 dict 层比对（创建点见 npu_ubatch_wrapper._make_ubatch_metadata
                    # 的 ub_dict 注册）；类型名一并记录，避免再把 dict 与 metadata 两种对象比在一起。
                    meta_id=None,
                    attn_dict_id=id(attn_metadata) if attn_metadata is not None else None,
                    attn_dict_type=type(attn_metadata).__name__ if attn_metadata is not None else None,
                    num_ubatches=len(ubatch_slices),
                    positions_shape=[int(x) for x in positions.shape],
                    pad_size=getattr(new_forward_context, "pad_size", None),
                    step_id=getattr(new_forward_context, "dbo_step_id", None),
                )
            except _fr.DBOContractError:
                raise
            except Exception:  # noqa: BLE001 - 诊断绝不能抛
                pass

        cos_mla, sin_mla = get_cos_and_sin_mla(positions)

        new_forward_context.cos_mla = cos_mla[token_slice] if cos_mla is not None else None

        new_forward_context.sin_mla = sin_mla[token_slice] if sin_mla is not None else None

    # Microbatch child contexts must inherit every dynamic attribute the parent
    # got from set_ascend_forward_context(): ops read them through
    # get_forward_context() inside the ubatch threads, and a missing attribute is
    # an AttributeError there (2026-12-07: experts_selector's hash routing read
    # forward_context.input_ids, which the child context never had).
    #
    # input_ids is sliced to THIS microbatch first: the hash-routing op compares
    # it against this microbatch's router_logits, so the full-step tensor would
    # be a length mismatch. The generic loop below then covers everything else,
    # including attributes added to set_ascend_forward_context() in the future.
    if ubatch_slices and ubatch_slices[ubatch_num]:
        cur_input_ids = getattr(cur_forward_context, "input_ids", None)
        if cur_input_ids is not None:
            new_forward_context.input_ids = cur_input_ids[ubatch_slices[ubatch_num].token_slice]

    for _name, _value in vars(cur_forward_context).items():
        if _name.startswith("_") or _name in _FORWARD_CONTEXT_FIELDS:
            continue
        if _name in new_forward_context.__dict__:
            continue
        setattr(new_forward_context, _name, _value)

    return new_forward_context


_mc2_tokens_capacity: int | None = None
_reserved_mc2_mask: torch.Tensor | None = None


def set_mc2_tokens_capacity(vllm_config, max_num_reqs, uniform_decode_query_len):
    global _mc2_tokens_capacity
    if _mc2_tokens_capacity is not None:
        return
    if get_ascend_config().enable_prefill_mc2:
        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    elif vllm_config.compilation_config.cudagraph_capture_sizes:
        max_num_tokens = vllm_config.compilation_config.max_cudagraph_capture_size
    else:
        max_num_tokens = max_num_reqs * uniform_decode_query_len
    tp_size = vllm_config.parallel_config.tensor_parallel_size

    # Use integer arithmetic for ceiling division.
    num_tokens_per_tp_rank = (max_num_tokens + tp_size - 1) // tp_size
    # keep the num_tokens_per_tp_rank less than fused_mc2 (mega_moe) tokens per rank limit
    if get_ascend_config().enable_fused_mc2:
        if _MEGA_MOE_SUPPORTED:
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


def _select_a2_moe_comm_method(
    num_tokens: int,
    vllm_config: VllmConfig,
    mc2_tokens_capacity: int,
) -> MoECommType:
    num_experts = vllm_config.model_config.get_num_experts()
    ep_world_size = (
        vllm_config.parallel_config.world_size_across_dp // vllm_config.parallel_config.pipeline_parallel_size
    )
    num_experts_per_device = num_experts // ep_world_size
    if num_experts_per_device <= 24 and ep_world_size >= 16 and num_tokens <= mc2_tokens_capacity:
        return MoECommType.MC2
    return MoECommType.ALLGATHER


def _select_a3_moe_comm_method(
    num_tokens: int,
    mc2_tokens_capacity: int,
    vllm_config: VllmConfig,
) -> MoECommType:
    if get_ascend_config().enable_fused_mc2 == 1:
        # TODO: drop the EP-size guard when mega_moe supports larger EP sizes
        mega_moe_enable = get_ep_group().world_size <= 64 and _cann_megamoe_supported_by_config(vllm_config)
        dispatch_ffn_combine_enable = get_ep_group().world_size <= 32
        if (_MEGA_MOE_SUPPORTED and mega_moe_enable) or dispatch_ffn_combine_enable:
            return MoECommType.FUSED_MC2

    if num_tokens <= mc2_tokens_capacity:
        return MoECommType.MC2

    return MoECommType.ALLTOALL


def _select_a5_moe_comm_method(
    num_tokens: int,
    vllm_config: VllmConfig,
    mc2_tokens_capacity: int,
) -> MoECommType:
    num_experts_per_tok = getattr(
        vllm_config.model_config.hf_text_config,
        "num_experts_per_tok",
        getattr(vllm_config.model_config.hf_text_config, "top_k_experts", 1),
    )
    world_size = vllm_config.parallel_config.world_size_across_dp
    if num_tokens <= mc2_tokens_capacity and world_size > 1:
        return MoECommType.MC2
    if world_size <= num_experts_per_tok:
        return MoECommType.ALLGATHER
    return MoECommType.ALLTOALL


def select_moe_comm_method(num_tokens: int, vllm_config: VllmConfig) -> MoECommType | None:
    """Select the MoE communication method according to parallel settings,
    device generation, and token count.

    1. Non-MoE models return `None`.
    2. Without expert parallel, fall back to all-gather.
    3. On A2 with expert parallel, pick MC2 when tokens fit the MC2 capacity
       and the DP size is large enough; otherwise use all-gather.
    4. On A3 with expert parallel, prefer fused MC2 when enabled and the EP
       group size is small enough; otherwise use MC2 within capacity or
       all-to-all.
    5. On 310P, always use all-gather.
    6. On A5 with expert parallel, use MC2 when tokens fit the MC2 capacity
       and the EP size is large enough; otherwise use all-gather when
       EP size is smaller than num of topK experts or all-to-all.

    Args:
        num_tokens (int): The number of tokens in the current batch.
        vllm_config (VllmConfig): Runtime configuration for the model.
        is_draft_model (bool): Whether the model runs in MTP mode.

    Raises:
        ValueError: If the soc version is unsupported.

    Returns:
        MoECommType | None: The selected MoE communication method.
    """
    if not is_moe_model(vllm_config):
        return None

    mc2_tokens_capacity = get_mc2_tokens_capacity()
    soc_version = get_ascend_device_type()
    lora_config = getattr(vllm_config, "lora_config", None)
    if not vllm_config.parallel_config.enable_expert_parallel or get_ep_group().world_size == 1:
        moe_comm_type = MoECommType.ALLGATHER
    elif lora_config is not None and vllm_config.parallel_config.enable_expert_parallel:
        # LoRA + EP requires AlltoAll because the MC2/FusedMC2 paths
        # Ascend MoE LoRA cannot patch FusedMC2 path for dispatch_ffn_combine/mega_moe
        # is a single fused C++ op. This covers both normal model
        # forward and _dummy_run during profile_run.
        moe_comm_type = MoECommType.ALLTOALL
    elif soc_version == AscendDeviceType.A2:
        moe_comm_type = _select_a2_moe_comm_method(num_tokens, vllm_config, mc2_tokens_capacity)
    elif soc_version == AscendDeviceType.A3:
        moe_comm_type = _select_a3_moe_comm_method(
            num_tokens,
            mc2_tokens_capacity,
            vllm_config,
        )
    elif soc_version == AscendDeviceType.A5:
        moe_comm_type = _select_a5_moe_comm_method(num_tokens, vllm_config, mc2_tokens_capacity)
    elif soc_version == AscendDeviceType._310P:
        moe_comm_type = MoECommType.ALLGATHER

    else:
        raise ValueError(f"Unsupported soc_version: {soc_version}")
    logger.debug(
        "MoE comm method selected: soc=%s, method=%s, num_tokens=%d, mc2_capacity=%s",
        soc_version,
        moe_comm_type,
        num_tokens,
        mc2_tokens_capacity,
    )
    return moe_comm_type


class _ExtraForwardContextProxy:
    """Unified forward-context access for v1/v2 model runners."""

    extra_attrs = (
        "capturing",
        "moe_comm_type",
        "moe_comm_method",
        "mmrs_fusion",
        "num_tokens",
        "flash_comm_v1_enabled",
        "pad_size",
        "padded_length",
        "num_tokens_across_dp",
        "mc2_mask",
        "is_draft_model",
        "is_draft_model_prefill",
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
        "eplb_heat_collection_status",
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
        if envs_vllm.VLLM_USE_V2_MODEL_RUNNER:
            # Unset known extras default to None so optional flags (e.g. `sinks`)
            # can be read with truthiness checks before the V2 path populates them.
            return ctx.additional_kwargs.get(name)
        return getattr(ctx, name, None)

    def __setattr__(self, name: str, value: Any) -> None:
        self.check_extra_attr(name)
        ctx = self._ctx()
        if envs_vllm.VLLM_USE_V2_MODEL_RUNNER:
            ctx.additional_kwargs[name] = value
        else:
            setattr(ctx, name, value)


# usage: from vllm_ascend.ascend_forward_context import _EXTRA_CTX
_EXTRA_CTX = _ExtraForwardContextProxy()
