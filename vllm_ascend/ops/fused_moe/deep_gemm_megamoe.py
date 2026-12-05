# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM MegaMoE 后端。

CANN ``cann_ops_transformer`` MegaMoe 算子的可选替代，由
``additional_config.enable_deep_gemm_megamoe`` 开启。之所以需要它：CANN 算子只接受固定的
若干 ``intermediate_hidden``，其它形状会被 ``_is_megamoe_supported_by_config`` 判为不支持
并退回非融合 MC2 路径。本模块不含任何模型专用几何：形状由 ``ExpertLayout`` 从调用方取得。

Opt-in alternative to the CANN ``cann_ops_transformer`` MegaMoe operator, selected by
``additional_config.enable_deep_gemm_megamoe``.  It exists because the CANN operator
only accepts a fixed set of ``intermediate_hidden`` sizes; other shapes are rejected by
``_is_megamoe_supported_by_config`` and fall back to the non-fused MC2 path.  This
module encodes no model-specific geometry: the shape comes from ``ExpertLayout``.
"""

import dataclasses
import os
from typing import Any

import torch
from vllm.logger import logger

# 内核 JIT 需要 GCC 兼容头；仅在内核调用前设置，避免影响 vllm-ascend 自身扩展的编译。
# 可用 DEEP_GEMM_CXX_SHIM 覆盖，硬编码路径在非 root 镜像中会失效。
# The kernel JIT needs GCC-compatible headers; set only right before the first call so
# vllm-ascend's own extension builds keep their include path. Override via
# DEEP_GEMM_CXX_SHIM, since a hard-coded path breaks in non-root images.
_CXX_SHIM = os.getenv("DEEP_GEMM_CXX_SHIM", "/root/cxx14:/root/cxx14/aarch64-target-linux-gnu")

# 每 rank 的 symmetric buffer 容量。必须是常量：构造以 barrier 结尾，各 rank 用量不一致会挂死。
# Symmetric buffer capacity per rank. Must be a constant: the constructor ends in a
# barrier, so a per-rank value would make ranks arrive at different calls and hang.
MAX_DECODE_TOKENS = 4096

# 转换后的权重缓存在 layer 上；同时释放 vLLM 的副本，两种布局无法共存于 40 层模型。
# Converted weights are cached on the layer; vLLM's copy is released because both
# layouts cannot be resident for a 40-layer model.
_WEIGHTS_ATTR = "_deep_gemm_mega_moe_weights"
_LAYOUT_ATTR = "mega_moe_expert_layout"
_SUPPORTED_ATTR = "_deep_gemm_supported"
# 判定依据的专家放置指纹，随缓存一起保存。/ Placement fingerprint stored with the cache.
_PLACEMENT_FP_ATTR = "_deep_gemm_placement_fingerprint"

# 每个几何一个共享 buffer：多加一个就多一个 HCCL 通信域。
# One shared buffer per geometry: each extra buffer costs one more HCCL communicator.
_SYMM_BUFFERS: dict[tuple, Any] = {}

# 内核的 scale 分组：每 MX_SF_DIVISOR 个元素一个 e8m0 指数。
# The kernel's scale granularity: one e8m0 exponent per MX_SF_DIVISOR elements.
_MX_SF_DIVISOR = 64


@dataclasses.dataclass(frozen=True)
class ExpertLayout:
    """专家权重的逻辑几何与落盘朝向，由模型或量化适配层提供。

    后端只按它校验内核约束，不猜测模型形状。``kn_major=True`` 表示张量以
    ``[E, K/2, N]`` 存放，需要转置成内核要求的 ``[E, N, K/2]``。

    Logical geometry and on-disk orientation of the expert weights, supplied by the
    model or quantisation adapter so this backend never has to guess a model shape.
    ``kn_major=True`` means the tensors are stored as ``[E, K/2, N]`` and have to be
    transposed into the kernel's ``[E, N, K/2]``.
    """

    hidden: int
    intermediate: int
    kn_major: bool = False

    def packed_k(self, gate_up: bool) -> int:
        """w13 的 K 是 hidden，w2 的 K 是 intermediate（均按 2 个 FP4/字节打包）。

        K is ``hidden`` for w13 and ``intermediate`` for w2, packed two FP4 per byte.
        """
        return (self.hidden if gate_up else self.intermediate) // 2

    def packed_n(self, gate_up: bool) -> int:
        """w13 的 N 是 gate+up（2*inter），w2 的 N 是 hidden。"""
        return (2 * self.intermediate) if gate_up else self.hidden


def layout_of(layer) -> ExpertLayout | None:
    """取得该层的布局描述：优先用调用方显式设置的，其次用层自身的 moe 配置。

    Resolve the layer's layout: prefer an explicitly supplied descriptor, else derive
    it from the layer's own MoE config. Returns None when neither is available.
    """
    layout = getattr(layer, _LAYOUT_ATTR, None)
    if layout is not None:
        return layout
    config = getattr(layer, "moe_config", None)
    hidden = getattr(config, "hidden_dim", None)
    intermediate = getattr(config, "intermediate_size", None)
    if hidden is None or intermediate is None:
        return None
    return ExpertLayout(hidden=int(hidden), intermediate=int(intermediate))


def _validate_layout(layout: ExpertLayout) -> bool:
    """把布局约束到 DeepGEMM 内核能接受的范围内。

    Constrain the layout to what the DeepGEMM kernel accepts.
    """
    if layout.hidden <= 0 or layout.intermediate <= 0:
        return False
    # l1 的 block 数由 intermediate/(BLOCK_N/2) 推出，且内核要求 intermediate >= 512。
    # The l1 block count is intermediate/(BLOCK_N/2) and the kernel requires >= 512.
    if layout.intermediate < 512 or layout.intermediate % 128 != 0:
        return False
    # 权重与激活的 scale 都是每 64 个元素一个指数，打包维度必须能整除。
    # Weight and activation scales are one exponent per 64 elements.
    return layout.hidden % _MX_SF_DIVISOR == 0 and (2 * layout.intermediate) % _MX_SF_DIVISOR == 0


def is_enabled() -> bool:
    """本后端是否被启用；ascend 配置尚未初始化时按未启用处理。

    直接调用本模块相关代码的单测没有 ``init_ascend_config``，此时 ``get_ascend_config()``
    会抛 RuntimeError；生产路径上配置总是已初始化，因此"未初始化 ⇒ 未启用"是安全的。

    Whether the backend is switched on. Treats "ascend config not initialised" (direct unit
    tests that never call ``init_ascend_config``) as disabled; on the production path the
    config is always initialised, so the fallback is safe.
    """
    from vllm_ascend.ascend_config import get_ascend_config

    try:
        config = get_ascend_config()
    except RuntimeError:
        return False
    return bool(getattr(config, "enable_deep_gemm_megamoe", False))


def _serving_preconditions_ok(
    *,
    enabled: bool,
    fused_mc2: int,
    enable_expert_parallel: bool,
    enable_eplb: bool,
    has_lora: bool,
    fused_or_capacity_policy: bool,
    ep_world_size: int,
) -> bool:
    """本后端是否**保证**被选中（纯判定，便于单测）。

    一旦 ``build_and_release`` 释放了原始权重，只有每次 forward 都走本后端才安全；
    任何一个条件不满足，运行时会走 MC2 / ALLGATHER / ALLTOALL，读到的就是空张量。

    Whether the backend is **guaranteed** to serve every forward. ``build_and_release``
    disposes the original tensors, so any other outcome would run the stock path over
    empty tensors. The conditions mirror ``select_moe_comm_method`` and
    ``_select_fused_or_capacity_moe_comm_method``.
    """
    return (
        enabled
        # 用户必须请求融合 MC2（enable_fused_mc2=2/3 归一化后为 1）。
        # The user must ask for a fused MC2 mode (2/3 normalise to 1).
        and fused_mc2 == 1
        and enable_expert_parallel
        # EP == 1 与 LoRA 会强制 ALLGATHER / ALLTOALL。
        # EP == 1 and LoRA force ALLGATHER / ALLTOALL.
        and ep_world_size > 1
        and not has_lora
        # 选择器只在 FUSED_OR_CAPACITY 策略下返回 FUSED_MC2。
        # The selector only returns FUSED_MC2 under the FUSED_OR_CAPACITY policy.
        and fused_or_capacity_policy
        # 选择器要求 ep_world_size <= 32。
        # The selector requires ep_world_size <= 32.
        and ep_world_size <= 32
        # EPLB 会重排专家并改用权重列表，本后端不支持。
        # EPLB re-plans expert placement and switches to weight lists.
        and not enable_eplb
    )


def will_serve(vllm_config) -> bool:
    """就地采样运行时配置后判定本后端是否会被选中。

    Sample the live configuration and decide whether this backend will be selected.
    """
    from vllm.distributed import get_ep_group

    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.ascend_forward_context import MoECommPolicy
    from vllm_ascend.device.hardware_profile import get_current_hardware_profile

    ascend_config = get_ascend_config()
    parallel_config = vllm_config.parallel_config
    return _serving_preconditions_ok(
        enabled=bool(getattr(ascend_config, "enable_deep_gemm_megamoe", False)),
        fused_mc2=int(ascend_config.enable_fused_mc2),
        enable_expert_parallel=bool(parallel_config.enable_expert_parallel),
        enable_eplb=bool(getattr(parallel_config, "enable_eplb", False)),
        has_lora=getattr(vllm_config, "lora_config", None) is not None,
        fused_or_capacity_policy=(get_current_hardware_profile().moe_comm_policy is MoECommPolicy.FUSED_OR_CAPACITY),
        ep_world_size=int(get_ep_group().world_size),
    )


def _linear_placement(layer) -> bool:
    """判断全局专家 id 到 rank 的映射是否与内核假设一致。

    内核按 ``rank = expert_idx / num_experts_per_rank``、``local = expert_idx %``
    推导，即隐含 vLLM 默认的 ``linear`` 放置且无 EPLB 冗余。其它放置（round_robin、冗余
    专家）需要先把 expert_map 作用到 id 上，本后端没有做，所以要拒绝而不是错路由。

    True when global expert ids map to ranks the way the kernel assumes: ``linear``
    placement with no EPLB redundancy. Other placements need the expert map applied
    to the ids first, which this backend does not do.
    """
    if int(getattr(layer, "global_redundant_expert_num", 0) or 0) != 0:
        return False
    expert_map = getattr(layer, "ascend_expert_map", None)
    if expert_map is None:
        return True
    try:
        # 注意：这里会触发 host-device 同步，结果由 is_supported_layer 缓存。
        # NOTE: this synchronises host and device; is_supported_layer caches the result.
        idx = torch.nonzero(expert_map > -1).flatten()
        if idx.numel() == 0:
            return False
        start = int(idx[0])
        expected_idx = torch.arange(start, start + idx.numel(), device=idx.device, dtype=idx.dtype)
        # linear 放置占一段连续的全局专家……/ linear placement owns one contiguous block
        if not bool(torch.equal(idx, expected_idx)):
            return False
        local = expert_map[start : start + idx.numel()]
        # ……其局部 id 从 0 递增，正好等于 expert_idx % num_experts_per_rank
        # ... whose local ids ascend from 0, matching expert_idx % num_experts_per_rank
        return bool(torch.equal(local, torch.arange(local.numel(), device=local.device, dtype=local.dtype)))
    except Exception:
        return False


def _placement_fingerprint(layer) -> tuple:
    """专家放置的"代际指纹"：只用 Python 侧可免费读取的事实，不触发 device 同步。

    ``ascend_expert_map`` 是注册 buffer，EPLB 重排会换掉它或改写内容，而缓存的放置
    判定不会自己失效。指纹在每次 ``apply()`` 里比对，一旦变化就报错而不是读错权重。

    A generation fingerprint of the expert placement, built only from facts that cost
    nothing to read on the host.  ``ascend_expert_map`` is a registered buffer, and an
    EPLB rebalance replaces or rewrites it without invalidating a cached decision, so
    ``apply()`` compares this fingerprint every step and raises instead of reading the
    wrong experts.
    """
    expert_map = getattr(layer, "ascend_expert_map", None)
    return (
        id(expert_map),
        int(getattr(layer, "global_redundant_expert_num", 0) or 0),
        int(getattr(layer, "n_physical_experts", 0) or 0),
        int(getattr(layer, "n_redundant_experts", 0) or 0),
        int(getattr(layer, "num_local_physical_experts", 0) or 0),
        id(getattr(layer, "_static_logical_to_local_slot", None)),
    )


def _weight_shape_ok(weight, scale, layout: ExpertLayout | None) -> bool:
    """只校验形状与 scale 契约，不解释模型语义。/ Check shapes, not model semantics."""
    if layout is None or not _validate_layout(layout):
        return False
    if weight is None or getattr(weight, "dim", None) is None or weight.dim() != 3:
        return False
    if scale is None:
        return False
    packed_n, packed_k = layout.packed_n(True), layout.packed_k(True)
    if packed_n == packed_k:
        # 方形打包维度无法判定朝向，需要调用方换用显式描述。
        # A square packed shape cannot disambiguate orientation.
        return False
    return {int(weight.shape[1]), int(weight.shape[2])} == {packed_n, packed_k}


def is_supported_layer(layer) -> bool:
    # 转换后原始张量已释放，缓存本身就是证据；返回 True 不再触任何同步。
    # After conversion the original tensors are gone, so the cache is the evidence;
    # this branch does no synchronisation.
    if getattr(layer, _WEIGHTS_ATTR, None) is not None:
        return True
    # 结果缓存在 layer 上：该判断在 forward 热路径里每步都会调用，而几何与专家映射不变。
    # 缓存只在"放置指纹"未变时有效，否则重新判定（动态 EPLB 会改写专家映射）。
    # Cached on the layer, valid only while the placement fingerprint is unchanged:
    # dynamic EPLB rewrites the expert map, which must force a re-check.
    cached = getattr(layer, _SUPPORTED_ATTR, None)
    if cached is not None and getattr(layer, _PLACEMENT_FP_ATTR, None) == _placement_fingerprint(layer):
        return cached
    weight = getattr(layer, "w13_weight", None)
    if weight is None:
        # 权重尚未加载，不缓存，等加载后再判断。
        # Weights not loaded yet: do not cache, re-evaluate after loading.
        return False
    layout = layout_of(layer)
    supported = _weight_shape_ok(weight, getattr(layer, "w13_weight_scale", None), layout)
    if supported:
        supported = _linear_placement(layer)
    setattr(layer, _SUPPORTED_ATTR, supported)
    # 连同判定依据的放置指纹一起缓存，放置变了下一次就会重新判定。
    # Cache the placement fingerprint with the decision so a placement change re-checks.
    setattr(layer, _PLACEMENT_FP_ATTR, _placement_fingerprint(layer))
    return supported


def _to_checkpoint_layout(weight: torch.Tensor, scale: torch.Tensor, layout: ExpertLayout, gate_up: bool):
    """把专家张量整理成内核要求的主机侧布局 ``[E, N, K/2]``。

    Bring the expert tensors into the host-side layout the kernel wants, ``[E, N, K/2]``.
    """
    packed_n, packed_k = layout.packed_n(gate_up), layout.packed_k(gate_up)
    # 朝向由调用方给出，不做模型相关推断。/ Orientation comes from the caller.
    if layout.kn_major:
        assert int(weight.shape[1]) == packed_k and int(weight.shape[2]) == packed_n, (
            f"expected [E, {packed_k}, {packed_n}] for the declared kn_major layout, got {tuple(weight.shape)}"
        )
        weight = weight.transpose(1, 2)
    assert int(weight.shape[0]) == int(scale.shape[0]), "weight/scale expert count mismatch"
    # scale 末尾的成对维度要先合并，才能 view 成 int16。
    # The scales carry a trailing pair that has to be merged before the int16 view.
    if scale.dim() == 4:
        experts, n, packed, pair = scale.shape
        scale = scale.reshape(experts, n, packed * pair)
    assert int(scale.shape[-1]) * _MX_SF_DIVISOR == int(weight.shape[-1]) * 2, (
        f"scale/weight mismatch: {tuple(scale.shape)} vs {tuple(weight.shape)}"
    )
    return weight.contiguous(), scale.contiguous()


def build_and_release(layer) -> tuple:
    """把一个层的专家转换成 DeepGEMM MegaMoE 布局。

    Convert one layer's experts into the DeepGEMM MegaMoE layout.
    """
    import deep_gemm  # type: ignore[import-not-found]

    cached = getattr(layer, _WEIGHTS_ATTR, None)
    if cached is not None:
        return cached
    assert is_supported_layer(layer), "this layer is not served by the DeepGemm MegaMoE backend"
    layout = layout_of(layer)
    assert layout is not None, "a DeepGEMM MegaMoE layer needs a resolvable ExpertLayout"
    w13, s13 = _to_checkpoint_layout(layer.w13_weight.data, layer.w13_weight_scale.data, layout, True)
    w2, s2 = _to_checkpoint_layout(layer.w2_weight.data, layer.w2_weight_scale.data, layout, False)

    # transform 要在设备上交错并重排权重，会阻塞 ACL 流，所以每层在主机上做一次。
    # The transform interleaves and re-blocks the weights; doing that on the device
    # stalls the ACL stream, so convert once per layer on the host.
    l1 = (w13.cpu().view(torch.int8), s13.cpu().view(torch.uint8).view(torch.int16))
    l2 = (w2.cpu().view(torch.int8), s2.cpu().view(torch.uint8).view(torch.int16))
    tl1, tl2 = deep_gemm.transform_weights_for_mega_moe(l1, l2)
    del l1, l2

    from vllm_ascend.utils import dispose_tensor

    # 上传转换结果前先释放 vLLM 的副本，否则单层 HBM 翻倍，40 层模型会 OOM。
    # Free vLLM's copy before uploading the transformed one: holding both would
    # double the per-layer HBM footprint and OOM on a 40-layer model.
    for holder in (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale,
        layer.w2_weight_scale,
    ):
        dispose_tensor(holder)
    torch.npu.empty_cache()

    weights = (
        (tl1[0].to("npu"), tl1[1].to("npu")),
        (tl2[0].to("npu"), tl2[1].to("npu")),
    )
    setattr(layer, _WEIGHTS_ATTR, weights)
    # 记下转换时的放置指纹：之后若动态 EPLB 改了专家映射，apply() 会据此报错而不是错路由。
    # Remember the placement at conversion time so apply() can refuse to run after a
    # dynamic EPLB change instead of routing to the wrong experts.
    setattr(layer, _PLACEMENT_FP_ATTR, _placement_fingerprint(layer))
    logger.info("DeepGEMM MegaMoE: converted layer weights and released the vLLM copy")
    return weights


def _weights(layer) -> tuple:
    weights = getattr(layer, _WEIGHTS_ATTR, None)
    if weights is None:
        weights = build_and_release(layer)
    return weights


def _symm_buffer(comm, num_topk: int, max_tokens: int):
    config = comm.moe_config
    # buffer 布局依赖下面每个几何字段，全部纳入 key：命中绝不能跨模型形状复用。
    # The layout depends on every geometry field below, so they all take part in the
    # key: a hit must never be reused for a different model shape.
    key = (
        config.num_experts,
        num_topk,
        max_tokens,
        config.hidden_dim,
        config.intermediate_size,
    )
    if key not in _SYMM_BUFFERS:
        import deep_gemm  # type: ignore[import-not-found]

        from vllm_ascend.distributed.parallel_state import get_mc2_group

        _SYMM_BUFFERS[key] = deep_gemm.SymmBuffer(
            get_mc2_group().device_group,
            config.num_experts,
            max_tokens,
            num_topk,
            config.hidden_dim,
            # 内核按 intermediate/(BLOCK_N/2) 推导 l1 的块数，所以要传原始 moe_intermediate_size。
            # The kernel derives l1's block count as intermediate/(BLOCK_N/2), so it
            # wants the raw moe_intermediate_size here.
            config.intermediate_size,
            0,
        )
        logger.info(
            "DeepGEMM MegaMoE: allocated one shared symmetric buffer (experts=%d topk=%d max_tokens_per_rank=%d)",
            config.num_experts,
            num_topk,
            max_tokens,
        )
    return _SYMM_BUFFERS[key]


def _quantize(hidden_states: torch.Tensor):
    """把激活量化成 MXFP8，并把 scale 规整成内核需要的 int16 成对布局。

    Quantise the activations to MXFP8 and normalise the scales into the int16 pair
    layout the kernel expects.
    """
    import torch_npu

    from vllm_ascend.ops.fused_moe.moe_utils import maybe_normalize_mxfp_scale_layout

    x8, scale = torch_npu.npu_dynamic_mx_quant(hidden_states, dst_type=torch.float8_e4m3fn)
    centred = maybe_normalize_mxfp_scale_layout(scale)
    # npu_dynamic_mx_quant 一定返回 scale，规整函数对 2-D 输入原样返回。
    # ``npu_dynamic_mx_quant`` always returns a scale; the normaliser passes 2-D input through.
    assert centred is not None, "npu_dynamic_mx_quant returned no scale"
    return x8, centred.view(torch.int16).view(x8.shape[0], -1).contiguous()


def apply(comm, fused_experts_input):
    """让路由专家走 DeepGEMM；返回 (out, expert_tokens)。

    Run the routed experts through DeepGEMM; returns (out, expert_tokens).
    """
    import deep_gemm  # type: ignore[import-not-found]

    layer = fused_experts_input.layer
    if not is_supported_layer(layer):
        # 转换过却突然判定不支持的唯一情形是专家放置被运行时改掉（动态 EPLB）：此时内核仍按
        # 线性映射，会读到别的专家的权重，必须报错而不是落回原分支（那些张量已被释放）。
        # If a converted layer suddenly fails the check, the placement changed at runtime
        # (dynamic EPLB). The kernel still maps ids linearly, so raise instead of falling
        # back to stock branches whose tensors were released.
        if getattr(layer, _WEIGHTS_ATTR, None) is not None:
            raise RuntimeError(
                "DeepGEMM MegaMoE: this layer was converted but its expert placement is no "
                "longer linear, so the kernel would read the wrong expert weights. Dynamic "
                "expert rebalancing must stay disabled while enable_deep_gemm_megamoe is on."
            )
        return None

    hidden_states = fused_experts_input.hidden_states
    num_tokens = hidden_states.shape[0]
    # 一旦转换过，本后端就接管了该层权重，因此无法服务的调用不能落回原分支——那些分支
    # 读的是 build_and_release 已经释放的张量。
    # This backend owns the layer's weights once converted, so a call it cannot serve
    # must not fall through to the stock branches: those read released tensors.
    if num_tokens > MAX_DECODE_TOKENS:
        if getattr(layer, _WEIGHTS_ATTR, None) is not None:
            raise ValueError(
                f"DeepGEMM MegaMoE received {num_tokens} tokens per rank but its symmetric "
                f"buffer holds {MAX_DECODE_TOKENS}, and the stock path cannot take over "
                "because this layer's weights were already converted. Keep "
                "max_num_batched_tokens within the buffer capacity or disable "
                "enable_deep_gemm_megamoe."
            )
        return None
    max_tokens = MAX_DECODE_TOKENS

    os.environ.setdefault("CPLUS_INCLUDE_PATH", _CXX_SHIM)

    l1, l2 = _weights(layer)

    topk_ids = fused_experts_input.topk_ids
    topk_weights = fused_experts_input.topk_weights
    weights = topk_weights.to(torch.float32)

    buffer = _symm_buffer(comm, topk_ids.shape[-1], max_tokens)
    x8, x_sf = _quantize(hidden_states)
    buffer.x[:num_tokens].copy_(x8.view(buffer.x.dtype))
    buffer.x_sf[:num_tokens].copy_(x_sf.view(buffer.x_sf.dtype).view(num_tokens, -1))
    buffer.topk_idx[:num_tokens].copy_(topk_ids.to(buffer.topk_idx.dtype))
    buffer.topk_weights[:num_tokens].copy_(weights.to(buffer.topk_weights.dtype))

    out = torch.empty(
        (num_tokens, hidden_states.shape[-1]),
        dtype=hidden_states.dtype,
        device=hidden_states.device,
    )
    deep_gemm.fp8_fp4_mega_moe(
        out,
        l1,
        l2,
        buffer,
        shared_l1_weights=None,
        shared_l2_weights=None,
        # 0.0 表示"不裁剪"，内核用 None 表示同一含义，与 CANN 路径的转换一致。
        # 0.0 means "no clamp"; the kernel takes None for that, matching the CANN path.
        activation_clamp=comm.swiglu_limit if (comm.swiglu_limit or 0.0) > 0 else None,
        low_latency=False,
    )
    return out, None
