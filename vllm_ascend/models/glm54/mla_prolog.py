# SPDX-License-Identifier: Apache-2.0
"""Route supported GLM-5.4 SFA batches to the CATLASS MLA Prolog."""

from functools import lru_cache

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.hisparse.c8 import c8_storage_view
from vllm_ascend.models.glm54.flashinfer import can_capture, catlass_available
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

_KV_DIM = 512
_ROPE_DIM = 64
_PACKED_BYTES = 656
_MX_GROUP = 32


def _storage(tensor):
    if tensor is None:
        return None
    return tensor.data_ptr(), tensor.device, tensor.dtype, tuple(tensor.shape), tensor.stride()


def binding_key(cache, common, scales, layout):
    # Scale and gamma views are recreated by SFA. Compare storage, not Python
    # object identity. The epoch is retired before repacking even at equal addresses.
    weights = ("weight_dq", "weight_uq_qr", "weight_uk", "weight_dkv_kr", "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv")
    names = ("dequant_scale_w_dq", "dequant_scale_w_uq_qr", "dequant_scale_w_dkv_kr")
    return (
        layout,
        _storage(cache),
        tuple(_storage(common[k]) for k in weights),
        tuple(_storage(scales[k]) for k in names),
        common["rmsnorm_epsilon_cq"],
        common["rmsnorm_epsilon_ckv"],
    )


def prepare_mla_scales(owner):
    """Keep the load-time MX pairs for FlashInfer. Native Prolog still uses 2-D scales."""
    if owner.rl_weight_update_enabled or not owner.use_rope or not owner.enable_sparse_sfa_c8 or owner.is_kv_consumer:
        return None
    try:
        from flashinfer.attention.mla_prolog_opt import SUPPORTS_PREPACKED_MX_SCALES
    except ImportError:
        return None
    if not SUPPORTS_PREPACKED_MX_SCALES:
        return None
    fused_scale = getattr(getattr(owner, "fused_qkv_a_proj", None), "weight_scale", None)
    uq_scale = getattr(getattr(owner, "q_proj", None), "weight_scale", None)
    dq = getattr(owner, "weight_dq_scale", None)
    uq_qr = getattr(owner, "weight_uq_qr_scale", None)
    dkv_kr = getattr(owner, "weight_dkv_kr_scale", None)
    if fused_scale is None or uq_scale is None or dq is None or uq_qr is None or dkv_kr is None:
        return None
    fused = fused_scale.detach()
    uq = uq_scale.detach()
    if fused.ndim != 3 or uq.ndim != 3 or fused.shape[-1] != 2 or uq.shape[-1] != 2:
        return None
    # Split once per physical layer. The detached UQ view retains its storage.
    rank = owner.q_lora_rank
    packed = tuple(t.contiguous().view(torch.float8_e8m0fnu) for t in (fused[:, :rank], uq, fused[:, rank:]))
    return tuple(_storage(t.view(torch.float8_e8m0fnu)) for t in (dq, uq_qr, dkv_kr)), packed


def mla_weight_scales(owner, dq, uq, dkv):
    prepared = getattr(owner, "_flashinfer_mla_scales", None)
    if prepared is not None and not getattr(owner, "rl_weight_update_enabled", False):
        source, packed = prepared
        if source == (_storage(dq), _storage(uq), _storage(dkv)):
            return packed
    return dq, uq, dkv


def mla_scales(owner, scales):
    """Use the same storage for graph binding, precompilation and execution."""
    if getattr(owner, "_flashinfer_mla_scales", None) is None:
        return scales
    names = ("dequant_scale_w_dq", "dequant_scale_w_uq_qr", "dequant_scale_w_dkv_kr")
    logical = tuple(scales[name] for name in names)
    return dict(scales, **dict(zip(names, mla_weight_scales(owner, *logical))))


def glm54_query_layout(heads: int) -> int:
    """The full 64-head projection can share one packed query allocation."""
    return int(heads == 64)


@lru_cache(maxsize=1)
def _load_kernel():
    try:
        from flashinfer.attention.mla_prolog_opt import mla_prolog_opt
    except (ImportError, AttributeError, OSError):
        return None
    return mla_prolog_opt


def try_mla(owner, token_x, sin, cos, slots, cache, common, scales):
    """A graph may only record a launch warmed on this layer and layout."""
    if token_x.device.type != "npu" or owner.rl_weight_update_enabled:
        return None
    scales = mla_scales(owner, scales)
    call = checked_mla_call(token_x, sin, cos, slots, cache, common, scales)
    if call is None:
        return None
    args, layout = call
    capturing = torch.npu.is_current_stream_capturing()
    # Graph replay binds the cache, weights and scales in the parent graph.
    # Include the page stride in the signature so a swapped cache cannot reuse a warmup.
    key = (token_x.shape[0], args[11].dtype, binding_key(args[9], common, scales, layout))
    ready = owner._flashinfer_mla_ready
    # Probe the wheel during eager warmup. A cold graph must not import the
    # kernel or initialize the capability registry while recording.
    if capturing and key not in ready:
        return None
    run = _load_kernel()
    if run is None:
        return None
    warm = not capturing and can_capture("attention/mla_prolog_opt")
    result = launch_mla(run, args, layout)
    if warm:
        # The stamp contains storage addresses, never the tensors themselves.
        # Retire obsolete bindings after a cache replacement or a long eager run.
        if len(ready) >= 512:
            ready.clear()
        ready.add(key)
    logger.info_once("GLM-5.4 FlashInfer CATLASS MLA Prolog (prepacked=%s, layout=%d)", args[13].ndim == 3, layout)
    return result


def checked_mla_call(token_x, sin, cos, cache_index, cache, common, scales):
    """Decline unsupported calls before any KV slot is written."""
    if (
        token_x.ndim != 2
        or token_x.dtype != torch.float8_e4m3fn
        or cache.ndim != 4
        or cache.shape[2:] != (1, _PACKED_BYTES)
        or cache.dtype != torch.float8_e4m3fn
        or cache.numel() // _PACKED_BYTES >= 2**31
    ):
        return None
    rows, hidden = token_x.shape
    gamma_q, gamma_kv = common["rmsnorm_gamma_cq"], common["rmsnorm_gamma_ckv"]
    weight_uk = common["weight_uk"]
    if weight_uk.ndim != 3 or weight_uk.dtype != torch.bfloat16 or not weight_uk.is_contiguous():
        return None
    heads, head_dim, kv_dim = weight_uk.shape
    rank = gamma_q.numel()
    if (hidden, rank, head_dim, kv_dim) != (6144, 2048, 192, _KV_DIM):
        return None
    if rows < 1 or heads not in (8, 64) or (heads == 8 and rows > 512):
        return None
    if (
        sin is None
        or cos is None
        or sin.shape != (rows, _ROPE_DIM)
        or cos.shape != sin.shape
        or sin.dtype != torch.bfloat16
        or cos.dtype != sin.dtype
        or gamma_q.shape != (rank,)
        or gamma_kv.shape != (_KV_DIM,)
        or gamma_q.dtype != torch.bfloat16
        or gamma_kv.dtype != gamma_q.dtype
        or cache_index.shape != (rows,)
        or cache_index.dtype not in (torch.int32, torch.int64)
    ):
        return None
    weight_shapes = ((hidden, rank), (hidden, _KV_DIM + _ROPE_DIM), (rank, heads * (head_dim + _ROPE_DIM)))
    weights = (common["weight_dq"], common["weight_dkv_kr"], common["weight_uq_qr"])
    weight_scales = (scales["dequant_scale_w_dq"], scales["dequant_scale_w_dkv_kr"], scales["dequant_scale_w_uq_qr"])
    scale_x = scales["dequant_scale_x"]
    if (
        scale_x is None
        or scale_x.shape != (rows, hidden // _MX_GROUP)
        or scale_x.dtype != torch.float8_e8m0fnu
        or any(
            weight.shape != (inputs, outputs)
            or weight.dtype != token_x.dtype
            or torch_npu.get_npu_format(weight) != ACL_FORMAT_FRACTAL_NZ
            or scale is None
            or scale.shape not in ((outputs, inputs // _MX_GROUP), (inputs // (2 * _MX_GROUP), outputs, 2))
            or scale.dtype != scale_x.dtype
            for weight, scale, (inputs, outputs) in zip(weights, weight_scales, weight_shapes)
        )
        or any(
            tensor.device != token_x.device
            for tensor in (
                sin,
                cos,
                cache_index,
                cache,
                gamma_q,
                gamma_kv,
                weight_uk,
                scale_x,
                *weights,
                *weight_scales,
            )
        )
    ):
        return None
    if not cache.is_contiguous():
        try:
            cache, block, stride, capacity = c8_storage_view(cache.squeeze(2))
        except ValueError:
            return None
        # Translate the interleaved slab into an ordinary PA view before
        # invoking the public API. Invalid slots must never wrap to a live row.
        invalid = (cache_index < 0) | (cache_index >= capacity)
        # Each completed logical page adds a gap. Mask only the new tensor
        # so scalar -1 does not require a separate Fill before a Select.
        pages = cache_index.div(block, rounding_mode="floor")
        physical = cache_index + pages * (stride - block)
        cache_index = physical.masked_fill_(invalid, -1)
        cache = cache.view(-1, 1, 1, _PACKED_BYTES)
    query_layout = glm54_query_layout(heads)
    args = (
        token_x,
        weights[0],
        weights[2],
        weight_uk,
        weights[1],
        gamma_q,
        gamma_kv,
        sin,
        cos,
        cache,
        sin.new_empty((0,)),
        cache_index,
        scale_x,
        weight_scales[0],
        weight_scales[2],
        weight_scales[1],
        common["rmsnorm_epsilon_cq"],
        common["rmsnorm_epsilon_ckv"],
    )
    return args, query_layout


def launch_mla(run, args, query_layout):
    query, q_rope, _, _, _, q_norm, q_scale = run(
        *args,
        backend="catlass_dsl",
        weight_layout=1,
        query_layout=query_layout,
    )
    # SFA and its fallback paths keep their split input contract. Both views
    # stay on the packed allocation, including when live rows are sliced.
    if query_layout == 1:
        query, q_rope = query.split((_KV_DIM, _ROPE_DIM), dim=-1)
    return query, q_rope, q_norm, q_scale


def wrap_mla_prolog(owner, native):
    """Adapt the optional seven-output operator to SFA's five-output API."""
    if (
        owner.kv_cache_dtype != "fp8"
        or owner.vllm_config.lora_config is not None
        or owner.rl_weight_update_enabled
        or not owner.enable_sparse_sfa_c8
        or not owner.use_rope
        or owner.sfa_qsfa_tile_size != 128
        or owner.sfa_qsfa_k_nope_clip_alpha is not None
        or not catlass_available()
        or _load_kernel() is None
    ):
        return native

    owner._flashinfer_mla_ready = set()
    owner._flashinfer_mla_scales = prepare_mla_scales(owner)

    def run(**kwargs):
        result = try_mla(
            owner,
            kwargs["token_x"],
            kwargs["rope_sin"],
            kwargs["rope_cos"],
            kwargs["cache_index"],
            kwargs["kv_cache"],
            kwargs,
            kwargs,
        )
        if result is None:
            return native(**kwargs)
        query, rope, norm, scale = result
        return query, rope, None, norm, scale

    return run
