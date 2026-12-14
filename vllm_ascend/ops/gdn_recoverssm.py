# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared GDN RecoverSSM Verify and Commit operators."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any

import torch
from vllm.logger import logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_commit import gdn_recoverssm_commit as _triton_commit
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify as _triton_verify
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import validate_gdn_state_replay
from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state
from vllm_ascend.ops.triton.mamba.prepare_commit_plan import prepare_commit_plan
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

NULL_BLOCK_ID = 0  # vLLM Mamba reserves block zero as the padding/null page.
GDN_PAGE_COUNT = 3  # conv, checkpoint, packed FP32 replay
# A5 pairs one Cube core with two Vector cores. Only infer a missing counter.
_VECTORS_PER_CUBE = 2
_COMMIT_PLAN_ROWS = 6  # Per-request int32 fields in the Triton and TileLang plan ABI.


def _inner_stride_signature(tensor):
    return tuple(stride if size > 1 else 0 for size, stride in zip(tensor.shape[1:], tensor.stride()[1:]))


@dataclass(frozen=True)
class GDNRecoverSSMLayerCache:
    """Normalized cache views for one GDN layer."""

    conv: torch.Tensor
    checkpoint: torch.Tensor
    replay: torch.Tensor
    num_key_heads: int

    @classmethod
    def from_layer(cls, layer: Any) -> GDNRecoverSSMLayerCache:
        if len(layer.kv_cache) != GDN_PAGE_COUNT:
            raise ValueError("GDN RecoverSSM requires conv, checkpoint and replay views")
        conv, checkpoint, replay = layer.kv_cache
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        return cls(
            conv=conv,
            checkpoint=checkpoint,
            replay=replay,
            num_key_heads=layer.num_k_heads // layer.tp_size,
        )

    def state_pages(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.checkpoint, self.replay

    def all_pages(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.conv, *self.state_pages()


def shared_conv_dim_stride(
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...],
) -> int | None:
    """Return the common dim stride, or None when layers use different strides."""
    reference_stride = layer_caches[0].conv.stride(1)
    if all(cache.conv.stride(1) == reference_stride for cache in layer_caches):
        return reference_stride
    return None


@dataclass(frozen=True)
class GDNRecoverSSMCommitPlan:
    """Reusable per-request buffers populated by the commit-plan kernel."""

    commit_lens: torch.Tensor
    state_commit_lens: torch.Tensor
    boundary_commit_lens: torch.Tensor
    final_state_indices: torch.Tensor
    boundary_state_indices: torch.Tensor
    boundary_recovery_lens: torch.Tensor
    storage: torch.Tensor = field(repr=False, kw_only=True)

    @classmethod
    def allocate(cls, max_num_reqs: int, device: torch.device) -> GDNRecoverSSMCommitPlan:
        # Both backends overwrite the active columns in the field order above.
        storage = torch.empty((_COMMIT_PLAN_ROWS, max_num_reqs), dtype=torch.int32, device=device)
        return cls(*storage.unbind(0), storage=storage)

    @property
    def capacity(self) -> int:
        return self.commit_lens.shape[0]


def validate_layer_caches(
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...],
    spec_query_len: int,
) -> int:
    reference = layer_caches[0]
    if reference.checkpoint.ndim != 4:
        raise ValueError("GDN RecoverSSM checkpoint must have four dimensions")
    blocks, num_value_heads, value_dim, key_dim = reference.checkpoint.shape
    if not blocks:
        raise ValueError("GDN RecoverSSM requires at least the null page")
    for cache in layer_caches:
        validate_gdn_state_replay(cache.checkpoint, cache.replay, num_value_heads, value_dim, key_dim, spec_query_len)
        if cache.num_key_heads != reference.num_key_heads:
            raise ValueError("GDN RecoverSSM layers must share key head geometry")
    num_key_heads = reference.num_key_heads
    if num_key_heads < 1 or num_value_heads % num_key_heads:
        raise ValueError("GDN RecoverSSM requires integral GQA")

    channels = 2 * num_key_heads * key_dim + num_value_heads * value_dim
    if (
        reference.conv.ndim != 3
        or reference.conv.shape[:2] != (blocks, channels)
        or reference.conv.device != reference.checkpoint.device
    ):
        raise ValueError("GDN RecoverSSM convolution page has incompatible layout")
    history_len = reference.conv.shape[2] - spec_query_len + 1
    if history_len < 1:
        raise ValueError("GDN RecoverSSM convolution history is too short")

    for current in layer_caches[1:]:
        if any(
            (tensor.shape, tensor.dtype, tensor.device)
            != (reference_tensor.shape, reference_tensor.dtype, reference_tensor.device)
            for tensor, reference_tensor in zip(current.all_pages(), reference.all_pages())
        ):
            raise ValueError("GDN RecoverSSM layers must share shapes, dtypes and device")
        for name, tensor, reference_tensor in zip(
            ("checkpoint", "replay"),
            current.state_pages(),
            reference.state_pages(),
        ):
            if _inner_stride_signature(tensor) != _inner_stride_signature(reference_tensor):
                raise ValueError(f"GDN RecoverSSM layers must share {name} page inner strides")
    return history_len


def uses_tilelang_gdn_recovery(config: Any) -> bool:
    """Return whether hardware and speculative ReplaySSM flags select the A5 TileLang backend."""
    if not get_current_hardware_profile().supports(HardwareCapability.SUPPORT_TILELANG):
        return False
    spec = getattr(config, "speculative_config", None)
    if spec is None or getattr(config, "model_config", None) is getattr(spec, "draft_model_config", None):
        return False
    num_spec = getattr(spec, "num_speculative_tokens", 0) or 0
    return num_spec >= 1 and bool(getattr(getattr(config, "cache_config", None), "use_replayssm", False))


def _gdn_checkpoint_dtype(config: Any) -> torch.dtype:
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    return MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        config.model_config.dtype,
        config.cache_config.mamba_cache_dtype,
        config.cache_config.mamba_ssm_cache_dtype,
    )[1]


def _resolve_device_core_limits(
    layers: Sequence[Any],
) -> tuple[int, int] | None:
    """Resolve physical AIC/AIV core limits on initialized NPU workers without probing in offline/CPU mode."""
    device = next(
        (layer.A_log.device for layer in layers if isinstance(getattr(layer, "A_log", None), torch.Tensor)), None
    )
    if device is not None and device.type != "npu":
        return None
    npu = getattr(torch, "npu", None)
    if npu is None or not npu.is_available() or not npu.is_initialized():
        return None
    index = device.index if device is not None and device.index is not None else npu.current_device()
    props = npu.get_device_properties(index)
    cube = int(getattr(props, "cube_core_num", 0) or 0)
    vector = int(getattr(props, "vector_core_num", 0) or 0)
    if cube <= 0 and vector <= 0:
        return None
    if cube <= 0:
        cube = max(1, vector // _VECTORS_PER_CUBE)
    if vector <= 0:
        vector = cube * _VECTORS_PER_CUBE
    return cube, vector


def _tilelang_options(config: Any, cube: int | None = None, vector: int | None = None) -> dict[str, Any]:
    """Translate model geometry to per-rank kernel parameters."""
    spec = config.speculative_config
    hf = config.model_config.hf_text_config
    tp = config.parallel_config.tensor_parallel_size
    if tp < 1 or hf.linear_num_key_heads % tp or hf.linear_num_value_heads % tp:
        raise ValueError("A5 recovery TP must divide both GDN head counts")
    dtype = _gdn_checkpoint_dtype(config)
    if dtype == torch.bfloat16:
        state_dtype = "bfloat16"
    elif dtype == torch.float32:
        state_dtype = "float32"
    else:
        raise ValueError("A5 recovery requires BF16 or FP32 checkpoints")
    options: dict[str, Any] = {
        "local_num_k_heads": hf.linear_num_key_heads // tp,
        "local_num_v_heads": hf.linear_num_value_heads // tp,
        "state_dtype": state_dtype,
        "spec_query_len": spec.num_speculative_tokens + 1,
        "head_k_dim": hf.linear_key_head_dim,
        "head_v_dim": hf.linear_value_head_dim,
    }
    # Without hardware counters, use the operator contract's own launch defaults.
    if cube is not None and vector is not None:
        options.update(max_cube_blocks=cube, max_vector_blocks=vector)
    return options


def resolve_tilelang_ops(options: dict[str, Any]):
    # Load the optional package only on selected workers. Its resolver
    # validates head dimensions, GQA and the speculative window.
    if not HAS_TILELANG:
        raise ImportError("A5 RecoverSSM requires upstream TileLang with the Ascend backend")
    tilelang = import_module("vllm_ascend.ops.tilelang.gdn_recoverssm")
    return tilelang.resolve_tilelang_ops(tilelang.GDNRecoverSSMContract(**options))


_KERNELS_ATTR = "_gdn_recoverssm_kernels"


def _kernels(replay: torch.Tensor) -> Any:
    # The replay view belongs to a single worker's cache allocation. Never
    # share a device-specific kernel set through process-global state.
    return getattr(replay, _KERNELS_ATTR, None)


def prepare_gdn_recoverssm(vllm_config: Any, kv_cache_config: Any) -> None:
    """Prepare operators once final cache strides are known, within the JIT warmup window."""
    if not uses_tilelang_gdn_recovery(vllm_config):
        return
    from vllm_ascend.utils import get_mamba_cache_mode

    kernels = None
    forward_ctx = vllm_config.compilation_config.static_forward_context
    capacity = int(vllm_config.scheduler_config.max_num_seqs)
    align = get_mamba_cache_mode(vllm_config.cache_config) == "align"
    spec_query_len = int(vllm_config.speculative_config.num_speculative_tokens) + 1

    for group in kv_cache_config.kv_cache_groups:
        gdn_layers = [
            forward_ctx[name]
            for name in group.layer_names
            if name in forward_ctx and getattr(forward_ctx[name], "use_gdn_recoverssm", False)
        ]
        if not gdn_layers:
            continue
        first_layer = gdn_layers[0]
        if not getattr(first_layer, "kv_cache", None):
            continue
        if kernels is None:
            cube, vector = _resolve_device_core_limits(gdn_layers) or (None, None)
            options = _tilelang_options(vllm_config, cube, vector)
            kernels = resolve_tilelang_ops(options)
            logger.info_once(
                "GDN RecoverSSM using TileLang backend (state_dtype=%s, hk/hv=%d/%d, cube/vec_blocks=%s/%s)",
                options["state_dtype"],
                options["local_num_k_heads"],
                options["local_num_v_heads"],
                cube or "default",
                vector or "default",
            )
        caches = tuple(GDNRecoverSSMLayerCache.from_layer(layer) for layer in gdn_layers)
        conv_history_len = validate_layer_caches(caches, spec_query_len)
        first_cache = caches[0]
        block_size = int(getattr(group.kv_cache_spec, "block_size", 1)) if align else 1
        # Only the operator knows which storage offsets allow Chunked Verify.
        # Keep layer-specific gate dtypes and page pitches in the warmup inputs.
        conv_stride = shared_conv_dim_stride(caches)
        layouts = dict.fromkeys(
            (
                layer.A_log.dtype,
                layer.dt_bias.dtype,
                tuple(cache.checkpoint.stride()),
                cache.checkpoint.storage_offset(),
                tuple(cache.replay.stride()),
            )
            for layer, cache in zip(gdn_layers, caches)
        )
        for a_log_dtype, dt_bias_dtype, checkpoint_stride, offset, replay_stride in layouts:
            kernels.register_warmup(
                a_log_dtype=a_log_dtype,
                dt_bias_dtype=dt_bias_dtype,
                checkpoint_stride=checkpoint_stride,
                checkpoint_offset=offset,
                replay_stride=replay_stride,
                conv_dtype=first_cache.conv.dtype,
                conv_channels=int(first_cache.conv.shape[1]),
                conv_history_len=int(conv_history_len),
                conv_shared_dim_stride=conv_stride,
                num_layers=len(gdn_layers),
                capacity=capacity,
                align=align,
                block_sizes=(block_size,) if align else (),
            )
        for cache in caches:
            setattr(cache.replay, _KERNELS_ATTR, kernels)


def gdn_recoverssm_verify(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    scale: float | None = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Verify strided Q/K/V, reusing a compatible optional output buffer."""
    kernels = _kernels(replay_cache)
    verify = _triton_verify if kernels is None else kernels.verify
    if out is not None and (out.shape != v.shape or out.dtype != v.dtype or not out.is_contiguous()):
        out = None
    return verify(
        A_log,
        a,
        b,
        dt_bias,
        q,
        k,
        v,
        checkpoint_state=checkpoint_state,
        replay_cache=replay_cache,
        query_start_loc=query_start_loc,
        state_indices=state_indices,
        spec_query_len=spec_query_len,
        scale=scale,
        softplus_beta=softplus_beta,
        softplus_threshold=softplus_threshold,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        out=out,
    )


def _create_state_commit_cache_address_stride_table(
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...],
) -> torch.Tensor:
    """Create the cache-kind-major address/stride table consumed by the kernel."""
    return (
        torch.tensor(
            [
                [
                    [cache.checkpoint.data_ptr(), cache.checkpoint.stride(0)],
                    [cache.replay.data_ptr(), cache.replay.stride(0)],
                ]
                for cache in layer_caches
            ],
            dtype=torch.int64,
            device=layer_caches[0].checkpoint.device,
        )
        .permute(1, 2, 0)
        .contiguous()
    )


def _create_conv_cache_address_stride_table(
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...],
) -> torch.Tensor:
    """Create the field-major convolution address/stride table for the kernel."""
    return torch.tensor(
        [[cache.conv.data_ptr(), *cache.conv.stride()] for cache in layer_caches],
        dtype=torch.int64,
        device=layer_caches[0].conv.device,
    ).T.contiguous()


@dataclass(frozen=True)
class _TritonDescriptors:
    plan: GDNRecoverSSMCommitPlan
    reference: GDNRecoverSSMLayerCache
    window: int
    history: int
    conv_dim_stride: int | None
    state_table: torch.Tensor
    conv_views: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class _TileLangDescriptors:
    kernels: Any
    tables: Any


GDNCommitDescriptors = _TritonDescriptors | _TileLangDescriptors


def prepare_gdn_commit(
    caches: tuple[GDNRecoverSSMLayerCache, ...],
    plan: GDNRecoverSSMCommitPlan,
    window: int,
    history: int,
    conv_dim_stride: int | None,
) -> GDNCommitDescriptors:
    cache = caches[0]
    kernels = _kernels(cache.replay)
    if any(_kernels(c.replay) is not kernels for c in caches):
        raise ValueError("GDN RecoverSSM group requires consistently prepared caches")
    state_table = _create_state_commit_cache_address_stride_table(caches)
    conv_table = _create_conv_cache_address_stride_table(caches)
    if kernels is None:
        if cache.checkpoint.device.type == "npu":
            init_device_properties_triton()
        return _TritonDescriptors(plan, cache, window, history, conv_dim_stride, state_table, conv_table.unbind(0))
    return _TileLangDescriptors(
        kernels,
        kernels.prepare_commit(
            plan=plan.storage,
            state_table=state_table,
            conv_table=conv_table,
            checkpoint=cache.checkpoint,
            replay=cache.replay,
            conv=cache.conv,
            window=window,
            history=history,
            conv_dim_stride=conv_dim_stride,
        ),
    )


def gdn_recoverssm_commit(
    descriptors: GDNCommitDescriptors,
    num_accepted_tokens: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    *,
    request_indices: torch.Tensor | None,
    block_table: torch.Tensor | None,
    num_computed_tokens: torch.Tensor | None,
    mamba_block_size: int | None,
    commit_conv: bool,
) -> None:
    """Commit one scheduled group using the same sampler and alignment metadata."""
    if isinstance(descriptors, _TileLangDescriptors):
        descriptors.kernels.commit(
            descriptors.tables,
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            mapping=request_indices,
            table=block_table,
            computed=num_computed_tokens,
            block_size=mamba_block_size,
            commit_conv=commit_conv,
        )
        return
    plan = descriptors.plan
    reference = descriptors.reference
    align_mode = block_table is not None
    # 1. Resolve accepted lengths and both destinations once per request.
    prepare_commit_plan(
        num_accepted_tokens,
        state_indices,
        query_start_loc,
        plan.commit_lens,
        plan.state_commit_lens,
        plan.boundary_commit_lens,
        plan.final_state_indices,
        plan.boundary_state_indices,
        plan.boundary_recovery_lens,
        spec_query_len=descriptors.window,
        null_block_id=NULL_BLOCK_ID,
        request_indices=request_indices,
        block_table=block_table,
        num_computed_tokens=num_computed_tokens,
        mamba_block_size=mamba_block_size,
    )
    # 2. Copy final and optional boundary convolution histories.
    if commit_conv:
        compact_conv_state(
            reference.conv,
            descriptors.conv_views[0],
            descriptors.conv_views[1],
            descriptors.conv_views[2],
            descriptors.conv_views[3],
            state_indices,
            plan.commit_lens,
            plan.final_state_indices,
            plan.boundary_state_indices,
            plan.boundary_recovery_lens,
            conv_history_len=descriptors.history,
            align_mode=align_mode,
            dim_stride=descriptors.conv_dim_stride,
            null_block_id=NULL_BLOCK_ID,
        )
    # 3. Compose accepted records backwards, then merge the checkpoint.
    _triton_commit(
        reference.checkpoint,
        reference.replay,
        descriptors.state_table,
        state_indices,
        plan.commit_lens,
        plan.final_state_indices,
        plan.boundary_state_indices,
        plan.boundary_recovery_lens,
        spec_query_len=descriptors.window,
        align_mode=align_mode,
    )
