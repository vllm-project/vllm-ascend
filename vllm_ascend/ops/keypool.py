# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KeyPool operator interface and implementations for GLM-Next."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F
from vllm import envs as vllm_envs

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang.pool_key_indexer.pool_cache_layout import supports_pool_update

# Ascend NPU / Triton-Ascend 16-bit launch grid (blockDim) limit.
PURE_TRITON_KEYPOOL_MAX_PROGRAMS = 65535
# Limit the vector tile to the measured GLM-5.3 R4/D128 resource footprint.
PURE_TRITON_KEYPOOL_MAX_TILE_ELEMENTS = 4 * 128


def symmetric_int8(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    value = value.float()
    scale = (value.abs().amax(dim=-1) / 127.0).clamp_min(torch.finfo(torch.float16).tiny).to(torch.float16)
    return (value / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8), scale


class KeyPoolOp(ABC):
    """Operator interface for KeyPool compression and cache writeback."""

    def __init__(
        self,
        *,
        head_dim: int,
        pool_size: int,
        wk_weights_proj: Any,
        compress_gate: torch.Tensor,
        compress_ape: torch.Tensor,
        k_norm: Any,
    ) -> None:
        self.head_dim = head_dim
        self.pool_size = pool_size
        self.wk_weights_proj = wk_weights_proj
        self.compress_gate = compress_gate
        self.compress_ape = compress_ape
        self.k_norm = k_norm

    def update_parameters(self, *, compress_gate: torch.Tensor, compress_ape: torch.Tensor) -> None:
        """Refresh cached parameter references from the owning module.

        The offloader may temporarily replace parameters via functional_call,
        so reading them from the owning module at execution/refit time avoids
        retaining stale CPU or unloaded parameter objects.
        """
        self.compress_gate = compress_gate
        self.compress_ape = compress_ape

    @abstractmethod
    def bind_ops(
        self,
        *,
        prepare_keypool_state: Callable[..., Any],
        key_pool: Callable[..., Any],
        gather_retained_hidden: Callable[..., Any],
        write_keypool_caches: Callable[..., Any],
        fused_keypool_and_write_caches: Callable[..., Any],
    ) -> None:
        """Bind loaded native/Triton operator callables."""

    @abstractmethod
    def process_weights_after_loading(self) -> None:
        """Prepare or refill derived weights without moving graph-captured storage."""

    @abstractmethod
    def is_eligible(
        self,
        hidden_states: torch.Tensor,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_metadata: Any,
        tail_metadata: Any,
    ) -> bool:
        """Return whether this implementation can handle the current runtime batch."""

    @abstractmethod
    def update_caches(
        self,
        hidden_states: torch.Tensor,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_scale_cache: torch.Tensor | None,
        indexer_metadata: Any,
        cache_metadata: Any,
        tail_metadata: Any,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Update both caches and optionally return the quantized query and score factors."""


class CANNKeyPoolOp(KeyPoolOp):
    """Universal CANN KeyPool implementation supporting all dtypes, shapes, and modes."""

    def __init__(
        self,
        *,
        tail_cache: Any = None,
        prepare_keypool_state: Callable[..., Any] | None = None,
        key_pool: Callable[..., Any] | None = None,
        gather_retained_hidden: Callable[..., Any] | None = None,
        write_keypool_caches: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.tail_cache = tail_cache
        self._prepare_keypool_state = prepare_keypool_state
        self._key_pool = key_pool
        self._gather_retained_hidden = gather_retained_hidden
        self._write_keypool_caches = write_keypool_caches
        self._kg_weight: torch.Tensor | None = None

    def process_weights_after_loading(self) -> None:
        # Only speculative rollback rows are projected here; plain decode
        # keeps the tail ring at its compress ratio and never reads the
        # stacked weight, so skip the allocation that would stay unused.
        if getattr(self.tail_cache, "ring_capacity", 0) <= getattr(self.tail_cache, "compress_ratio", 0):
            return
        key = self.wk_weights_proj.weight[: self.head_dim].detach()
        gate = self.compress_gate.detach()
        if key.dtype != gate.dtype or key.shape != gate.shape:
            if self._kg_weight is not None:
                raise RuntimeError(
                    "Cannot refit packed KeyPool weights: key/gate dtype or shape changed "
                    f"(key={key.dtype}{tuple(key.shape)}, gate={gate.dtype}{tuple(gate.shape)})."
                )
            return
        if self._kg_weight is None:
            self._kg_weight = torch.cat((key, gate), dim=0)
        else:
            # Preserve the address used by captured graphs on refit.
            self._kg_weight[: self.head_dim].copy_(key)
            self._kg_weight[self.head_dim :].copy_(gate)

    def _project_tail_key_gate(
        self,
        tail_hidden: torch.Tensor,
        norm_weight: torch.Tensor | None,
        norm_bias: torch.Tensor | None,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project the MTP rollback rows into the tail key and gate halves."""
        if self._kg_weight is not None:
            fused = F.linear(tail_hidden, self._kg_weight).float()
            # The kernel adds `cols - head_dim` to the gate pointer, so it must
            # start at the second half rather than at the row start.
            tail_gate = fused[:, self.head_dim :]
            if norm_weight is None:
                return fused, tail_gate
            tail_key = F.layer_norm(fused[:, : self.head_dim], (self.head_dim,), norm_weight, norm_bias, norm_eps)
            return tail_key, tail_gate
        key_weight = self.wk_weights_proj.weight[: self.head_dim]
        gate_weight = self.compress_gate
        tail_key = F.linear(tail_hidden, key_weight).float()
        if norm_weight is not None:
            tail_key = F.layer_norm(tail_key, (self.head_dim,), norm_weight, norm_bias, norm_eps)
        tail_gate = F.linear(tail_hidden, gate_weight).float()
        return tail_key, tail_gate

    def bind_ops(
        self,
        *,
        prepare_keypool_state: Callable[..., Any],
        key_pool: Callable[..., Any],
        gather_retained_hidden: Callable[..., Any],
        write_keypool_caches: Callable[..., Any],
        fused_keypool_and_write_caches: Callable[..., Any],
    ) -> None:
        del fused_keypool_and_write_caches
        self._prepare_keypool_state = prepare_keypool_state
        self._key_pool = key_pool
        self._gather_retained_hidden = gather_retained_hidden
        self._write_keypool_caches = write_keypool_caches

    def is_eligible(
        self,
        hidden_states: torch.Tensor,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_metadata: Any,
        tail_metadata: Any,
    ) -> bool:
        del hidden_states, indexer_cache, tail_cache, indexer_metadata, tail_metadata
        return True

    def update_caches(
        self,
        hidden_states: torch.Tensor,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_scale_cache: torch.Tensor | None,
        indexer_metadata: Any,
        cache_metadata: Any,
        tail_metadata: Any,
    ) -> None:
        del indexer_metadata
        assert self._prepare_keypool_state is not None
        assert self._key_pool is not None
        assert self._gather_retained_hidden is not None
        assert self._write_keypool_caches is not None

        norm_weight, norm_bias = self.k_norm.weight, self.k_norm.bias
        norm_eps = getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", 1e-6))
        # Read live parameters for refits and weight offloading.
        key_weight = self.wk_weights_proj.weight[: self.head_dim]
        gate_weight = self.compress_gate
        # CANN can update the tail before other cores finish reading history.
        state = self._prepare_keypool_state(tail_cache, cache_metadata.start_pos, tail_metadata, self.pool_size)
        pooled_key = self._key_pool(
            hidden_states,
            key_weight,
            gate_weight,
            self.compress_ape,
            state,
            cache_metadata.keypool_state_table,
            cache_metadata.keypool_start_offsets,
            norm_weight=norm_weight,
            norm_bias=norm_bias,
            cu_seqlens=cache_metadata.query_start_loc,
            cmp_ratio=self.pool_size,
            norm_eps=norm_eps,
        )
        if indexer_cache.dtype == torch.int8:
            pooled_key, pooled_scales = symmetric_int8(pooled_key)
        else:
            pooled_scales = None
        tail_key = tail_gate = None
        if tail_metadata.cann_inputs.retained_indices is not None:
            # Re-project the live MTP rollback window missing from CANN state.
            tail_hidden = self._gather_retained_hidden(hidden_states, tail_metadata.cann_inputs.retained_indices)
            tail_key, tail_gate = self._project_tail_key_gate(tail_hidden, norm_weight, norm_bias, norm_eps)
        self._write_keypool_caches(
            tail_cache,
            indexer_cache,
            tail_key,
            tail_gate,
            pooled_key,
            cache_metadata,
            tail_metadata,
            state,
            scale_cache=indexer_scale_cache,
            pooled_scales=pooled_scales,
        )


class TritonFusedKeyPoolOp(KeyPoolOp):
    """Fused Triton KeyPool for eligible short decode, delegating fallback to another KeyPoolOp."""

    def __init__(
        self,
        *,
        fallback: KeyPoolOp,
        fused_keypool_and_write_caches: Callable[..., Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._fallback = fallback
        self._fused_keypool_and_write_caches = fused_keypool_and_write_caches
        self._key_gate_weight: torch.Tensor | None = None

    @staticmethod
    def supports_config(
        *,
        head_dim: int,
        pool_size: int,
        cache_dtype: torch.dtype,
        offload_config: Any = None,
    ) -> bool:
        pool_tile = (1 << (pool_size - 1).bit_length()) * (1 << (head_dim - 1).bit_length())
        # BF16 decode can use packed projections on A2, A3, and A5.
        # Runtime eligibility checks FP8 hardware capability separately.
        return (
            not vllm_envs.VLLM_BATCH_INVARIANT
            and pool_tile <= PURE_TRITON_KEYPOOL_MAX_TILE_ELEMENTS
            and cache_dtype != torch.int8
            and (
                offload_config is None
                or (offload_config.uva.cpu_offload_gb == 0 and offload_config.prefetch.offload_group_size == 0)
            )
        )

    def update_parameters(self, *, compress_gate: torch.Tensor, compress_ape: torch.Tensor) -> None:
        super().update_parameters(compress_gate=compress_gate, compress_ape=compress_ape)
        self._fallback.update_parameters(compress_gate=compress_gate, compress_ape=compress_ape)

    def bind_ops(
        self,
        *,
        prepare_keypool_state: Callable[..., Any],
        key_pool: Callable[..., Any],
        gather_retained_hidden: Callable[..., Any],
        write_keypool_caches: Callable[..., Any],
        fused_keypool_and_write_caches: Callable[..., Any],
    ) -> None:
        self._fused_keypool_and_write_caches = fused_keypool_and_write_caches
        self._fallback.bind_ops(
            prepare_keypool_state=prepare_keypool_state,
            key_pool=key_pool,
            gather_retained_hidden=gather_retained_hidden,
            write_keypool_caches=write_keypool_caches,
            fused_keypool_and_write_caches=fused_keypool_and_write_caches,
        )

    def process_weights_after_loading(self) -> None:
        self._fallback.process_weights_after_loading()
        if isinstance(self._fallback, CANNKeyPoolOp) and self._fallback._kg_weight is not None:
            self._key_gate_weight = self._fallback._kg_weight
            return
        key = self.wk_weights_proj.weight[: self.head_dim].detach()
        gate = self.compress_gate.detach()
        if key.dtype != gate.dtype or key.shape != gate.shape:
            if self._key_gate_weight is not None:
                raise RuntimeError(
                    "Cannot refit packed KeyPool weights: key/gate dtype or shape changed "
                    f"(key={key.dtype}{tuple(key.shape)}, gate={gate.dtype}{tuple(gate.shape)})."
                )
            return
        if self._key_gate_weight is None:
            self._key_gate_weight = torch.cat((key, gate), dim=0)
        else:
            # Preserve the address used by captured decode graphs on refit.
            self._key_gate_weight[: self.head_dim].copy_(key)
            self._key_gate_weight[self.head_dim :].copy_(gate)

    def project(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self._key_gate_weight is not None
        return F.linear(hidden_states, self._key_gate_weight)

    def is_eligible(
        self,
        hidden_states: torch.Tensor,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_metadata: Any,
        tail_metadata: Any,
    ) -> bool:
        inputs = tail_metadata.cann_inputs
        norm_weight, norm_bias = self.k_norm.weight, self.k_norm.bias
        fp8 = indexer_cache.dtype == torch.float8_e4m3fn
        int8 = indexer_cache.dtype == torch.int8
        num_reqs, tail_width = inputs.write_indices.shape
        decode_query_bound = tail_metadata.decode_query_bound
        pools_per_request = (decode_query_bound + self.pool_size - 1) // self.pool_size
        total_programs = (tail_width + pools_per_request) * num_reqs
        # A pool reads at most R - 1 ring rows immediately before the query.
        # The query and that prefix together fit in one ring revolution.
        return (
            self._key_gate_weight is not None
            and decode_query_bound > 0
            and 0 < total_programs <= PURE_TRITON_KEYPOOL_MAX_PROGRAMS
            and hidden_states.dtype == self._key_gate_weight.dtype
            and hidden_states.device == self._key_gate_weight.device
            and norm_weight is not None
            and norm_bias is not None
            and indexer_metadata.pcp_hidden_restore_indices is None
            and not int8
            and (not fp8 or get_current_hardware_profile().supports(HardwareCapability.INDEXER_QUANT_CACHE))
            and inputs.page_rows * tail_cache.shape[-1] == tail_cache.stride(0)
            and tail_cache.stride(1) == tail_cache.shape[-1]
            and tail_cache.stride(2) == 1
        )

    def update_caches(
        self,
        hidden_states: torch.Tensor,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_scale_cache: torch.Tensor | None,
        indexer_metadata: Any,
        cache_metadata: Any,
        tail_metadata: Any,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.is_eligible(hidden_states, indexer_cache, tail_cache, indexer_metadata, tail_metadata):
            self._fallback.update_caches(
                hidden_states,
                indexer_cache,
                tail_cache,
                indexer_scale_cache,
                indexer_metadata,
                cache_metadata,
                tail_metadata,
            )
            return None
        assert self._fused_keypool_and_write_caches is not None
        norm_weight, norm_bias = self.k_norm.weight, self.k_norm.bias
        norm_eps = getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", 1e-6))
        token_kv = self.project(hidden_states)
        self._fused_keypool_and_write_caches(
            token_kv,
            tail_cache,
            indexer_cache,
            indexer_scale_cache,
            cache_metadata,
            tail_metadata,
            norm_weight,
            norm_bias,
            self.compress_ape,
            norm_eps,
            tail_metadata.decode_query_bound,
        )
        return None


class TileLangKeyPoolOp(TritonFusedKeyPoolOp):
    """Extend the packed decode path to FP8 pool updates outside short decode."""

    def __init__(self, *, tilelang_ops: Any, num_heads: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._ops = tilelang_ops
        self._num_heads = num_heads

    def supports_layout(self, key, scales, tail, *, hidden=None, page_rows=None) -> bool:
        weight = self._key_gate_weight
        return (
            weight is not None
            and weight.dtype == torch.bfloat16
            and weight.device == key.device
            and self.k_norm.weight is not None
            and self.k_norm.bias is not None
            and supports_pool_update(
                key,
                scales,
                tail,
                self.compress_ape,
                self._num_heads,
                self.head_dim,
                self.pool_size,
                hidden=hidden,
                page_rows=page_rows,
            )
        )

    def update_caches(
        self,
        hidden_states: torch.Tensor,
        indexer_cache: torch.Tensor,
        tail_cache: torch.Tensor,
        indexer_scale_cache: torch.Tensor | None,
        indexer_metadata: Any,
        cache_metadata: Any,
        tail_metadata: Any,
        *,
        query: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
        keys_projected: bool = False,
        pairwise_prob_sum: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        inputs = tail_metadata.cann_inputs
        scales = None
        if (
            not indexer_metadata.is_pcp_prefill
            and (not tail_metadata.decode_query_bound or indexer_metadata.pcp_hidden_restore_indices is not None)
            and indexer_scale_cache is not None
        ):
            scales = indexer_scale_cache.view(*indexer_cache.shape[:2])
        if scales is not None and self.supports_layout(
            indexer_cache, scales, tail_cache, hidden=hidden_states, page_rows=inputs.page_rows
        ):
            result = self._ops.prepare_pool_update(
                hidden_states,
                self._key_gate_weight,
                self.k_norm.weight,
                self.k_norm.bias,
                getattr(self.k_norm, "eps", getattr(self.k_norm, "variance_epsilon", 1e-6)),
                self.compress_ape,
                indexer_cache,
                scales,
                tail_cache,
                cache_metadata.query_start_loc,
                cache_metadata.start_pos,
                cache_metadata.slot_mapping,
                inputs.history_indices,
                inputs.write_indices,
                inputs.retained_indices,
                query=query,
                weights=weights,
                keys_projected=keys_projected,
                pairwise_prob_sum=pairwise_prob_sum,
            )
            if result is not NotImplemented:
                return result
        if keys_projected:
            raise RuntimeError("Projected PCP keys require the TileLang pooled-cache layout.")
        return super().update_caches(
            hidden_states,
            indexer_cache,
            tail_cache,
            indexer_scale_cache,
            indexer_metadata,
            cache_metadata,
            tail_metadata,
        )


def build_keypool_op(
    *,
    head_dim: int,
    pool_size: int,
    cache_dtype: torch.dtype,
    offload_config: Any,
    wk_weights_proj: Any,
    compress_gate: torch.Tensor,
    compress_ape: torch.Tensor,
    k_norm: Any,
    tail_cache: Any = None,
    tilelang_ops: Any = None,
    num_heads: int = 0,
) -> KeyPoolOp:
    """Build the KeyPool operator chain for the active model/runtime config."""
    common = dict(
        head_dim=head_dim,
        pool_size=pool_size,
        wk_weights_proj=wk_weights_proj,
        compress_gate=compress_gate,
        compress_ape=compress_ape,
        k_norm=k_norm,
    )
    cann_op = CANNKeyPoolOp(tail_cache=tail_cache, **common)
    if TritonFusedKeyPoolOp.supports_config(
        head_dim=head_dim,
        pool_size=pool_size,
        cache_dtype=cache_dtype,
        offload_config=offload_config,
    ):
        if tilelang_ops is not None:
            return TileLangKeyPoolOp(fallback=cann_op, tilelang_ops=tilelang_ops, num_heads=num_heads, **common)
        return TritonFusedKeyPoolOp(fallback=cann_op, **common)
    return cann_op
