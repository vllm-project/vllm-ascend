# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared KDA RecoverSSM cache binding and accepted-prefix commit plan."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.ops.triton.mamba.compact_conv_state import compact_conv_state
from vllm_ascend.ops.triton.mamba.prepare_commit_plan import prepare_commit_plan
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

if TYPE_CHECKING:
    from vllm_ascend.ops.tilelang.kda.commit import CommitKernel

TILELANG_COMMIT_ATTRIBUTE = "_ascend_tilelang_kda_commit"


@dataclass
class KDARecoverSSMCommitContext:
    conv_states: tuple[torch.Tensor, ...]
    conv_state_base_addrs: torch.Tensor
    conv_state_block_strides: torch.Tensor
    conv_state_dim_strides: torch.Tensor
    conv_state_token_strides: torch.Tensor
    conv_history_len: int
    checkpoints: tuple[torch.Tensor, ...]
    state_base_addrs: torch.Tensor
    state_block_strides: torch.Tensor
    correction_caches: tuple[torch.Tensor, ...]
    correction_cache_base_addrs: torch.Tensor
    correction_cache_block_strides: torch.Tensor
    decay_caches: tuple[torch.Tensor, ...]
    decay_base_addrs: torch.Tensor
    normalized_key_caches: tuple[torch.Tensor, ...]
    normalized_key_base_addrs: torch.Tensor
    kg_caches: tuple[torch.Tensor, ...]
    commit_lens: torch.Tensor
    state_commit_lens: torch.Tensor
    boundary_commit_lens: torch.Tensor
    final_state_indices: torch.Tensor
    boundary_state_indices: torch.Tensor
    boundary_recovery_lens: torch.Tensor
    spec_query_len: int
    conv_dim_stride: int | None
    cache_bindings: tuple[tuple[torch.Tensor, ...], ...]
    tilelang_commit: "CommitKernel | None" = None

    def is_bound_to(self, layers: Sequence[Any]) -> bool:
        """Detect cache or scratch-buffer replacement between worker bindings."""
        if len(layers) != len(self.cache_bindings):
            return False
        for index, (layer, caches) in enumerate(zip(layers, self.cache_bindings)):
            if len(layer.kv_cache) != len(caches) or any(a is not b for a, b in zip(layer.kv_cache, caches)):
                return False
            records = layer.recoverssm_records
            if (
                records.correction is not self.correction_caches[index]
                or records.key_gate is not self.kg_caches[index]
                or records.decay_cache is not self.decay_caches[index]
                or records.normalized_key_cache is not self.normalized_key_caches[index]
            ):
                return False
        kernel = getattr(self.correction_caches[0], TILELANG_COMMIT_ATTRIBUTE, None)
        if kernel is self.tilelang_commit:
            return True
        return self.tilelang_commit is None and not kernel.supports(
            self.checkpoints, self.correction_caches, self.decay_caches[0].dtype
        )

    @classmethod
    def create(
        cls,
        layers: Sequence[Any],
        *,
        spec_query_len: int,
        max_num_reqs: int,
        backend: Literal["cute", "triton"] = "triton",
    ) -> "KDARecoverSSMCommitContext":
        """Bind layer-owned page views and allocate reusable commit-plan buffers.

        ``backend`` is accepted for signature compatibility with the upstream
        factory. Ascend chooses the ordinary state update at KV binding
        and keeps boundary recovery on the shared Triton plan.
        """
        del backend
        if not layers:
            raise ValueError("KDA RecoverSSM commit requires at least one layer")
        if any(len(layer.kv_cache) != 2 for layer in layers):
            raise ValueError("KDA RecoverSSM requires convolution and checkpoint caches")
        init_device_properties_triton()

        conv_states = [layer.kv_cache[0] for layer in layers]
        if not is_conv_state_dim_first():
            conv_states = [state.transpose(-1, -2) for state in conv_states]
        checkpoints = [layer.kv_cache[1] for layer in layers]
        correction_caches = [layer.recoverssm_records.correction for layer in layers]
        kg_caches = [layer.recoverssm_records.key_gate for layer in layers]

        state_ref = checkpoints[0]
        if state_ref.ndim != 4:
            raise ValueError("KDA RecoverSSM checkpoint must be four-dimensional")
        num_blocks, num_heads, value_dim, key_dim = state_ref.shape
        for state in checkpoints:
            if (
                state.shape != state_ref.shape
                or state.dtype != state_ref.dtype
                or state.device != state_ref.device
                or state.stride()[1:] != state_ref.stride()[1:]
            ):
                raise ValueError("KDA RecoverSSM layers need matching checkpoint layout")
        correction_ref = correction_caches[0]
        if correction_ref.ndim != 4 or correction_ref.shape[0] < max_num_reqs:
            raise ValueError("KDA RecoverSSM record capacity is smaller than max_num_reqs")
        record_capacity = correction_ref.shape[0]
        expected_correction_shape = (
            record_capacity,
            num_heads,
            spec_query_len,
            value_dim,
        )
        for correction_cache in correction_caches:
            if (
                correction_cache.shape != expected_correction_shape
                or correction_cache.dtype != torch.float32
                or correction_cache.device != state_ref.device
                or correction_cache.stride()[1:] != correction_ref.stride()[1:]
            ):
                raise ValueError(f"KDA RecoverSSM correction buffers need float32 shape {expected_correction_shape}")
        expected_kg_shape = (record_capacity, num_heads, spec_query_len, 2 * key_dim)
        kg_ref = kg_caches[0]
        for kg_cache in kg_caches:
            if (
                kg_cache.shape != expected_kg_shape
                or kg_cache.dtype != kg_ref.dtype
                or kg_cache.device != state_ref.device
                or kg_cache.stride()[1:] != kg_ref.stride()[1:]
            ):
                raise ValueError(f"KDA RecoverSSM key/gate buffers need shape {expected_kg_shape}")

        conv_ref = conv_states[0]
        if conv_ref.ndim != 3:
            raise ValueError("KDA RecoverSSM conv state must be three-dimensional")
        conv_dim, conv_state_len = conv_ref.shape[1:]
        conv_history_len = conv_state_len - spec_query_len + 1
        if conv_history_len <= 0:
            raise ValueError("KDA RecoverSSM conv state is shorter than its window")
        for conv_state in conv_states:
            if (
                conv_state.shape != conv_ref.shape
                or conv_state.dtype != conv_ref.dtype
                or conv_state.device != state_ref.device
                or conv_state.shape[0] != num_blocks
            ):
                raise ValueError("KDA RecoverSSM layers need matching conv state")

        device = state_ref.device

        def _base_addrs(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.data_ptr() for tensor in tensors],
                dtype=torch.int64,
                device=device,
            )

        def _block_strides(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
            return torch.tensor(
                [tensor.stride(0) for tensor in tensors],
                dtype=torch.int64,
                device=device,
            )

        decay_caches = tuple(layer.recoverssm_records.decay_cache for layer in layers)
        normalized_key_caches = tuple(layer.recoverssm_records.normalized_key_cache for layer in layers)
        # Commit uses one pointer type for the dense records of every layer.
        verify_dtype = decay_caches[0].dtype
        if verify_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("KDA RecoverSSM record buffers need bfloat16 or float32")
        expected_record_shape = (record_capacity, num_heads, spec_query_len, key_dim)
        for record_cache in (*decay_caches, *normalized_key_caches):
            if (
                record_cache.shape != expected_record_shape
                or record_cache.dtype != verify_dtype
                or record_cache.device != state_ref.device
                or not record_cache.is_contiguous()
            ):
                raise ValueError(
                    f"KDA RecoverSSM record buffers need contiguous {verify_dtype} shape {expected_record_shape}"
                )
        decay_base_addrs = _base_addrs(decay_caches)
        normalized_key_base_addrs = _base_addrs(normalized_key_caches)

        tilelang_commit = getattr(correction_ref, TILELANG_COMMIT_ATTRIBUTE, None)
        if tilelang_commit is not None and not tilelang_commit.supports(checkpoints, correction_caches, verify_dtype):
            tilelang_commit = None

        return cls(
            tilelang_commit=tilelang_commit,
            decay_caches=decay_caches,
            decay_base_addrs=decay_base_addrs,
            normalized_key_caches=normalized_key_caches,
            normalized_key_base_addrs=normalized_key_base_addrs,
            conv_states=tuple(conv_states),
            conv_state_base_addrs=_base_addrs(conv_states),
            conv_state_block_strides=_block_strides(conv_states),
            conv_state_dim_strides=torch.tensor(
                [state.stride(1) for state in conv_states],
                dtype=torch.int64,
                device=device,
            ),
            conv_state_token_strides=torch.tensor(
                [state.stride(2) for state in conv_states],
                dtype=torch.int64,
                device=device,
            ),
            conv_history_len=conv_history_len,
            checkpoints=tuple(checkpoints),
            state_base_addrs=_base_addrs(checkpoints),
            state_block_strides=_block_strides(checkpoints),
            correction_caches=tuple(correction_caches),
            correction_cache_base_addrs=_base_addrs(correction_caches),
            correction_cache_block_strides=_block_strides(correction_caches),
            kg_caches=tuple(kg_caches),
            commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            state_commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_commit_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            final_state_indices=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_state_indices=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            boundary_recovery_lens=torch.empty(max_num_reqs, dtype=torch.int32, device=device),
            spec_query_len=spec_query_len,
            conv_dim_stride=(
                conv_ref.stride(1) if all(state.stride(1) == conv_ref.stride(1) for state in conv_states) else None
            ),
            cache_bindings=tuple(tuple(layer.kv_cache) for layer in layers),
        )

    def commit(
        self,
        num_accepted_tokens: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
    ) -> None:
        """Fold accepted KDA and convolution inputs into every layer."""
        # The original Triton module re-exports this context for compatibility.
        from vllm_ascend.ops.triton.kda.recoverssm import commit_kda_state

        batch = state_indices.shape[0]
        if batch == 0:
            return
        if batch > self.commit_lens.shape[0]:
            raise ValueError("KDA RecoverSSM commit batch exceeds its plan capacity")
        if query_start_loc.shape[0] != batch + 1:
            raise ValueError("KDA RecoverSSM commit metadata is incompatible")
        if request_indices is not None and request_indices.shape[0] < batch:
            raise ValueError("KDA RecoverSSM request mapping is too short")
        align_args = (block_table, num_computed_tokens, mamba_block_size)
        if any(arg is not None for arg in align_args) and any(arg is None for arg in align_args):
            raise ValueError("KDA RecoverSSM align metadata is incomplete")
        if mamba_block_size is not None and mamba_block_size < self.spec_query_len:
            raise ValueError("KDA RecoverSSM align block size must cover one speculative window")
        if block_table is not None and block_table.ndim != 2:
            raise ValueError("KDA RecoverSSM block table must be two-dimensional")
        device = self.checkpoints[0].device
        if (
            any(
                tensor.device != device
                for tensor in (
                    num_accepted_tokens,
                    state_indices,
                    query_start_loc,
                )
            )
            or (request_indices is not None and request_indices.device != device)
            or (block_table is not None and block_table.device != device)
            or (num_computed_tokens is not None and num_computed_tokens.device != device)
        ):
            raise ValueError("KDA RecoverSSM commit inputs must be on the same device")

        prepare_commit_plan(
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            self.commit_lens,
            self.state_commit_lens,
            self.boundary_commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            spec_query_len=self.spec_query_len,
            null_block_id=NULL_BLOCK_ID,
            request_indices=request_indices,
            block_table=block_table,
            num_computed_tokens=num_computed_tokens,
            mamba_block_size=mamba_block_size,
        )
        compact_conv_state(
            self.conv_states[0],
            self.conv_state_base_addrs,
            self.conv_state_block_strides,
            self.conv_state_dim_strides,
            self.conv_state_token_strides,
            state_indices,
            self.commit_lens,
            self.final_state_indices,
            self.boundary_state_indices,
            self.boundary_recovery_lens,
            conv_history_len=self.conv_history_len,
            align_mode=block_table is not None,
            dim_stride=self.conv_dim_stride,
            null_block_id=NULL_BLOCK_ID,
        )

        align_mode = block_table is not None
        lengths = self.state_commit_lens if align_mode else self.commit_lens

        if self.tilelang_commit is None or not self.tilelang_commit(self, state_indices, lengths):
            commit_kda_state(self, state_indices, lengths, boundary=False)
        if align_mode:
            # The plan gives boundary rows zero ordinary length and vice versa.
            commit_kda_state(self, state_indices, self.boundary_commit_lens, boundary=True)
