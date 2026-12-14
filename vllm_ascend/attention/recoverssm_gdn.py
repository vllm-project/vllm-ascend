# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache binding and commit orchestration for GDN RecoverSSM."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_ascend.ops.tilelang.gdn_recoverssm_adapter import (
    GDNCommitDescriptors,
    GDNRecoverSSMCommitPlan,
    GDNRecoverSSMLayerCache,
    gdn_recoverssm_commit,
    prepare_gdn_commit,
    shared_conv_dim_stride,
    validate_layer_caches,
)


@dataclass
class GDNRecoverSSMCommitContext:
    layer_caches: tuple[GDNRecoverSSMLayerCache, ...]
    commit_plan: GDNRecoverSSMCommitPlan
    spec_query_len: int
    # Number of convolution-history tokens retained after committing the
    # accepted prefix: conv_window_len - spec_query_len + 1.
    conv_history_len: int
    conv_shared_dim_stride: int | None
    _descriptors: GDNCommitDescriptors = field(repr=False)

    @classmethod
    def create(
        cls,
        layers: Sequence[Any],
        *,
        spec_query_len: int,
        max_num_reqs: int,
    ) -> "GDNRecoverSSMCommitContext":
        """Bind named layer caches and allocate reusable commit metadata."""
        if not layers or spec_query_len < 1 or max_num_reqs < 1:
            raise ValueError("GDN RecoverSSM requires layers and positive capacities")
        layer_caches = tuple(GDNRecoverSSMLayerCache.from_layer(layer) for layer in layers)
        history_len = validate_layer_caches(layer_caches, spec_query_len)
        device = layer_caches[0].checkpoint.device
        plan = GDNRecoverSSMCommitPlan.allocate(max_num_reqs, device)
        stride = shared_conv_dim_stride(layer_caches)
        return cls(
            layer_caches=layer_caches,
            commit_plan=plan,
            spec_query_len=spec_query_len,
            conv_history_len=history_len,
            conv_shared_dim_stride=stride,
            _descriptors=prepare_gdn_commit(layer_caches, plan, spec_query_len, history_len, stride),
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
        commit_conv: bool = True,
    ) -> None:
        """Commit each request's accepted prefix into every bound GDN layer."""
        if block_table is not None:
            if num_computed_tokens is None or mamba_block_size is None:
                raise ValueError("GDN RecoverSSM align metadata is incomplete")
            if mamba_block_size < self.spec_query_len:
                raise ValueError("GDN RecoverSSM align block size must cover one speculative window")
            if block_table.ndim != 2 or block_table.shape[1] < 1:
                raise ValueError("GDN RecoverSSM block table must be nonempty and two-dimensional")
            if block_table.dtype not in (torch.int32, torch.int64):
                raise ValueError("GDN RecoverSSM block table must use integer indices")
        elif num_computed_tokens is not None or mamba_block_size is not None:
            raise ValueError("GDN RecoverSSM align metadata is incomplete")
        batch = state_indices.numel()
        if batch > self.commit_plan.capacity or state_indices.ndim != 1 or query_start_loc.shape != (batch + 1,):
            raise ValueError("GDN RecoverSSM commit request metadata exceeds capacity or has incompatible shape")
        if request_indices is not None and (request_indices.ndim != 1 or request_indices.shape[0] < batch):
            raise ValueError("GDN RecoverSSM sampler mapping must be one-dimensional and cover every request")
        if request_indices is None and num_accepted_tokens.numel() < batch:
            raise ValueError("GDN RecoverSSM acceptance counts are too short")
        if num_accepted_tokens.ndim != 1 or (num_computed_tokens is not None and num_computed_tokens.ndim != 1):
            raise ValueError("GDN RecoverSSM requires one-dimensional sampler counts")
        if any(
            t is not None and t.dtype not in (torch.int32, torch.int64)
            for t in (num_accepted_tokens, state_indices, query_start_loc, request_indices, num_computed_tokens)
        ):
            raise ValueError("GDN RecoverSSM requires integer request metadata")
        device = self.layer_caches[0].checkpoint.device
        if any(t.device != device for t in (num_accepted_tokens, state_indices, query_start_loc)):
            raise ValueError("GDN RecoverSSM commit tensors must share the cache device")
        if request_indices is not None and request_indices.device != device:
            raise ValueError("GDN RecoverSSM sampler mapping must be on the cache device")
        if block_table is not None and num_computed_tokens is not None:
            if block_table.device != device or num_computed_tokens.device != device:
                raise ValueError("GDN RecoverSSM align metadata must be on the cache device")
            if request_indices is None and (block_table.shape[0] < batch or num_computed_tokens.numel() < batch):
                raise ValueError("GDN RecoverSSM align metadata must cover the sampler rows")
        if request_indices is not None and request_indices.device.type == "cpu":
            limit = num_accepted_tokens.numel()
            if block_table is not None and num_computed_tokens is not None:
                limit = min(limit, block_table.shape[0], num_computed_tokens.numel())
            if any(not 0 <= row < limit for row in request_indices[:batch].tolist()):
                raise ValueError("GDN RecoverSSM mapping exceeds sampler metadata")
        if not batch:
            return

        gdn_recoverssm_commit(
            self._descriptors,
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            request_indices=request_indices,
            block_table=block_table,
            num_computed_tokens=num_computed_tokens,
            mamba_block_size=mamba_block_size,
            commit_conv=commit_conv,
        )
