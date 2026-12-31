# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapt KDA Verify and the sampler's Commit callback to the available operators."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
from vllm.logger import logger

from vllm_ascend.ascend_forward_context import get_mrv2_in_profile_run
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang.kda import commit as _commit
from vllm_ascend.ops.tilelang.kda import verify as _verify
from vllm_ascend.ops.triton.kda import recoverssm as _native
from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace

if TYPE_CHECKING:
    from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords

__all__ = ["Commit", "CommitContext", "Verify", "prepare_verify"]


def prepare_verify(config, layer) -> tuple["AscendKDARecords", "Verify"]:
    """Allocate layer records after worker device selection, since importing the allocator loads FLA."""
    from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords

    device = layer.A_log.device
    heads, dim, window = layer.local_num_heads, layer.head_dim, layer.num_spec + 1
    dtype = config.model_config.dtype
    capacity = config.scheduler_config.max_num_seqs
    state_dtype = layer.get_state_dtype()[1]
    workspace = None
    if (
        layer.pcp_size == 1
        and state_dtype == torch.bfloat16
        and get_current_hardware_profile().supports(HardwareCapability.KDA_CHUNKED_VERIFY)
    ):
        workspace = KDAChunkedVerifyWorkspace.for_worker(capacity, heads, device, window=window)
        if workspace is not None:
            logger.info_once("Enabled KDA RecoverSSM chunked verification for MTP%d.", window - 1)
    records = AscendKDARecords.allocate(
        capacity, heads, window, dim, dtype, device, verify_dtype=torch.float32, chunked_workspace=workspace
    )
    impl = _verify.GlmVerify.prepare(records, state_dtype) if config.kernel_config.enable_jit_warmup else None
    return records, Verify(impl)


@dataclass(frozen=True)
class Verify:
    """One layer's optional fusion and standalone verification share the same records."""

    _impl: _verify.GlmVerify | None

    def bind(self, layer, cache, conv_weight, *, refit=False):
        impl = self._impl
        if impl is None or (refit and not impl.is_bound):
            return
        if not cache or get_mrv2_in_profile_run():
            impl.unbind()
            return
        history, state = cache
        inputs = state, history, layer.recoverssm_records, layer.A_log, layer.dt_bias, layer.kda_lower_bound
        impl.bind(*inputs, conv_weight=conv_weight, norm=layer.o_norm, warmup=not refit)

    def try_fused(self, qkv, raw_g, beta, gate, history, state, records, starts, indices, out) -> bool:
        return self._impl is not None and self._impl.try_fused(
            qkv, raw_g, beta, gate, history, state, records, starts, indices, out
        )

    def verify(
        self, q, k, v, raw_g, beta, a_log, bias, lower_bound, state, records, starts, indices, *, out
    ) -> torch.Tensor:
        if self._impl is not None:
            result = self._impl.try_verify(q, k, v, raw_g, beta, state, records, starts, indices, out)
            if result is not None:
                return result
        inputs = q, k, v, raw_g, beta, a_log.reshape(-1), bias, lower_bound, state
        return _native.kda_recoverssm_verify(
            *inputs,
            records.correction,
            records.key_gate,
            starts,
            indices,
            records.correction.shape[2],
            out=out,
            decay_cache=records.decay_cache,
            normalized_key_cache=records.normalized_key_cache,
            chunked_workspace=records.chunked_workspace,
        )


class CommitContext(Protocol):
    """The builder checks cache identity and the sampler submits accepted lengths."""

    def is_bound_to(self, layers) -> bool: ...

    def commit(
        self,
        num_accepted_tokens,
        state_indices,
        query_start_loc,
        request_indices=None,
        block_table=None,
        num_computed_tokens=None,
        mamba_block_size=None,
    ) -> None: ...


class Commit:
    """Register a group's warmup before KV allocation and bind its final page views later."""

    def __init__(self, config, layer_names, device, block_size):
        self.window = 1 + config.num_speculative_tokens
        self.capacity = config.scheduler_config.max_num_seqs
        self._kernels = None
        kernel_config = getattr(config, "kernel_config", None)
        if not layer_names or not getattr(kernel_config, "enable_jit_warmup", False) or get_mrv2_in_profile_run():
            return
        layer = config.compilation_config.static_forward_context[layer_names[0]]
        conv_dtype, state_dtype = layer.get_state_dtype()
        self._kernels = _commit.CommitKernels.prepare(
            device=device,
            heads=layer.local_num_heads,
            layers=len(layer_names),
            capacity=self.capacity,
            window=self.window,
            conv_dtype=conv_dtype,
            state_dtype=state_dtype,
            block_size=block_size if config.cache_config.enable_prefix_caching else None,
        )

    def bind(self, layers) -> CommitContext:
        context = _native.KDARecoverSSMCommitContext.create(
            layers, spec_query_len=self.window, max_num_reqs=self.capacity
        )
        bound = self._kernels.bind(context) if self._kernels is not None else None
        if bound is None:
            return context
        return _CommitDispatch(context, bound)


@dataclass(frozen=True)
class _CommitDispatch:
    _native_context: _native.KDARecoverSSMCommitContext
    _bound: _commit.BoundCommit

    def is_bound_to(self, layers) -> bool:
        return self._native_context.is_bound_to(layers)

    def commit(self, *args, **kwargs) -> None:
        if not self._bound.try_commit(*args, **kwargs):
            self._native_context.commit(*args, **kwargs)
