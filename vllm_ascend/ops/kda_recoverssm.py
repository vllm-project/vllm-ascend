# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch KDA RecoverSSM Verify and Commit independently for the same records."""

from typing import TYPE_CHECKING

import torch
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang.kda.commit import BoundCommit, CommitKernels
from vllm_ascend.ops.tilelang.kda.verify import GlmVerify
from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace
from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext, kda_recoverssm_verify

if TYPE_CHECKING:
    from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords

__all__ = ["CommitKernels", "GlmVerify", "KDACommitContext", "prepare_verify", "verify"]


def prepare_verify(
    *,
    device: torch.device,
    heads: int,
    head_dim: int,
    capacity: int,
    window: int,
    dtype: torch.dtype,
    state_dtype: torch.dtype,
    pcp_size: int,
    enable_jit_warmup: bool,
) -> tuple["AscendKDARecords", GlmVerify | None]:
    # The upstream record allocator imports FLA. Wait until the worker has selected its device.
    from vllm_ascend.ops.kda_recoverssm_records import AscendKDARecords

    workspace = None
    if (
        pcp_size == 1
        and state_dtype == torch.bfloat16
        and get_current_hardware_profile().supports(HardwareCapability.KDA_CHUNKED_VERIFY)
    ):
        workspace = KDAChunkedVerifyWorkspace.for_worker(capacity, heads, device, window=window)
        if workspace is not None:
            logger.info_once("Enabled KDA RecoverSSM chunked verification for MTP%d.", window - 1)
    records = AscendKDARecords.allocate(
        capacity, heads, window, head_dim, dtype, device, verify_dtype=torch.float32, chunked_workspace=workspace
    )
    return records, GlmVerify.prepare(records, state_dtype) if enable_jit_warmup else None


def verify(
    q,
    k,
    v,
    raw_g,
    beta,
    a_log,
    bias,
    lower_bound,
    state,
    records: "AscendKDARecords",
    starts,
    indices,
    *,
    verifier: GlmVerify | None,
    out: torch.Tensor | None,
) -> torch.Tensor:
    if verifier is not None:
        result = verifier.try_verify(q, k, v, raw_g, beta, state, records, starts, indices, out)
        if result is not None:
            return result
    return kda_recoverssm_verify(
        q,
        k,
        v,
        raw_g,
        beta,
        a_log.reshape(-1),
        bias,
        lower_bound,
        state,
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


class KDACommitContext(KDARecoverSSMCommitContext):
    """Both backends share one set of layer addresses and one lifetime."""

    tilelang: BoundCommit | None = None

    @classmethod
    def bind(cls, layers, *, window: int, capacity: int, kernels: CommitKernels | None) -> "KDACommitContext":
        context = cls.create(layers, spec_query_len=window, max_num_reqs=capacity)
        assert isinstance(context, cls)
        if kernels is not None:
            context.tilelang = kernels.bind(context)
        return context

    def commit(
        self,
        num_accepted_tokens,
        state_indices,
        query_start_loc,
        request_indices=None,
        block_table=None,
        num_computed_tokens=None,
        mamba_block_size=None,
    ) -> None:
        args = (
            num_accepted_tokens,
            state_indices,
            query_start_loc,
            request_indices,
            block_table,
            num_computed_tokens,
            mamba_block_size,
        )
        if self.tilelang is None or not self.tilelang.try_commit(*args):
            super().commit(*args)
