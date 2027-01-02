# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned expert pools for speculative target verification."""

from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch
from vllm.logger import logger

from vllm_ascend.model_executor import expert_pool
from vllm_ascend.model_executor.expert_pool import CONTRIBUTOR, RESTRICTED, UNRESTRICTED

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import AscendConfig
    from vllm_ascend.worker.v2.model_states.default import AscendModelState


def build_roles(batch, protected_positions: int, verify_width: int, padded_rows: int):
    counts = batch.num_draft_tokens_per_req
    if counts is not None and len(counts) < batch.num_reqs:
        raise ValueError("Missing per-request draft counts for expert pooling")
    return expert_pool.build_roles(
        query_start_loc=batch.query_start_loc_np,
        draft_counts=None if counts is None else counts[: batch.num_reqs],
        is_prefilling=batch.is_prefilling_np,
        padded_rows=padded_rows,
        protected_positions=protected_positions,
        include_single_decode=False,
        num_tokens=batch.num_tokens,
        verify_width=verify_width,
    )


class CenterExpertPool:
    def __init__(
        self,
        device,
        capacity: int,
        verify_width: int,
        token_shards: int,
        *,
        protected_positions: int,
        suffix_experts: int,
    ):
        self.protected_positions = protected_positions
        self.verify_width = verify_width
        self.native_only_token_range: tuple[int, int] | None = None
        self.local_capacity = (capacity + token_shards - 1) // token_shards
        # The last row absorbs ignored writes when adaptive verification compacts the batch.
        roles = torch.zeros(self.local_capacity * token_shards + 1, dtype=torch.int32, device=device)
        self.state = expert_pool.ExpertPoolState(
            roles=roles,
            local_padding_roles=roles.new_zeros((self.local_capacity,)),
            token_shards=token_shards,
            suffix_experts=suffix_experts,
        )
        self.verification_positions = torch.arange(verify_width, dtype=torch.int32, device=device)

    @classmethod
    def maybe_create(cls, state: "AscendModelState", config: "AscendConfig") -> "CenterExpertPool | None":
        options = config.expert_pool_config
        if options is None:
            return None

        vc = state.vllm_config
        parallel = vc.parallel_config
        if not parallel.enable_expert_parallel and parallel.data_parallel_size > 1:
            logger.info_once("Expert pooling is inactive because AllGather combines tokens across DP replicas")
            return None
        if (
            state.num_new_sampled_tokens_per_step != 1
            or getattr(vc.speculative_config, "prefill_context_kv_only", False)
            or parallel.prefill_context_parallel_size > 1
            or parallel.decode_context_parallel_size > 1
            or parallel.enable_dbo
            or config.enable_force_eplb
        ):
            logger.info("Expert pooling is inactive for this verification or expert-placement configuration")
            return None

        pool = cls(
            state.device,
            state.max_num_tokens,
            vc.num_speculative_tokens + state.num_new_sampled_tokens_per_step,
            token_shards=parallel.tensor_parallel_size if parallel.enable_expert_parallel else 1,
            protected_positions=options.protected_positions,
            suffix_experts=options.suffix_experts,
        )
        count = pool.bind(state.model)
        logger.info("Expert pooling attached to %d compatible target routers", count)
        return pool if count else None

    def bind(self, model) -> int:
        from vllm_ascend.ops.fused_moe.routed_experts import AscendRoutedExperts
        from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter

        state = self.state
        attached = 0
        for layer in model.modules():
            if not isinstance(layer, AscendRoutedExperts) or layer.mix_placement:
                continue
            router = layer.router
            if not isinstance(router, AscendGroupedTopKRouter) or not router.supports_expert_pool(state.suffix_experts):
                continue
            bounds = router.native_only_token_range
            if attached and self.native_only_token_range != bounds:
                continue
            if (experts := router.triton_pool_experts) is not None:
                self.reserve_triton_scratch(experts)
            self.native_only_token_range = bounds
            router.expert_pool_state = state
            attached += 1
        return attached

    def reserve_triton_scratch(self, experts: int) -> None:
        """Reserve graph-stable buffers before graph capture, one set per expert width."""
        if experts not in self.state.triton_scratch:
            device = self.state.roles.device
            self.state.triton_scratch[experts] = (
                *expert_pool.allocate_workspace(self.local_capacity, experts, device),
                torch.zeros(experts, dtype=torch.float32, device=device),
            )

    def clear(self) -> None:
        self.state.active = False
        self.state.roles.zero_()

    @contextmanager
    def capture(self):
        """Include pooling in the graph even if capture inputs have no draft rows."""
        self.clear()
        self.state.capturing = True
        try:
            yield
        finally:
            self.state.capturing = False

    def _prepare_adaptive_roles(self, batch) -> None:
        from vllm.utils.torch_utils import async_tensor_h2d

        self.clear()
        # These device offsets reflect the admitted drafts after reallocation.
        # cu_num_logits counts one anchor plus the admitted drafts for each request.
        offsets = batch.cu_num_logits[: batch.num_reqs + 1]
        widths = (offsets[1:] - offsets[:-1])[:, None]
        starts = batch.query_start_loc[: batch.num_reqs, None]
        ends = batch.query_start_loc[1 : batch.num_reqs + 1, None]
        rows = ends - widths + self.verification_positions
        prefills = async_tensor_h2d(batch.is_prefilling_np[: batch.num_reqs], device=self.state.roles.device)[:, None]
        protected = self.protected_positions
        valid = (
            ~prefills
            & (widths > 1)
            & (widths <= self.verify_width)
            & (starts >= 0)
            & (ends - widths >= starts)
            & (ends <= batch.num_tokens)
            & (rows < ends)
        )
        sentinel = self.state.roles.numel() - 1
        indices = torch.where(valid, rows, sentinel).flatten().to(torch.int64)
        roles = torch.where(self.verification_positions < protected, CONTRIBUTOR, RESTRICTED)
        values = torch.where(valid, roles, UNRESTRICTED).flatten().to(self.state.roles.dtype)
        self.state.roles.scatter_add_(0, indices, values)
        self.state.active = True

    def prepare(self, batch, *, is_dummy: bool = False) -> None:
        if is_dummy:
            self.clear()
            return
        capacity = self.state.roles.numel() - 1
        counts = batch.num_draft_tokens_per_req
        if (
            counts is None
            or batch.num_draft_tokens == 0
            or not 0 <= batch.num_tokens <= batch.num_tokens_after_padding <= capacity
        ):
            self.clear()
            return
        if batch.num_draft_tokens < int(np.sum(counts)):
            # The optional host copy of admitted counts may be absent.
            self._prepare_adaptive_roles(batch)
        else:
            try:
                values = build_roles(batch, self.protected_positions, self.verify_width, capacity)
            except ValueError:
                self.clear()
                return
            self.state.active = bool(np.any(values == RESTRICTED))
            expert_pool.copy_roles(self.state.roles, values)
        if self.native_only_token_range is not None and self.state.active:
            # Exclude native-only rows before slicing so they never vote on any rank.
            lo, hi = self.native_only_token_range
            ids = batch.input_ids[: batch.num_tokens]
            self.state.roles[: batch.num_tokens].masked_fill_((ids >= lo) & (ids < hi), UNRESTRICTED)
