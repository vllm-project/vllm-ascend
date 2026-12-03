# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned expert pools for DeepSeek and GLM target verification."""

from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import ExpertPoolConfig
    from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter

EXPERTS = 384
TOP_K = 6
UNRESTRICTED = 0
CONTRIBUTOR = 1
RESTRICTED = 2


def build_roles(batch, protected_positions: int, verify_width: int, padded_rows: int, *, for_capture=False):
    """Use actual verification tails; prefill and padding never contribute."""
    if not 0 <= batch.num_tokens <= padded_rows:
        raise ValueError("Invalid padded token count for expert pooling")
    roles = np.full(padded_rows, UNRESTRICTED, dtype=np.int32)
    for i in range(batch.num_reqs):
        begin, end = map(int, batch.query_start_loc_np[i : i + 2])
        if not 0 <= begin <= end <= batch.num_tokens:
            raise ValueError("Invalid request bounds for expert pooling")
        if for_capture:
            drafts = verify_width - 1 if end - begin == verify_width else 0
        else:
            if batch.is_prefilling_np[i]:
                continue
            counts = batch.num_draft_tokens_per_req
            drafts = 0 if counts is None else int(counts[i])
        if not 0 <= drafts < verify_width:
            raise ValueError("Draft count exceeds the configured verification width")
        if drafts == 0 or drafts + 1 <= protected_positions:
            continue
        start = end - drafts - 1
        if start < begin:
            raise ValueError("Verification extends before the scheduled request")
        split = start + protected_positions
        roles[start:split] = CONTRIBUTOR
        roles[split:end] = RESTRICTED
    return roles


class CenterExpertPool:
    def __init__(
        self, config: "ExpertPoolConfig", device, capacity: int, verify_width: int, tp_size: int, *, glm: bool = False
    ):
        self.config = config
        self.verify_width = verify_width
        self.tp_size = tp_size
        self.glm = glm
        self.capture_glm_path = False
        self.num_rows = 0
        self.active = False
        self.has_native_rows = False
        self.local_capacity = (capacity + tp_size - 1) // tp_size
        self.glm_scratch: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        # Leave room for TP rounding and one ignored-write row for GLM adaptive verification.
        role_capacity = capacity + tp_size - 1 + int(glm)
        self.roles = torch.zeros(role_capacity, dtype=torch.int32, device=device)
        if glm:
            self.verification_positions = torch.arange(verify_width, dtype=torch.int32, device=device)
        else:
            self.bias_zeros = torch.zeros(EXPERTS, dtype=torch.float32, device=device)
            self.raw_scores = torch.empty((self.local_capacity, EXPERTS), dtype=torch.float32, device=device)
            self.votes = torch.empty(EXPERTS, dtype=torch.int32, device=device)

    @staticmethod
    def _glm_uses_single_group(router: "AscendGroupedTopKRouter") -> bool:
        return router.num_expert_group in (None, 1) and router.topk_group in (None, 1)

    def reserve_glm_scratch(self, router: "AscendGroupedTopKRouter") -> bool:
        """Reserve graph-stable buffers before graph capture, one set per expert width."""
        if not self._glm_uses_single_group(router):
            return False
        experts = getattr(router, "num_logical_experts", router.global_num_experts)
        if experts not in self.glm_scratch:
            device = self.roles.device
            self.glm_scratch[experts] = (
                torch.empty((self.local_capacity, experts), device=device, dtype=torch.float32),
                torch.empty(experts, device=device, dtype=torch.int32),
                torch.zeros(experts, device=device, dtype=torch.float32),
            )
        return True

    def clear_glm_roles(self) -> None:
        self.active = False
        self.roles.zero_()

    @contextmanager
    def capture_glm(self):
        """Record GLM routing even when the capture batch has no draft rows."""
        self.clear_glm_roles()
        self.capture_glm_path = True
        try:
            yield
        finally:
            self.capture_glm_path = False

    def _prepare_adaptive_glm_roles(self, batch) -> None:
        from vllm.utils.torch_utils import async_tensor_h2d

        self.clear_glm_roles()
        if batch.num_draft_tokens == 0:
            return
        # These device offsets reflect the admitted drafts after reallocation.
        # cu_num_logits counts one anchor plus the admitted drafts for each request.
        offsets = batch.cu_num_logits[: batch.num_reqs + 1]
        widths = (offsets[1:] - offsets[:-1])[:, None]
        starts = batch.query_start_loc[: batch.num_reqs, None]
        ends = batch.query_start_loc[1 : batch.num_reqs + 1, None]
        rows = ends - widths + self.verification_positions
        prefills = async_tensor_h2d(batch.is_prefilling_np[: batch.num_reqs], device=self.roles.device)[:, None]
        protected = self.config.protected_positions
        valid = (
            ~prefills
            & (widths > protected)
            & (widths <= self.verify_width)
            & (ends - widths >= starts)
            & (ends <= batch.num_tokens)
            & (rows < ends)
        )
        sentinel = self.roles.numel() - 1
        indices = torch.where(valid, rows, sentinel).flatten().to(torch.int64)
        roles = torch.where(self.verification_positions < protected, CONTRIBUTOR, RESTRICTED)
        values = torch.where(valid, roles, UNRESTRICTED).flatten().to(self.roles.dtype)
        self.roles.scatter_add_(0, indices, values)
        self.active = True

    def prepare(self, batch, *, for_capture=False, adaptive_verification=False) -> None:
        rows = batch.num_tokens_after_padding
        self.num_rows = ((rows + self.tp_size - 1) // self.tp_size) * self.tp_size
        capacity = self.roles.numel() - int(self.glm)
        if not batch.num_tokens <= self.num_rows <= capacity:
            raise ValueError("Expert pooling exceeds the token-role buffer")
        if self.glm:
            if for_capture:
                self.clear_glm_roles()
                return
            if adaptive_verification:
                self._prepare_adaptive_glm_roles(batch)
                return
        # MC2 can append DP padding after the runner prepares a GLM batch, so
        # clear the whole tail before the same role buffer is read by routing.
        role_rows = capacity if self.glm else self.num_rows
        values = build_roles(
            batch, self.config.protected_positions, self.verify_width, role_rows, for_capture=for_capture
        )
        self.active = bool(np.any(values == RESTRICTED))
        if not self.glm:
            # Capture the merge even for uniform dummy batches: cached prefill
            # or short verification can replay this graph with role-0 real rows.
            self.has_native_rows = for_capture or bool(np.any(values[: batch.num_tokens] == UNRESTRICTED))
        # Each submission owns its host staging memory. The device address
        # remains stable, and even an inactive step clears stale graph roles.
        source = torch.from_numpy(values)
        if self.roles.device.type == "npu":
            source = source.pin_memory()
        self.roles[:role_rows].copy_(source, non_blocking=True)

    def select(self, router, hidden_states, logits, input_ids):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType

        if (
            _EXTRA_CTX.is_draft_model
            or _EXTRA_CTX.in_profile_run
            or _EXTRA_CTX.moe_comm_type is not MoECommType.FUSED_MC2
        ):
            return None
        if self.glm:
            if _EXTRA_CTX.use_mega_moe:
                return self._select_glm(router, hidden_states, logits, input_ids)
            return None
        if not self.active or _EXTRA_CTX.use_mega_moe:
            return None
        return self._select_deepseek(router, hidden_states, logits, input_ids)

    def _select_glm(self, router, hidden_states, logits, input_ids):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_reduce
        from vllm.forward_context import get_forward_context

        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        # A captured graph always reads the role buffer. Eager batches without
        # a verification suffix can bypass pooling. Active is based on the
        # unsliced request batch and is identical on every TP rank.
        if (
            not self.active
            and not self.capture_glm_path
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
        ):
            return None
        rows = logits.shape[0]
        if rows == 0:
            return None
        if rows * self.tp_size >= self.roles.numel():
            raise ValueError("GLM router rows exceed the expert pool role buffer after MC2 padding")
        native_weights, native_ids = router._compute_native_routing(hidden_states, logits, None, input_ids=input_ids)
        valid_rows = rows
        reduce_votes = None
        tp_rank = 0
        if self.tp_size > 1:
            tp_rank = get_tensor_model_parallel_rank()
            reduce_votes = tensor_model_parallel_all_reduce
            prepare_finalize = _EXTRA_CTX.moe_comm_method.prepare_finalize
            # For already-sharded input, MC2 appends DP padding separately to
            # each local shard. Offset by its original length, then mask the
            # appended rows so the next shard's roles cannot vote twice.
            if prepare_finalize.replace_allreduce:
                valid_rows = prepare_finalize.num_tokens
        start = tp_rank * valid_rows
        roles = self.roles[start : start + rows]
        if valid_rows < rows:
            local_rows = torch.arange(rows, device=roles.device)
            roles = roles.masked_fill(local_rows >= valid_rows, UNRESTRICTED)
        native_shape = (rows, router.top_k)
        scratch = self.glm_scratch.get(logits.shape[-1])
        if (
            scratch is not None
            and self._glm_uses_single_group(router)
            and logits.dtype == torch.float32
            and native_weights.shape == native_ids.shape == native_shape
            and native_weights.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and native_ids.dtype in (torch.int32, torch.int64)
        ):
            from vllm_ascend.ops.triton.deepseek_expert_pool import route_experts

            raw, votes, zero_bias = scratch
            bias = router.e_score_correction_bias
            bias = zero_bias if bias is None else bias.to(dtype=torch.float32).contiguous()
            return route_experts(
                logits,
                roles,
                bias,
                raw[:rows],
                votes,
                self.config.suffix_experts,
                router.routed_scaling_factor,
                reduce_votes=reduce_votes,
                top_k=router.top_k,
                scoring_func="sigmoid",
                renormalize=router.renormalize,
                native_weights=native_weights.contiguous(),
                native_ids=native_ids.contiguous(),
            )
        roles = roles[:, None]
        return router._apply_glm_expert_pool(
            logits,
            native_weights,
            native_ids,
            self.config.suffix_experts,
            contributors=roles == CONTRIBUTOR,
            restricted=roles == RESTRICTED,
            hidden_states=hidden_states,
            reduce_votes=reduce_votes,
        )

    def _select_deepseek(self, router, hidden_states, logits, input_ids):
        # Import after model initialization; disabled pooling never loads kernels.
        from vllm.distributed import get_tensor_model_parallel_rank, tensor_model_parallel_all_reduce

        from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
        from vllm_ascend.ops.triton.deepseek_expert_pool import route_experts

        if (
            not isinstance(router, AscendFusedTopKRouter)
            or router.tid2eid is not None
            or router.bias_vl is not None
            or router.custom_routing_function is not None
            or router.scoring_func != "sqrtsoftplus"
            or router.top_k != TOP_K
            or router.num_logical_experts != EXPERTS
            or not router.renormalize
            or router.num_expert_group not in (None, 1)
            or router.topk_group not in (None, 1)
            or logits.ndim != 2
            or logits.shape[1] != EXPERTS
            or logits.dtype != torch.float32
            or logits.shape[0] * self.tp_size != self.num_rows
        ):
            return None
        rows = logits.shape[0]
        roles = self.roles.narrow(0, rows * get_tensor_model_parallel_rank(), rows)
        raw, votes = self.raw_scores[:rows], self.votes
        bias = router.e_score_correction_bias
        bias = self.bias_zeros if bias is None else bias.to(dtype=logits.dtype).contiguous()
        weights, ids = route_experts(
            logits,
            roles,
            bias,
            raw,
            votes,
            self.config.suffix_experts,
            router.routed_scaling_factor,
            reduce_votes=tensor_model_parallel_all_reduce,
        )
        if self.has_native_rows:
            native_weights, native_ids = router._compute_native_routing(
                hidden_states, logits, None, input_ids=input_ids
            )
            unrestricted = roles[:, None] == UNRESTRICTED
            weights = torch.where(unrestricted, native_weights, weights.to(native_weights.dtype))
            ids = torch.where(unrestricted, native_ids, ids.to(native_ids.dtype))
        return weights, ids
