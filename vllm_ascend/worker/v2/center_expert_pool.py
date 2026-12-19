# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned expert pools for speculative target verification."""

from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import torch

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import AscendConfig
    from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter
    from vllm_ascend.worker.v2.model_states.default import AscendModelState

UNRESTRICTED = 0
CONTRIBUTOR = 1
RESTRICTED = 2


def build_roles(batch, protected_positions: int, verify_width: int, padded_rows: int):
    """Use actual verification tails; prefill and padding never contribute."""
    if not 0 <= batch.num_tokens <= padded_rows:
        raise ValueError("Invalid padded token count for expert pooling")
    roles: npt.NDArray[np.int32] = np.full(padded_rows, UNRESTRICTED, dtype=np.int32)
    counts = batch.num_draft_tokens_per_req
    for i in range(batch.num_reqs):
        begin, end = map(int, batch.query_start_loc_np[i : i + 2])
        if not 0 <= begin <= end <= batch.num_tokens:
            raise ValueError("Invalid request bounds for expert pooling")
        if batch.is_prefilling_np[i]:
            continue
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
        self.suffix_experts = suffix_experts
        self.verify_width = verify_width
        self.token_shards = token_shards
        self.capturing = False
        self.active = False
        self.native_only_token_range: tuple[int, int] | None = None
        self.local_capacity = (capacity + token_shards - 1) // token_shards
        self.triton_scratch: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        # The last row absorbs ignored writes when adaptive verification compacts the batch.
        self.roles = torch.zeros(self.local_capacity * token_shards + 1, dtype=torch.int32, device=device)
        self.verification_positions = torch.arange(verify_width, dtype=torch.int32, device=device)
        self.local_padding_roles = self.roles.new_zeros((self.local_capacity,))

    @classmethod
    def maybe_create(cls, state: "AscendModelState", config: "AscendConfig") -> "CenterExpertPool | None":
        from vllm.logger import logger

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
        from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
        from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter

        attached = 0
        for layer in model.modules():
            if not isinstance(layer, AscendRoutedExperts) or layer.mix_placement:
                continue
            router = layer.router
            if (
                not isinstance(router, AscendGroupedTopKRouter)
                or router.eplb_state is not None
                or router.scoring_func not in ("sigmoid", "sqrtsoftplus")
                or not 0 < router.top_k <= self._num_experts(router)
                or self.suffix_experts > router.top_k
            ):
                continue
            fused = isinstance(router, AscendFusedTopKRouter)
            if fused and (
                router.tid2eid is not None
                or router.custom_routing_function
                or (router.bias_vl is not None and router.scoring_func != "sqrtsoftplus")
            ):
                continue
            if not router.use_grouped_topk and router.e_score_correction_bias is not None:
                # The generic non-grouped router uses biased weights. Only the
                # fused sqrtsoftplus path has the unbiased contract we need.
                if not (fused and router.scoring_func == "sqrtsoftplus"):
                    continue
            bounds = router.native_only_token_range
            if attached and self.native_only_token_range != bounds:
                continue
            has_scratch = self.reserve_triton_scratch(router)
            if router.scoring_func == "sqrtsoftplus" and (not has_scratch or not router.renormalize):
                continue
            self.native_only_token_range = bounds
            router.center_expert_pool = self
            attached += 1
        return attached

    @staticmethod
    def _num_experts(router: "AscendGroupedTopKRouter") -> int:
        experts = getattr(router, "num_logical_experts", None)
        return router.global_num_experts if experts is None else experts

    def _triton_expert_count(self, router: "AscendGroupedTopKRouter") -> int | None:
        if router.num_expert_group in (None, 1) and router.topk_group in (None, 1):
            return self._num_experts(router)
        return None

    def reserve_triton_scratch(self, router: "AscendGroupedTopKRouter") -> bool:
        """Reserve graph-stable buffers before graph capture, one set per expert width."""
        from vllm.triton_utils import HAS_TRITON

        experts = self._triton_expert_count(router)
        if not HAS_TRITON or experts is None:
            return False
        if experts not in self.triton_scratch:
            device = self.roles.device
            self.triton_scratch[experts] = (
                torch.empty((self.local_capacity, experts), dtype=torch.float32, device=device),
                torch.empty(experts, dtype=torch.int32, device=device),
                torch.zeros(experts, dtype=torch.float32, device=device),
            )
        return True

    def clear(self) -> None:
        self.active = False
        self.roles.zero_()

    @contextmanager
    def capture(self):
        """Include pooling in the graph even if capture inputs have no draft rows."""
        self.clear()
        self.capturing = True
        try:
            yield
        finally:
            self.capturing = False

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
        prefills = async_tensor_h2d(batch.is_prefilling_np[: batch.num_reqs], device=self.roles.device)[:, None]
        protected = self.protected_positions
        valid = (
            ~prefills
            & (widths > protected)
            & (widths <= self.verify_width)
            & (starts >= 0)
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

    def prepare(self, batch, *, is_dummy: bool = False) -> None:
        if is_dummy:
            self.clear()
            return
        capacity = self.roles.numel() - 1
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
            self.active = bool(np.any(values == RESTRICTED))
            source = torch.from_numpy(values)
            if self.roles.device.type == "npu":
                source = source.pin_memory()
            self.roles[:capacity].copy_(source, non_blocking=True)
        if self.native_only_token_range is not None and self.active:
            # Exclude native-only rows before slicing so they never vote on any rank.
            lo, hi = self.native_only_token_range
            ids = batch.input_ids[: batch.num_tokens]
            self.roles[: batch.num_tokens].masked_fill_((ids >= lo) & (ids < hi), UNRESTRICTED)

    def _local_roles(self, context, rows):
        from vllm.distributed import tensor_model_parallel_all_reduce

        from vllm_ascend.ascend_forward_context import MoECommType
        from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithMC2

        prepare = context.moe_comm_method.prepare_finalize
        comm_type = context.moe_comm_type
        shards = self.token_shards
        valid_rows = rows
        if comm_type in (MoECommType.MC2, MoECommType.FUSED_MC2):
            # DeepGEMM advertises FUSED_MC2 but preserves local rows via All2All prepare.
            if not isinstance(prepare, PrepareAndFinalizeWithMC2):
                return None
            if prepare.replace_allreduce:
                # MC2 pads each already-sharded input separately.
                valid_rows = prepare.num_tokens
            start = prepare.tp_rank * valid_rows
        elif comm_type is MoECommType.ALLTOALL and not prepare.replace_allreduce:
            # The unsharded AllToAll path uses tensor_split, including uneven shards.
            total = max(prepare.num_tokens, shards)
            size, remainder = divmod(total, shards)
            if total >= self.roles.numel() or rows != size + (prepare.tp_rank < remainder):
                return None
            start = prepare.tp_rank * size + min(prepare.tp_rank, remainder)
        elif comm_type is MoECommType.ALLGATHER and shards == 1:
            # Without EP, TP ranks see identical rows unless prepare gathers other batches.
            moe = prepare.moe_config
            if moe.is_sequence_parallel or moe.dp_size > 1 or moe.pcp_size > 1:
                return None
            start = 0
        else:
            return None
        if not 0 <= valid_rows <= rows <= self.local_capacity or start + valid_rows >= self.roles.numel():
            return None
        roles = self.roles[start : start + valid_rows]
        if valid_rows < rows:
            roles = torch.cat((roles, self.local_padding_roles[: rows - valid_rows]))
        return roles, tensor_model_parallel_all_reduce if shards > 1 else None

    def select(self, router, hidden_states, logits, input_ids):
        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        if (
            _EXTRA_CTX.is_draft_model
            or _EXTRA_CTX.in_profile_run
            or _EXTRA_CTX.moe_comm_method is None
            or (
                not self.active
                and not self.capturing
                and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.NONE
            )
            or logits.ndim != 2
            or logits.shape[1] != self._num_experts(router)
            or logits.shape[0] == 0
        ):
            return None
        layout = self._local_roles(_EXTRA_CTX, logits.shape[0])
        if layout is None:
            return None
        roles, reduce_votes = layout

        scoring_func = router.scoring_func
        scratch = None
        if logits.dtype == torch.float32 and (experts := self._triton_expert_count(router)) is not None:
            scratch = self.triton_scratch.get(experts)
        if scoring_func == "sqrtsoftplus":
            if scratch is None:
                return None
            if (
                not router.use_grouped_topk
                and router.e_score_correction_bias is not None
                and not router.is_fused_supported(hidden_states)
            ):
                return None

        native_weights, native_ids = router._compute_native_routing(hidden_states, logits, None, input_ids=input_ids)
        native_shape = (logits.shape[0], router.top_k)
        if (
            scratch is not None
            and native_weights.shape == native_ids.shape == native_shape
            and native_weights.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and native_ids.dtype in (torch.int32, torch.int64)
        ):
            from vllm_ascend.ops.triton.deepseek_expert_pool import route_experts

            raw, votes, zero_bias = scratch
            bias = router.e_score_correction_bias
            return route_experts(
                logits,
                roles,
                zero_bias if bias is None else bias.to(dtype=torch.float32).contiguous(),
                raw[: logits.shape[0]],
                votes,
                self.suffix_experts,
                router.routed_scaling_factor,
                reduce_votes=reduce_votes,
                top_k=router.top_k,
                scoring_func=scoring_func,
                renormalize=router.renormalize,
                native_weights=native_weights.contiguous(),
                native_ids=native_ids.contiguous(),
            )
        if scoring_func == "sigmoid":
            return router._apply_sigmoid_expert_pool(
                logits,
                native_weights,
                native_ids,
                self.suffix_experts,
                contributors=roles[:, None] == CONTRIBUTOR,
                restricted=roles[:, None] == RESTRICTED,
                hidden_states=hidden_states,
                reduce_votes=reduce_votes,
            )
        return native_weights, native_ids
