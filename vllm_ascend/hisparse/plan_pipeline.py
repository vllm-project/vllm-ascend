# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""AICPU planning within the target and MTP draft graphs on MRv2."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.model_executor.models.utils import extract_layer_index

from vllm_ascend.hisparse.fused_ops import FusedPlan, compatible_group_inputs, host_block_table

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseMetadata
    from vllm_ascend.hisparse.qlih_fe import EvictionStream


# These selectors have little work ahead of their wait on the critical path.
_CACHED_TARGET_GROUPS = 3


class AicpuPlanStream:
    """Worker-local producer. Only the next group's plan may be outstanding.

    Each group keeps its own tables and history across eager steps and all
    captured buckets. The fork and join are both inside the captured forward.
    No Python producer needs to run on graph replay.
    """

    def __init__(self, target: dict[str, Any], owners: set[int], *, is_draft: bool) -> None:
        self.is_draft = is_draft
        ordered = sorted(target, key=extract_layer_index)
        self.groups: list[list[str]] = []
        self.target = target
        for name in ordered:
            impl = target[name]
            cache = impl.hisparse_cache
            if cache.runtime.is_group_leader:
                self.groups.append([])
            if not self.groups:
                raise RuntimeError(f"HiSparse AICPU follower precedes its leader at {name}")
            members = self.groups[-1]
            leader = target[members[0]].hisparse_cache if members else cache
            index = len(members)
            ops = getattr(cache.runtime.cache_ops, "fused", None)
            if (
                index >= len(leader.index_group_caches)
                or leader.index_group_caches[index] is not cache
                or impl.index_group_index != index
                or cache.draft_layer != is_draft
                or (not is_draft and impl.skip_topk != (index != 0))
                or ops is None
                or ops is not leader.runtime.cache_ops.fused
            ):
                raise RuntimeError(f"HiSparse AICPU requires consecutive bound index groups at {name}")
            if index == 0:
                if id(ops) in owners:
                    raise RuntimeError("HiSparse AICPU requires independent plan buffers per group")
                owners.add(id(ops))
                resident = cache.block_table.shape[1]
                source = host_block_table(cache).shape[1]
                hot = cache.runtime.hot_block_table.shape[1]
                ops.bind_block_tables(resident, source, hot)
                if is_draft:
                    ops.bind_mtp(impl._mtp_last_token_indices)
                if is_draft or len(self.groups) <= _CACHED_TARGET_GROUPS:
                    ops.qlih_fe.reserve_projection(max(resident, source, hot))
            members.append(name)
        if not self.groups or any(
            len(names) != len(target[names[0]].hisparse_cache.index_group_caches) for names in self.groups
        ):
            raise RuntimeError("HiSparse AICPU requires complete index groups")
        self.stream = torch.npu.Stream()
        self._eager_events = self._events()
        self._capture_events: list[list[tuple[Any, Any]]] = []
        self._current_events = self._eager_events
        self._ctx: ForwardContext | None = None
        self._plan: FusedPlan | None = None
        self.eviction: EvictionStream | None = None
        self._group = self._layer = 0
        self._waiting = False
        for impl in target.values():
            impl._plan_pipeline = self

    @property
    def active(self) -> bool:
        return self._ctx is not None

    def _events(self) -> list[tuple[Any, Any]]:
        return [(torch.npu.Event(), torch.npu.Event()) for _ in self.groups]

    def _submit(self) -> None:
        assert self._ctx is not None
        layers = self.groups[self._group]
        name = layers[0]
        cache = self.target[name].hisparse_cache
        ops = cache.runtime.cache_ops.fused
        metadata = self._ctx.attn_metadata
        if not isinstance(metadata, dict):
            raise RuntimeError("HiSparse AICPU requires a single forward metadata map")
        meta = metadata[name]
        # Check the entire group before enqueuing a write to persistent history.
        for index, member in enumerate(layers):
            impl = self.target[member]
            handle = impl.hisparse_cache
            item = metadata[member]
            if (
                not item.num_decode_tokens
                or item.num_prefills
                or item.num_decode_tokens != item.num_actual_tokens
                or item.pcp_partitioned
                or item.pcp_has_global_prefill
                or item.num_decode_tokens > handle.runtime.max_swap_rows
                or handle.runtime.cache_ops.fused is not ops
                or impl.skip_topk != (index != 0)
                or item.num_decodes != item.num_reqs
                or (not self.is_draft and not compatible_group_inputs(handle, cache, item, meta))
            ):
                raise RuntimeError(f"Incompatible HiSparse AICPU group member at {member}")
        if self.is_draft and ops.mtp is None:
            raise RuntimeError(f"HiSparse AICPU requires the first bound MTP pass at {name}")
        inputs_ready, ready = self._current_events[self._group]
        inputs_ready.record(torch.npu.current_stream())
        self._waiting = True
        with torch.npu.stream(self.stream):
            self.stream.wait_event(inputs_ready)
            self._plan = ops.plan_for_batch(cache, cache, meta, layer_name=name, pipeline=self)
            ready.record(self.stream)

    def _begin(self, ctx: ForwardContext) -> None:
        self._ctx = ctx
        if torch.npu.is_current_stream_capturing():
            # Retain independent event handles for each captured bucket.
            self._current_events = self._events()
            self._capture_events.append(self._current_events)
        else:
            self._current_events = self._eager_events
        self._submit()

    def prime(self, ctx: ForwardContext) -> None:
        """Start the first plan inside the target or first draft graph."""
        name = self.groups[0][0]
        impl = self.target[name]
        if ctx.cudagraph_runtime_mode != CUDAGraphMode.FULL or ctx.ubatch_slices or impl.skip_topk:
            return
        metadata = ctx.attn_metadata
        meta = metadata.get(name) if isinstance(metadata, dict) else None
        if (
            meta is None
            or meta.num_prefills
            or not meta.num_decode_tokens
            or meta.num_decode_tokens != meta.num_actual_tokens
            or meta.pcp_partitioned
            or meta.pcp_has_global_prefill
        ):
            return
        if self.active:
            raise RuntimeError("HiSparse plan already active at model entry")
        self._begin(ctx)

    @contextmanager
    def layer(
        self,
        ctx: ForwardContext,
        name: str,
        cache: HiSparseCacheHandle,
        metadata: AscendHiSparseMetadata,
    ) -> Iterator[FusedPlan]:
        """Join a scheduled group only at LIM and verify every expected Copy-SFA."""
        try:
            if self._ctx is None:
                if name != self.groups[0][0]:
                    raise RuntimeError(f"HiSparse AICPU forward started out of order at {name}")
                self._begin(ctx)
            group, layer = self._group, self._layer
            names = self.groups[group]
            plan = self._plan
            if self._ctx is not ctx or names[layer] != name or plan is None or not isinstance(ctx.attn_metadata, dict):
                raise RuntimeError(f"Missing or out-of-order HiSparse AICPU plan at {name}")
            if (
                cache is not self.target[name].hisparse_cache
                or getattr(cache, "forward", cache).dummy_batch
                or metadata is not ctx.attn_metadata[name]
                or metadata.num_decode_tokens != plan.num_decode_tokens
                or self.target[name].skip_topk != (layer != 0)
            ):
                raise RuntimeError(f"Incompatible HiSparse AICPU plan at {name}")
            yield plan
            # After the last projection, close the final FE fork inside the
            # graph. Earlier groups join at the next selector's score reuse.
            if self._ctx is None:
                self._join_eviction()
            if self._ctx is not None and (group, layer) == (self._group, self._layer):
                raise RuntimeError(f"HiSparse AICPU plan was not consumed at {name}")
        except BaseException:
            self.finish(failed=True)
            raise

    def wait_for_lim(self, plan: FusedPlan) -> None:
        if plan is not self._plan or self._layer != 0 or not self._waiting:
            raise RuntimeError("HiSparse AICPU expected exactly one LIM per group")
        torch.npu.current_stream().wait_event(self._current_events[self._group][1])
        self._waiting = False

    def after_copy(self, plan: FusedPlan, cache: HiSparseCacheHandle) -> None:
        names = self.groups[self._group]
        if self._waiting or plan is not self._plan or cache is not self.target[names[self._layer]].hisparse_cache:
            raise RuntimeError("HiSparse AICPU received an out-of-order Copy-SFA")
        self._layer += 1
        if self._layer < len(names):
            return
        self._layer = 0
        self._group += 1
        if self._group == len(self.groups):
            self._clear()
        else:
            self._submit()

    def _clear(self) -> None:
        self._ctx = None
        self._plan = None
        self._group = self._layer = 0
        self._waiting = False

    def reset_history(self) -> None:
        for names in self.groups:
            self.target[names[0]].hisparse_cache.runtime.cache_ops.fused.qlih_fe.invalidate()

    def _join_eviction(self) -> None:
        if self.eviction is not None:
            self.eviction.join()
            self.eviction = None

    def finish(self, *, failed: bool) -> None:
        """Drain an interrupted forward before any later step can reuse its inputs."""
        self._join_eviction()
        if self._ctx is None:
            return
        if self._waiting:
            torch.npu.current_stream().wait_stream(self.stream)
        self._clear()
        self.reset_history()
        if not failed:
            raise RuntimeError("HiSparse AICPU forward ended before the last Copy-SFA")


class AicpuPlanPipeline(AicpuPlanStream):
    """Give the single MTP selector its own fork/join and capture-local events."""

    def __init__(self, layers: dict[str, Any], draft_names: set[str]) -> None:
        target, draft = {}, {}
        for name, layer in layers.items():
            cache = getattr(layer, "hisparse_cache", None)
            if cache is None:
                continue
            impl = layer.impl
            if name not in draft_names and not cache.draft_layer:
                target[name] = impl
            elif name in draft_names and getattr(impl, "_mtp_last_token_indices", None) is not None:
                draft[name] = impl
        owners: set[int] = set()
        super().__init__(target, owners, is_draft=False)
        self.draft: AicpuPlanStream | None = None
        if draft:
            if len(draft) != 1:
                raise RuntimeError("HiSparse AICPU requires one independent MTP selector")
            self.draft = AicpuPlanStream(draft, owners, is_draft=True)
        logger.info(
            "[hisparse] AICPU plan enabled, %d target groups, one-group lookahead, MTP step 0=%s",
            len(self.groups),
            self.draft is not None,
        )

    def reset_history(self) -> None:
        super().reset_history()
        if self.draft is not None:
            self.draft.reset_history()
