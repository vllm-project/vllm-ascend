# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Single-stage next-layer submit/finish prefetch scheduler for native HiSparse."""

from __future__ import annotations

import os
import re
from typing import Any

import torch
from vllm.forward_context import in_piecewise_cudagraph

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_ACTIVE_CONTROLLER: HiSparseSplitPrefetch | None = None
_VALID_TRIGGERS = ("megamoe", "oproj", "prolog")


def is_hisparse_split_prefetch_enabled() -> bool:
    return (
        os.environ.get("HISPARSE_NEXT_LAYER_PREFETCH", "0") == "1"
        or os.environ.get("HISPARSE_SPLIT_OPROJ_PROLOG", "0") == "1"
    )


def _extract_layer_idx(name: str | None) -> int | None:
    if not name:
        return None
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None


class HiSparseSplitPrefetch:
    """Coordinate single-stage submit/finish prefetch for HiSparse follower layers.

    Unlike native HiSparse (which stages all follower layers in a group at once)
    or two-stage 75/25 split prefetch, this scheduler submits one full (100%)
    next-layer H2D gather at a configurable trigger point (`megamoe`, `oproj`,
    or `prolog`) and defers synchronization (`finish`) strictly until the
    follower layer's `wait_for_staged_swap` before attention.
    """

    def __init__(self, trigger: str = "megamoe") -> None:
        self.trigger = trigger if trigger in _VALID_TRIGGERS else "megamoe"
        # layer_idx -> (runtime, shared_rows)
        self.pending: dict[int, tuple[Any, slice]] = {}
        self.runtime_to_layer: dict[int, int] = {}
        self._module_layer_cache: dict[int, int] = {}
        self._oproj_layer_cache: dict[int, int] = {}
        self._start_events: dict[int, torch.Event] = {}

    def register_runtimes(self, cache_handles: Any, cache_layer_names: Any) -> None:
        patched_leaders: set[int] = set()
        for handle, layer_name in zip(cache_handles, cache_layer_names):
            runtime = handle.runtime
            lid = _extract_layer_idx(layer_name)
            if lid is None:
                continue
            self.runtime_to_layer[id(runtime)] = lid
            self._wrap_wait(runtime)
            if runtime.is_group_leader and id(runtime) not in patched_leaders:
                patched_leaders.add(id(runtime))
                self._wrap_leader_stage(runtime)

    def _submit_full_swap(self, runtime: Any, shared_rows: slice, lid: int) -> None:
        """Submit a single-stage 100% H2D gather on copy_stream without blocking compute."""
        group = runtime.index_group
        compute_stream = torch.accelerator.current_stream()
        start_ev = self._start_events.get(lid)
        if start_ev is None:
            start_ev = torch.Event()
            self._start_events[lid] = start_ev
        start_ev.record(compute_stream)
        group.copy_stream.wait_event(start_ev)
        with group.copy_stream:
            hot = runtime.hot
            shared = group.shared_topk
            runtime.cache_ops.hisparse_gather_compact(
                runtime.host_cache,
                hot.cache,
                shared.swap_host_physical_rows[shared_rows],
                shared.swap_device_physical_rows[shared_rows],
                shared.swap_counts[shared_rows],
                start_pct=0,
                end_pct=100,
            )
            if runtime._layer_ready_event is None:
                runtime._layer_ready_event = torch.Event()
            runtime._layer_ready_event.record(group.copy_stream)
            runtime._swap_staged = True

    def _wrap_leader_stage(self, leader_runtime: Any) -> None:
        controller = self

        def _resolve_and_stage_group_deferred(
            *,
            resident: Any,
            req_id_per_token: torch.Tensor,
            block_table: torch.Tensor,
            logical_topk_indices: torch.Tensor,
            block_size: int,
            return_valid_counts: bool,
            shared_rows: slice,
            attention_indices_out: torch.Tensor | None,
            valid_counts_out: torch.Tensor | None,
            num_valid_rows: torch.Tensor,
        ) -> None:
            group = leader_runtime.index_group
            compute_stream = torch.accelerator.current_stream()
            if group.logical_topk_ready is not None and not in_piecewise_cudagraph():
                group.copy_stream.wait_event(group.logical_topk_ready)
            else:
                group.copy_stream.wait_stream(compute_stream)
            with group.copy_stream:
                leader_runtime._resolve_residency(
                    resident=resident,
                    req_id_per_token=req_id_per_token,
                    num_valid_rows=num_valid_rows,
                    block_table=block_table,
                    topk_indices=logical_topk_indices,
                    block_size=block_size,
                    return_valid_counts=return_valid_counts,
                    shared_rows=shared_rows,
                    attention_indices_out=attention_indices_out,
                    valid_counts_out=valid_counts_out,
                )
                # Leader layer is consumed immediately in this layer.
                leader_runtime._swap_rows(shared_rows)
                if leader_runtime._layer_ready_event is None:
                    leader_runtime._layer_ready_event = torch.Event()
                leader_runtime._layer_ready_event.record(group.copy_stream)
                leader_runtime._swap_staged = True

            # Defer follower layers so each layer only prefetches the next layer.
            if resident.prefetch_decode_group:
                for follower in group.followers:
                    lid = controller.runtime_to_layer.get(id(follower))
                    if lid is not None:
                        controller.pending[lid] = (follower, shared_rows)
                        follower._swap_staged = False
                    else:
                        with group.copy_stream:
                            follower._swap_rows(shared_rows)
                            if follower._layer_ready_event is None:
                                follower._layer_ready_event = torch.Event()
                            follower._layer_ready_event.record(group.copy_stream)
                            follower._swap_staged = True

        leader_runtime._resolve_and_stage_group = _resolve_and_stage_group_deferred

    def _wrap_wait(self, runtime: Any) -> None:
        orig_wait = runtime.wait_for_staged_swap
        controller = self

        def _finish_swap() -> None:
            lid = controller.runtime_to_layer.get(id(runtime))
            if lid is not None and lid in controller.pending:
                controller.submit_layer(lid)
            orig_wait()

        runtime.wait_for_staged_swap = _finish_swap

    def resolve_oproj_layer(self, layer: torch.nn.Module) -> int:
        key = id(layer)
        cached = self._oproj_layer_cache.get(key)
        if cached is not None:
            return cached
        prefix = getattr(layer, "prefix", "") or ""
        if prefix.endswith(".o_proj") or ".o_proj" in prefix:
            lid = _extract_layer_idx(prefix)
            res = lid if lid is not None else -1
        else:
            res = -1
        self._oproj_layer_cache[key] = res
        return res

    def resolve_module_layer(self, layer: torch.nn.Module) -> int:
        key = id(layer)
        cached = self._module_layer_cache.get(key)
        if cached is not None:
            return cached
        name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None) or ""
        lid = _extract_layer_idx(name)
        res = lid if lid is not None else -1
        self._module_layer_cache[key] = res
        return res

    def submit_layer(self, lid: int) -> bool:
        entry = self.pending.pop(lid, None)
        if entry is None:
            return False
        runtime, shared_rows = entry
        self._submit_full_swap(runtime, shared_rows, lid)
        return True

    def submit_next_layer(self, current_lid: int) -> bool:
        return self.submit_layer(current_lid + 1)


def init_hisparse_split_prefetch(cache_handles: Any, cache_layer_names: Any) -> HiSparseSplitPrefetch | None:
    global _ACTIVE_CONTROLLER
    if not is_hisparse_split_prefetch_enabled():
        _ACTIVE_CONTROLLER = None
        return None
    trigger = os.environ.get("HISPARSE_PREFETCH_TRIGGER", "megamoe").strip().lower()
    ctrl = HiSparseSplitPrefetch(trigger=trigger)
    ctrl.register_runtimes(cache_handles, cache_layer_names)
    _ACTIVE_CONTROLLER = ctrl
    return ctrl


def maybe_dispatch_hisparse_oproj_prefetch(layer: torch.nn.Module) -> int:
    ctrl = _ACTIVE_CONTROLLER
    if ctrl is None or ctrl.trigger != "oproj" or not ctrl.pending:
        return -1
    lid = ctrl.resolve_oproj_layer(layer)
    if lid < 0:
        return -1
    return (lid + 1) if ctrl.submit_next_layer(lid) else -1


def maybe_wait_hisparse_oproj_prefetch(target_lid: int) -> None:
    # Finish is strictly deferred to wait_for_staged_swap before attention.
    del target_lid


def maybe_dispatch_hisparse_megamoe_prefetch(layer: torch.nn.Module) -> bool:
    ctrl = _ACTIVE_CONTROLLER
    if ctrl is None or ctrl.trigger != "megamoe" or not ctrl.pending:
        return False
    lid = ctrl.resolve_module_layer(layer)
    if lid < 0:
        return False
    return ctrl.submit_next_layer(lid)


def maybe_dispatch_hisparse_prolog_prefetch(cache: Any) -> bool:
    ctrl = _ACTIVE_CONTROLLER
    if ctrl is None or ctrl.trigger != "prolog" or not ctrl.pending:
        return False
    runtime = getattr(cache, "runtime", None)
    if runtime is None:
        return False
    lid = ctrl.runtime_to_layer.get(id(runtime))
    if lid is None:
        return False
    return ctrl.submit_layer(lid)
