# SPDX-License-Identifier: Apache-2.0
from typing import NamedTuple

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

from vllm_ascend import envs


class _TailCheckpoint(NamedTuple):
    start: int
    end: int
    position: int
    column: int


class _CopyOwnership:
    """Observe group provenance before Core drains the copy queues."""

    def __init__(self, manager):
        self._manager = manager
        self.owners = ()

    def __getattr__(self, key):
        return getattr(self._manager, key)

    def take_kv_cache_block_copies(self):
        managers = self._manager.coordinator.single_type_managers
        tagged = tuple(
            (src.block_id, dst.block_id, m.kv_cache_group_id)
            for m in managers
            for src, dst in getattr(m, "_pending_cow_copies", ())
        )
        copies, retained = self._manager.take_kv_cache_block_copies()
        if (
            tagged
            and len(tagged) == len(copies)
            and all(c.src_block_id == src and c.dst_block_id == dst for c, (src, dst, _) in zip(copies, tagged))
        ):
            self.owners = tagged
        return copies, retained


class _GraphBatch(_CopyOwnership):
    """Account for successful admissions only, never split a cached tail."""

    def __init__(self, manager, capacity):
        super().__init__(manager)
        self.capacity = capacity
        self.used = 0
        self.prefill_rows = 0

    def allocate_slots(self, request, num_new_tokens, *args, **kwargs):
        blocks = self._manager.allocate_slots(request, num_new_tokens, *args, **kwargs)
        if blocks is not None:
            self.used += num_new_tokens
            self.prefill_rows += int(num_new_tokens > 1)
        return blocks

    def would_leave_graph(self, num_new_tokens: int) -> bool:
        # A single prefill is not a batch worth protecting. For long tails,
        # forcing one request per step serializes a saturated queue.
        return self.prefill_rows >= 2 and self.used <= self.capacity < self.used + num_new_tokens


class AscendCopyScheduler(AsyncScheduler):
    def _prefill_capacity(self) -> int:
        if (
            not envs.VLLM_ASCEND_GDN_BATCH_GRAPH
            or self.num_spec_tokens
            or self.connector is not None
            or not self.mamba_has_prefill_checkpoint_blocks
            or not self.mamba_partial_cache_hit
            or not getattr(self, "waiting", None)
        ):
            return 0
        cfg = getattr(self, "vllm_config", None)
        if cfg is None:
            return 0
        cc = cfg.compilation_config
        if cfg.parallel_config.data_parallel_size != 1 or not cc.cudagraph_mode.has_piecewise_cudagraphs():
            return 0
        return max(getattr(cc, "prefill_cudagraph_capture_token_sizes", None) or (), default=0)

    def schedule(self, *args, **kwargs):
        manager = self.kv_cache_manager
        self._give_decode_turn = False
        self._ready_decodes = 0
        self._hold_continuations = False
        capacity = self._prefill_capacity()
        if (
            self.connector is None
            and self.num_spec_tokens > 0
            and self.mamba_has_prefill_checkpoint_blocks
            and self.mamba_partial_cache_hit
            and self.waiting
            and not getattr(self, "_last_decode_turn", False)
        ):
            width = self.num_spec_tokens + 1
            active = 0
            finishing = 0
            for r in self.running:
                if r.num_computed_tokens < r.num_prompt_tokens:
                    continue
                # Exclude async requests that Core will skip as already finished.
                if (
                    r.num_output_placeholders > 0
                    and r.num_computed_tokens + 2 - r.num_output_placeholders >= r.num_prompt_tokens + r.max_tokens
                ):
                    continue
                if r.next_decode_eligible_step > self.current_step + 1:
                    continue
                if r.num_tokens_with_spec + r.num_output_placeholders <= r.num_computed_tokens:
                    continue
                remaining = r.max_tokens - r.num_output_tokens
                if remaining > 0:
                    active += 1
                    finishing += remaining <= width
            # One standalone verification can retire a cohort together.
            # Also cap consecutive mixed steps as the live decode set grows.
            self._hold_continuations = active >= width and finishing == active
            self._give_decode_turn = self._hold_continuations or (active >= 24 and getattr(self, "_last_mixed", False))
        elif (
            not self.num_spec_tokens
            and self.connector is None
            and self.mamba_has_prefill_checkpoint_blocks
            and self.mamba_partial_cache_hit
            and (capacity or getattr(self, "_last_mixed", False))
            and self.waiting
            and not getattr(self, "_last_decode_turn", False)
        ):
            # Give ready decodes one turn between mixed batches. The next
            # scheduling step must admit cached work even if it stays mixed.
            # A decode that exhausts its output budget can finish on the
            # decode graph. Count async placeholders as in-flight outputs.
            self._give_decode_turn = getattr(self, "_last_mixed", False) or (
                bool(self.running)
                and all(
                    r.num_computed_tokens >= r.num_prompt_tokens
                    and r.num_output_tokens + r.num_output_placeholders + 1 >= r.max_tokens
                    for r in self.running
                )
            )
        self._deferred_admission = False
        self._tail_checkpoints = {}
        probe = _GraphBatch(manager, capacity) if capacity else _CopyOwnership(manager)
        self.kv_cache_manager = probe
        try:
            out = super().schedule(*args, **kwargs)
        finally:
            self.kv_cache_manager = manager
            for m in manager.coordinator.single_type_managers:
                if hasattr(m, "_ascend_cross_plan"):
                    del m._ascend_cross_plan
                    if m._ascend_restore_allocate is None:
                        del m.allocate_new_blocks
                    else:
                        m.allocate_new_blocks = m._ascend_restore_allocate
                    del m._ascend_restore_allocate
                    if m._ascend_restore_count is None:
                        del m.get_num_blocks_to_allocate
                    else:
                        m.get_num_blocks_to_allocate = m._ascend_restore_count
                    del m._ascend_restore_count
        if self._tail_checkpoints:
            out._ascend_tail_checkpoints = {
                k: tuple(v) for k, v in self._tail_checkpoints.items() if k in out.num_scheduled_tokens
            }
        if probe.owners and out.kv_cache_block_copies:
            out._ascend_cow_owners = probe.owners
        if self.mamba_has_prefill_checkpoint_blocks and self.mamba_partial_cache_hit:
            width = self.num_spec_tokens + 1
            tokens = out.num_scheduled_tokens
            self._last_mixed = (
                (not self.num_spec_tokens or len(tokens) >= 16)
                and any(t > width for t in tokens.values())
                and any(t <= width for t in tokens.values())
            )
            self._last_decode_turn = self._deferred_admission
        return out

    def _mamba_block_aligned_split(
        self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
    ):
        if (
            self._give_decode_turn
            and not num_new_local_computed_tokens
            and request.num_computed_tokens >= request.num_prompt_tokens
            and 0 < num_new_tokens <= self.num_spec_tokens + 1
        ):
            self._ready_decodes += 1
        # Let a final MTP verification drain a cohort without a short prefill
        # tail in the same batch. No block allocation has happened for the
        # tail yet. Charge the turn so the next step must admit it.
        if (
            self._ready_decodes
            and self._hold_continuations
            and not num_new_local_computed_tokens
            and not num_external_computed_tokens
            and 0 < request.num_computed_tokens < request.num_prompt_tokens
            and not request.has_encoder_inputs
            and request.num_prompt_tokens - request.num_computed_tokens <= self.cache_config.block_size
        ):
            self._deferred_admission = True
            return 0
        if (
            self._give_decode_turn
            and self._ready_decodes
            and not request.num_computed_tokens
            and num_new_local_computed_tokens
            and not num_external_computed_tokens
            and request.num_prompt_tokens - num_new_local_computed_tokens > self.num_spec_tokens + 1
        ):
            self._deferred_admission = True
            return 0
        # Preserve a replayable prefill batch when the next local cache hit
        # would force eager execution. Core leaves the request at the head
        # of the queue on zero. Never block the first prefill or a continuation.
        if (
            num_new_local_computed_tokens
            and isinstance(self.kv_cache_manager, _GraphBatch)
            and not num_external_computed_tokens
            and not request.num_computed_tokens
            and not request.num_preemptions
            and not request.has_encoder_inputs
            and num_new_tokens > 1
            and num_new_tokens == request.num_prompt_tokens - num_new_local_computed_tokens
            and self.kv_cache_manager.would_leave_graph(num_new_tokens)
        ):
            return 0
        original = super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )
        start = num_new_local_computed_tokens
        end = request.num_prompt_tokens
        if not (
            start
            and not request.num_computed_tokens
            and not num_external_computed_tokens
            and self.mamba_has_prefill_checkpoint_blocks
            and self.mamba_partial_cache_hit
            and self.connector is None
            and end == request.num_prompt_tokens == request.num_tokens
            and original < end - start
        ):
            return original
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager
        from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position

        managers = [m for m in self.kv_cache_manager.coordinator.single_type_managers if isinstance(m, MambaManager)]
        if not managers:
            return original
        b = self.cache_config.block_size
        junction = request.shared_prefix_boundary
        if start < junction < end and (self.mamba_shared_prefix_checkpoint or junction - start >= b):
            return original
        h = self.hash_block_size
        alignment = self.mamba_prefill_checkpoint_alignment
        target = get_mamba_prefill_checkpoint_position(
            end, h, self.use_eagle_block_drop, self.num_hash_lookahead_tokens
        )
        # A fresh prefix hit leaves null columns before its
        # restore block. Reserve one of these columns for the checkpoint.
        if (
            alignment
            and h
            and h < b
            and start > b
            and not start % h
            and start < end <= (start // b + 1) * b
            and start + h <= target < end
            and end - target <= h
            and not (target - start) % alignment
            and not self.num_spec_tokens
            and num_new_tokens == end - start
            and not request.num_preemptions
            and all(
                m.block_size == b
                and m.cache_hit_alignment_tokens == h
                and m.has_prefill_checkpoint_blocks
                and self.cache_config.enable_prefix_caching
                for m in managers
            )
        ):
            plan = _TailCheckpoint(start, end, target, (start - 1) // b - 1)
            for m in managers:
                if not hasattr(m, "_ascend_cross_plan"):
                    _bind_cross_plan(m)
                m._ascend_cross_plan[request.request_id] = plan
            self._tail_checkpoints[request.request_id] = plan
            return num_new_tokens
        if not (
            alignment
            and start % b
            and not start % h
            and (end - 1) // b == start // b + 1
            and end - target < h
            and start + h <= target < end
            and not (target - start) % alignment
            and all(
                m.block_size == b and m.cache_hit_alignment_tokens == h and m.has_prefill_checkpoint_blocks
                for m in managers
            )
        ):
            return original
        # A partial-budget admission would start the three-step fallback.
        if num_new_tokens < end - start:
            if (
                end - start <= self.max_num_scheduled_tokens // 2
                and num_new_tokens < self.max_num_scheduled_tokens // 2
            ):
                return 0
            return original
        for m in managers:
            if not hasattr(m, "_ascend_cross_plan"):
                _bind_cross_plan(m)
            m._ascend_cross_plan[request.request_id] = (start, end, target)
        return num_new_tokens


def _bind_cross_plan(manager):
    original = manager.allocate_new_blocks
    manager._ascend_restore_allocate = vars(manager).get("allocate_new_blocks")
    plans = manager._ascend_cross_plan = {}
    count = manager.get_num_blocks_to_allocate
    manager._ascend_restore_count = vars(manager).get("get_num_blocks_to_allocate")

    def count_with_checkpoint(request_id, *args, **kwargs):
        blocks = count(request_id, *args, **kwargs)
        return blocks + int(isinstance(plans.get(request_id), _TailCheckpoint))

    manager.get_num_blocks_to_allocate = count_with_checkpoint

    def allocate(request_id, num_tokens, num_tokens_main_model):
        plan = plans.pop(request_id, None)
        result = original(request_id, num_tokens, num_tokens_main_model)
        if isinstance(plan, _TailCheckpoint):
            pages = manager.req_to_blocks[request_id]
            if num_tokens_main_model != plan.end or not pages[plan.column].is_null:
                raise RuntimeError("invalid GDN prefill checkpoint reservation")
            pages[plan.column] = manager.block_pool.get_new_blocks(1)[0]
            manager._checkpoints[request_id] = (plan.position, plan.column)
        elif plan and num_tokens_main_model == plan[1]:
            start, end, target = plan
            col = start // manager.block_size
            page = manager.req_to_blocks[request_id][col]
            if not (
                page.block_hash is None
                and not page.is_null
                and page.ref_cnt == 2
                and any(dst is page for src, dst in manager._pending_cow_copies)
            ):
                raise RuntimeError("expected a fenced private restore page")
            manager._checkpoints[request_id] = (target, col)
        return result

    manager.allocate_new_blocks = allocate
