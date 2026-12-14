# SPDX-License-Identifier: Apache-2.0
from vllm.v1.core.sched.async_scheduler import AsyncScheduler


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


class AscendCopyScheduler(AsyncScheduler):
    def schedule(self, *args, **kwargs):
        manager = self.kv_cache_manager
        self._give_decode_turn = False
        self._ready_decodes = 0
        self._hold_continuations = False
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
        self._deferred_admission = False
        probe = _CopyOwnership(manager)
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
        if probe.owners and out.kv_cache_block_copies:
            out._ascend_cow_owners = probe.owners
        if self.mamba_has_prefill_checkpoint_blocks and self.mamba_partial_cache_hit:
            width = self.num_spec_tokens + 1
            tokens = out.num_scheduled_tokens
            self._last_mixed = (
                len(tokens) >= 16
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
            and not (start < request.shared_prefix_boundary < end)
        ):
            return original
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager
        from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position

        managers = [m for m in self.kv_cache_manager.coordinator.single_type_managers if isinstance(m, MambaManager)]
        if not managers:
            return original
        b = self.cache_config.block_size
        h = self.hash_block_size
        alignment = self.mamba_prefill_checkpoint_alignment
        target = get_mamba_prefill_checkpoint_position(
            end, h, self.use_eagle_block_drop, self.num_hash_lookahead_tokens
        )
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

    def allocate(request_id, num_tokens, num_tokens_main_model):
        plan = plans.pop(request_id, None)
        result = original(request_id, num_tokens, num_tokens_main_model)
        if plan and num_tokens_main_model == plan[1]:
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
