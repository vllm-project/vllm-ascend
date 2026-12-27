# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Producer-only export view for MiniMax M3 native FP8 prefill."""

from copy import copy

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePullConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import MooncakeSFACompatibleConnector

from .fp8_wire_cache import create_cache, wire_capacity


class MooncakeConnectorV2(MooncakePullConnector):
    """Keep the configured V2 name for factory and MultiConnector metrics lookup.

    The base connector sees a normal pull producer. Only this model-owned
    entry point knows which layers export a separate, bounded page table.
    """

    def __init__(self, vllm_config, role, kv_cache_config):
        transfer = vllm_config.kv_transfer_config
        self.capacity = wire_capacity(transfer)
        if not self.capacity or transfer.kv_role != "kv_producer":
            raise ValueError("MiniMax transfer views require a pull producer with compact slots")
        if MooncakeSFACompatibleConnector._uses_sparse_offload(vllm_config):
            raise ValueError("MiniMax transfer views do not support sparse KV offload")
        super().__init__(vllm_config, role, kv_cache_config)
        if self.connector_scheduler is not None:
            self.cache = create_cache(self.connector_scheduler)
        self.writer = None

    def reset_cache(self) -> bool:
        if self.connector_scheduler is not None:
            self.cache.reset()
        return True

    def register_kv_caches(self, kv_caches):
        # Keep device code out of the scheduler process. MultiConnector passes
        # the same dictionary to every child, including the native FP8 store.
        from vllm_ascend.attention.kv_cache_interface import resolve_connector_kv_caches

        from .fp8_wire import WireWriter

        assert self.connector_worker is not None
        context = self.connector_worker.vllm_config.compilation_config.static_forward_context
        resolved = resolve_connector_kv_caches(kv_caches, context)
        writer, view = WireWriter.prepare(self.connector_worker, self.capacity, resolved)
        super().register_kv_caches(view)
        writer.finalize_layout(super().get_handshake_metadata())
        self.writer = writer

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        if self.writer is not None:
            self.writer.save(self._connector_metadata, layer_name, kv_layer)

    def wait_for_save(self):
        if self.writer is not None:
            self.writer.finish(self._connector_metadata)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if (request.kv_transfer_params or {}).get("do_remote_decode") and not self.cache.can_admit(
            request.num_prompt_tokens, request.request_id
        ):
            return None, False
        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if (request.kv_transfer_params or {}).get("do_remote_decode"):
            self.cache.admit(request, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        meta = super().build_connector_meta(scheduler_output)
        meta.transfer_plan = self.cache.plan(scheduler_output)
        if meta.transfer_plan:
            scheduler_output.has_sync_kv_loads = True
        return meta

    def request_finished(self, request, block_ids):
        return self.request_finished_all_groups(request, (block_ids,))

    def request_finished_all_groups(self, request, block_ids):
        # Let native pull decide whether to publish and trim speculative blocks.
        delayed, params = super().request_finished_all_groups(request, block_ids)
        if delayed:
            assert params is not None
            params["remote_block_ids"] = self.cache.export(
                request.request_id, params["remote_block_ids"], params["remote_num_prompt_tokens"]
            )
        else:
            self.cache.release(request.request_id)
        return delayed, params

    def update_connector_output(self, connector_output):
        # A store completion is not a pull ACK. Isolate any earlier child
        # completions, then merge the native pull results back for vLLM.
        output = connector_output
        if connector_output.finished_sending:
            output = copy(connector_output)
            output.finished_sending = None
        super().update_connector_output(output)
        for request_id in output.finished_sending or ():
            self.cache.release(request_id)
        if output is not connector_output and output.finished_sending:
            connector_output.finished_sending.update(output.finished_sending)
