# SPDX-License-Identifier: Apache-2.0
"""Opt-in GLM Mooncake connector using host-only TCP KV staging."""

from vllm_ascend.core.kv_cache_interface import AscendIndexerKPoolTailSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (
    KVCacheRecvingThread,
    MooncakeConnector,
    MooncakeConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_tcp_stage import HostStage


class Glm53H2HRecvingThread(KVCacheRecvingThread):
    def _iter_transfer_layers(self, layer_indices):
        # Every visit enumerates all planes associated with the slot.
        return dict.fromkeys(layer_indices)

    def _cache_planes_to_reformat(self, cache):
        return MooncakeConnectorWorker._as_kv_cache_tuple(cache)

    def __init__(self, *args, cache_importer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_importer = cache_importer

    def _uses_unpartitioned_transfer_group(self, group_spec):
        return group_spec.get("kv_cache_spec_type") == AscendIndexerKPoolTailSpec.__name__

    def _group_skip_kv_reformat(self, group_spec):
        return self._uses_unpartitioned_transfer_group(group_spec) or super()._group_skip_kv_reformat(group_spec)

    def _begin_cache_import(self, remote_host, request_id):
        if self.cache_importer is not None:
            return self.cache_importer.begin(remote_host, request_id)
        return None

    def _read_cache_ranges(self, session_id, local, remote, lengths, request_id):
        return self.engine.batch_transfer_sync_read(session_id, local, remote, lengths, request_id)


class Glm53H2HWorker(MooncakeConnectorWorker):
    def _get_layout_metadata_index(self, layer_name, num_attn_module):
        if not isinstance(self._get_layer_spec(layer_name), AscendIndexerKPoolTailSpec):
            return None
        from vllm.v1.worker.utils import extract_layer_index

        return 3 * self.total_layers + extract_layer_index(layer_name, num_attn_module)

    def _get_spec_total_num_kv_heads(self, spec, layer_idx):
        if isinstance(spec, AscendIndexerKPoolTailSpec):
            return 1
        return super()._get_spec_total_num_kv_heads(spec, layer_idx)

    def _get_kernel_block_ids(self, layer_indices, meta, group_idx, group_spec):
        if group_spec["kv_cache_spec_type"] != AscendIndexerKPoolTailSpec.__name__:
            return super()._get_kernel_block_ids(layer_indices, meta, group_idx, group_spec)
        group_id = self._get_kv_cache_group_id(group_idx, group_spec)
        local = list(meta.local_block_ids[group_id])
        remote = list(meta.remote_block_ids[group_id])
        if not local or meta.num_external_tokens <= 0:
            return [], []
        if len(local) != 1 or len(remote) != 1:
            raise ValueError("Mooncake indexer tail requires one fixed page on each endpoint")
        return local, remote

    def _create_transfer_backend(self):
        if self.kv_role not in ("kv_producer", "kv_consumer"):
            raise ValueError("Glm53H2HConnector requires an explicit producer or consumer role")
        if getattr(self.vllm_config.model_config, "enable_sleep_mode", False):
            raise ValueError("Glm53H2HConnector does not support sleep mode")
        if self._prefill_pp_size != 1 or self.dcp_size != 1 or self.pcp_size != 1:
            raise ValueError("Glm53H2HConnector requires PP=1, PCP=1 and DCP=1")
        options = self.vllm_config.kv_transfer_config.kv_connector_extra_config
        from vllm_ascend.models.glm5next.kv_cache_import import create_cache_import_adapter

        self.cache_importer = create_cache_import_adapter(options, self.kv_role)
        return HostStage(self.side_channel_host, self.kv_role, options)

    def _create_receive_thread(self, *args, **kwargs):
        if self.cache_importer is not None:
            layer_name_to_idx = {
                name: index
                for spec, indices in self.kv_group2layeridx.values()
                for name, index in zip(spec["layer_names"], indices)
            }
            next_plane = {}
            # Match the order used to build the worker metadata arrays.
            for layer_name, cache in self.kv_caches.items():
                layer_idx = layer_name_to_idx[layer_name]
                for tensor in self._as_kv_cache_tuple(cache):
                    plane = next_plane.get(layer_idx, 0)
                    self.cache_importer.register(layer_idx, plane, layer_name, tensor)
                    next_plane[layer_idx] = plane + 1
        return Glm53H2HRecvingThread(*args, cache_importer=self.cache_importer, **kwargs)


class Glm53H2HConnector(MooncakeConnector):
    """Mooncake scheduler and metadata with independent host TCP workers."""

    def _create_worker(self, vllm_config, engine_id, kv_cache_config):
        return Glm53H2HWorker(vllm_config, engine_id, kv_cache_config)
