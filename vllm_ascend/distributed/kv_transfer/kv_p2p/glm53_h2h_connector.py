# SPDX-License-Identifier: Apache-2.0
"""Opt-in GLM Mooncake connector using host-only TCP KV staging."""

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (
    KVCacheRecvingThread,
    MooncakeConnector,
    MooncakeConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.utils.mooncake_tcp_stage import HostStage


class Glm53H2HRecvingThread(KVCacheRecvingThread):
    _use_h2h_layout = True

    def _incoming_mla_for_peer(self, remote_host):
        incoming = self.engine.incoming_mla
        if incoming is not None and remote_host == incoming.host:
            return incoming
        return None

    def _read_cache_ranges(self, session_id, local, remote, lengths, request_id):
        return self.engine.batch_transfer_sync_read(session_id, local, remote, lengths, request_id)


class Glm53H2HWorker(MooncakeConnectorWorker):
    _receive_thread_type = Glm53H2HRecvingThread
    _use_h2h_layout = True

    def _create_transfer_engine(self, device_name):
        if self.kv_role not in ("kv_producer", "kv_consumer"):
            raise ValueError("Glm53H2HConnector requires an explicit producer or consumer role")
        if getattr(self.vllm_config.model_config, "enable_sleep_mode", False):
            raise ValueError("Glm53H2HConnector does not support sleep mode")
        if self._prefill_pp_size != 1 or self.dcp_size != 1 or self.pcp_size != 1:
            raise ValueError("Glm53H2HConnector requires PP=1, PCP=1 and DCP=1")
        options = self.vllm_config.kv_transfer_config.kv_connector_extra_config
        return HostStage(self.side_channel_host, self.kv_role, options)

    def _register_transfer_buffers(self, register_regions):
        self.engine.register_buffer(register_regions.ptrs, register_regions.lengths)

    def _register_transfer_plane(self, layer_idx, plane, layer_name, tensor):
        if self.engine.incoming_mla is not None:
            self.engine.incoming_mla.register(layer_idx, plane, layer_name, tensor)


class Glm53H2HConnector(MooncakeConnector):
    """Mooncake scheduler and metadata with independent host TCP workers."""

    def _create_worker(self, vllm_config, engine_id, kv_cache_config):
        return Glm53H2HWorker(vllm_config, engine_id, kv_cache_config)
