# SPDX-License-Identifier: Apache-2.0
"""Observe successful V4.1 hybrid KV transfers and graph execution in E2E workers."""

import json
import os
import threading
from typing import TYPE_CHECKING, Any

import torch

from tests.e2e.common.glm53flash_pd import all_dp_results


class DeepSeekV41PDWorker:
    if TYPE_CHECKING:
        model_runner: Any
        vllm_config: Any

    def v41_pd_inspect(self):
        from vllm.distributed import get_dp_group, get_ep_group, get_pcp_group, get_tp_group
        from vllm.platforms import current_platform

        config = self.vllm_config
        return all_dp_results(
            {
                "physical_device": current_platform.visible_device_id_to_physical_device_id(torch.npu.current_device()),
                "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                "comm_resources": json.loads(os.environ.get("ASCEND_LOCAL_COMM_RES", "{}")),
                "tp": get_tp_group().world_size,
                "pcp": get_pcp_group().world_size,
                "dp": get_dp_group().world_size,
                "ep": get_ep_group().world_size,
                "dp_rank": get_dp_group().rank_in_group,
                "connector": config.kv_transfer_config.kv_connector,
                "role": config.kv_transfer_config.kv_role,
                "has_engram": any(getattr(module, "has_engram", False) for module in self.model_runner.model.modules()),
                "engram_offload": config.engram_config.cpu_offload,
                "engram_shared": config.engram_config.dp_shared_memory,
                "has_speculator": self.model_runner.speculator is not None,
                "spec_method": config.speculative_config.method,
                "draft_tokens": config.speculative_config.num_speculative_tokens,
                "prefix_caching": config.cache_config.enable_prefix_caching,
                "graph_mode": config.compilation_config.cudagraph_mode.name,
            }
        )

    def v41_pd_probe(self):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_hybrid_connector import KVCacheRecvingThread
        from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

        # One installation per worker lifetime. Receive callbacks can run on
        # several threads; the lock also protects RPC snapshots of their records.
        if hasattr(self, "_v41_pd_lock"):
            raise RuntimeError("V4.1 P/D probes already installed")
        self._v41_pd_lock = threading.Lock()
        self._v41_pd_transfers = []
        self._v41_pd_graphs = 0
        original_transfer = KVCacheRecvingThread._transfer_kv_cache_all_groups
        original_graph = ModelAclGraphManager.run_fullgraph

        def transfer(receiver, metadata):
            result = original_transfer(receiver, metadata)
            blocks = [len(group) for group in metadata["local_block_ids"]]
            # The original raises on a failed transfer. Empty full-prefix hits
            # return without a read, so they must not count as transfer evidence.
            if sum(blocks):
                with self._v41_pd_lock:
                    self._v41_pd_transfers.append(
                        {"remote_request_id": metadata["remote_request_id"], "blocks_per_group": blocks}
                    )
            return result

        def run_fullgraph(manager, *args, **kwargs):
            result = original_graph(manager, *args, **kwargs)
            with self._v41_pd_lock:
                self._v41_pd_graphs += 1
            return result

        KVCacheRecvingThread._transfer_kv_cache_all_groups = transfer
        ModelAclGraphManager.run_fullgraph = run_fullgraph

    def v41_pd_records(self):
        from vllm.distributed import get_dp_group

        with self._v41_pd_lock:
            record = {
                "dp_rank": get_dp_group().rank_in_group,
                "transfers": list(self._v41_pd_transfers),
                "graph_replays": self._v41_pd_graphs,
            }
        return all_dp_results(record)
