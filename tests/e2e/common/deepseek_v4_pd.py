# SPDX-License-Identifier: Apache-2.0
"""Observe V4 P/D topology, completed KV reads and request-time graph replay."""

import json
import os
import threading
from typing import TYPE_CHECKING, Any

import torch

from tests.e2e.common.glm53flash_pd import all_dp_results


class DeepSeekV4PDWorker:
    if TYPE_CHECKING:
        model_runner: Any
        vllm_config: Any

    def v4_pd_inspect(self):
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
                "num_hidden_layers": config.model_config.hf_text_config.num_hidden_layers,
                "quantization": config.model_config.quantization,
                "kv_dtype": config.cache_config.cache_dtype,
                "has_speculator": self.model_runner.speculator is not None,
                "spec_method": config.speculative_config.method,
                "draft_tokens": config.speculative_config.num_speculative_tokens,
                "prefix_caching": config.cache_config.enable_prefix_caching,
                "graph_mode": config.compilation_config.cudagraph_mode.name,
            }
        )

    def v4_pd_probe(self):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker
        from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
        from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager

        # Install once, after startup: capture/warmup cannot count as request
        # execution. Only this short-lived test worker receives these wrappers.
        if hasattr(self, "_v4_pd_lock"):
            raise RuntimeError("V4 P/D probes already installed")
        self._v4_pd_lock = threading.Lock()
        self._v4_pd_transfers: list[dict[str, Any]] = []
        self._v4_pd_read_bytes = 0
        self._v4_pd_graphs = {"target": 0, "draft": 0}
        original_read = pull_worker.batch_transfer_sync_read
        original_finish = pull_worker.MooncakePullRecvingThread._finish_request

        def read(engine, session_id, src_addrs, dst_addrs, lengths):
            result = original_read(engine, session_id, src_addrs, dst_addrs, lengths)
            if result >= 0:
                with self._v4_pd_lock:
                    self._v4_pd_read_bytes += sum(int(length) for length in lengths)
            return result

        def finish(receiver, request_id, request, failed):
            # _finish_request runs after all READ futures stop. Record before
            # publishing completion, so a completed HTTP response has a record.
            with self._v4_pd_lock:
                self._v4_pd_transfers.append(
                    {
                        "remote_request_id": request.remote_request_id,
                        "blocks_per_group": [len(group) for group in request.local_block_ids],
                        "failed": failed,
                    }
                )
            return original_finish(receiver, request_id, request, failed)

        def observe_graph(original, kind):
            def run_fullgraph(manager, *args, **kwargs):
                result = original(manager, *args, **kwargs)
                with self._v4_pd_lock:
                    self._v4_pd_graphs[kind] += 1
                return result

            return run_fullgraph

        pull_worker.batch_transfer_sync_read = read
        pull_worker.MooncakePullRecvingThread._finish_request = finish
        ModelAclGraphManager.run_fullgraph = observe_graph(ModelAclGraphManager.run_fullgraph, "target")
        DFlashAclGraphManager.run_fullgraph = observe_graph(DFlashAclGraphManager.run_fullgraph, "draft")

    def v4_pd_records(self):
        from vllm.distributed import get_dp_group

        with self._v4_pd_lock:
            record = {
                "dp_rank": get_dp_group().rank_in_group,
                "transfers": list(self._v4_pd_transfers),
                "read_bytes": self._v4_pd_read_bytes,
                "graphs": dict(self._v4_pd_graphs),
            }
        return all_dp_results(record)
