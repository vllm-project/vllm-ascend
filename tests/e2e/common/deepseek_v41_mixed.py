# SPDX-License-Identifier: Apache-2.0
"""Observe V4.1 mixed serving topology and successful target graph replays."""

import os
import threading
from typing import TYPE_CHECKING, Any

import torch


def all_dp_results(result):
    # collective_rpc broadcasts to all DP engines but returns the first
    # engine's result. Gather on Gloo to expose every worker to the test.
    from vllm.distributed import get_dp_group

    group = get_dp_group()
    results: list[Any] = [None] * group.world_size
    torch.distributed.all_gather_object(results, result, group=group.cpu_group)
    return results


class DeepSeekV41MixedWorker:
    if TYPE_CHECKING:
        model_runner: Any
        vllm_config: Any

    def v41_mixed_inspect(self):
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
        from vllm.platforms import current_platform

        config = self.vllm_config
        return all_dp_results(
            {
                "physical_device": current_platform.visible_device_id_to_physical_device_id(torch.npu.current_device()),
                "visible_devices": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                "tp": get_tp_group().world_size,
                "dp": get_dp_group().world_size,
                "ep": get_ep_group().world_size,
                "dp_rank": get_dp_group().rank_in_group,
                "has_kv_transfer": config.kv_transfer_config is not None,
                "quantization": config.model_config.quantization,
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

    def v41_mixed_probe(self):
        from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

        # Install after startup so graph capture/warmup cannot satisfy the
        # request-time replay assertion. The wrapper preserves model outputs.
        if hasattr(self, "_v41_graph_lock"):
            raise RuntimeError("V4.1 mixed graph probe already installed")
        self._v41_graph_lock = threading.Lock()
        self._v41_graph_replays = 0
        original = ModelAclGraphManager.run_fullgraph

        def run_fullgraph(manager, *args, **kwargs):
            result = original(manager, *args, **kwargs)
            with self._v41_graph_lock:
                self._v41_graph_replays += 1
            return result

        ModelAclGraphManager.run_fullgraph = run_fullgraph

    def v41_mixed_records(self):
        from vllm.distributed import get_dp_group

        with self._v41_graph_lock:
            record = {"dp_rank": get_dp_group().rank_in_group, "graph_replays": self._v41_graph_replays}
        return all_dp_results(record)
