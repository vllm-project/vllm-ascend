# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bounded, model-owned MoE graphs for eager PCP prefill."""

from dataclasses import replace
from typing import Any

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.hardware_profile import MoECommPolicy, get_current_hardware_profile
from vllm_ascend.quantization.quant_type import QuantType


def graph_pool_slack(segments, device: int) -> int:
    """Private-pool free blocks cannot serve ordinary eager allocations."""
    return sum(
        segment["total_size"] - segment["allocated_size"]
        for segment in segments
        if segment["device"] == device and tuple(segment["segment_pool_id"]) != (0, 0)
    )


def prefill_moe_graph_sizes(config) -> tuple[int, ...]:
    parallel = getattr(config, "parallel_config", None)
    model_config = getattr(config, "model_config", None)
    plan = getattr(model_config, "prefill_moe_graph_plan", None)
    if not (
        parallel is not None
        and model_config is not None
        and getattr(model_config, "enforce_eager", False)
        and plan is not None
        and getattr(getattr(config, "cache_config", None), "swa_bounded_replay", False)
        and getattr(parallel, "tensor_parallel_size", 0) == 1
        and getattr(parallel, "prefill_context_parallel_size", 0) == 4
        and getattr(parallel, "data_parallel_size", 0) == 2
        and not getattr(parallel, "use_ubatching", False)
        and getattr(config, "lora_config", None) is None
        and not getattr(parallel, "enable_eplb", False)
        and not get_ascend_config().multistream_overlap_shared_expert
        and not (get_ascend_config().rl_config.enabled and get_ascend_config().rl_config.sleep_mode_extra_cleanup)
        and get_current_hardware_profile().moe_comm_policy == MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY
    ):
        return ()
    return plan[0]


def run_prefill_moe_graph(method, model_config, layer, hidden_states, router_logits, input_ids):
    if method is None:
        return None
    graphs = getattr(model_config, "_prefill_moe_graphs", None)
    if graphs is None:
        graphs = PrefillMoEGraphs(model_config.prefill_moe_graph_plan)
        model_config._prefill_moe_graphs = graphs
    return graphs.run(layer, hidden_states, router_logits, input_ids)


class PrefillMoEGraphs:
    """Share scratch in serial layer order; copy outputs before pool reuse."""

    def __init__(self, plan):
        self.sizes, self.cut = plan
        self.pool = torch.npu.graph_pool_handle()
        self.buffers: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
        self.graphs: dict[tuple[str, tuple[Any, ...]], tuple[Any, Any]] = {}

    def run(self, layer, hidden_states, router_logits, input_ids):
        stride = _EXTRA_CTX.max_tokens_across_dp
        parts = layer.layer_name.rsplit(".layers.", 1)
        if len(parts) != 2 or not parts[1].split(".", 1)[0].isdecimal():
            return None
        index = int(parts[1].split(".", 1)[0])
        if (
            stride != self.sizes[1 if index > self.cut else 0]
            or _EXTRA_CTX.is_draft_model
            or _EXTRA_CTX.moe_comm_type != MoECommType.ALLGATHER
            or layer.quant_type != QuantType.W4A8
            or layer.router.eplb_state is not None
        ):
            return None
        n = hidden_states.shape[0]
        key = (stride, hidden_states.dtype, router_logits.dtype, input_ids.dtype if input_ids is not None else None)
        graph_key = (layer.layer_name, key)
        # Runtime misses must not allocate beyond the profiled memory budget.
        if graph_key not in self.graphs and not _EXTRA_CTX.in_profile_run:
            return None
        if key not in self.buffers:
            self.buffers[key] = (
                hidden_states.new_empty((stride, hidden_states.shape[-1])),
                router_logits.new_empty((stride, router_logits.shape[-1])),
                input_ids.new_empty(stride) if input_ids is not None else None,
            )
        x, logits, ids = self.buffers[key]
        if n < stride:
            x[n:].zero_()
            logits[n:].zero_()
            if ids is not None:
                ids[n:].zero_()
        x[:n].copy_(hidden_states)
        logits[:n].copy_(router_logits)
        if ids is not None:
            ids[:n].copy_(input_ids)
        if graph_key not in self.graphs:
            _EXTRA_CTX.in_profile_run = False
            try:
                layer._forward_with_preselected_comm(hidden_states=x, router_logits=logits, input_ids=ids)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, pool=self.pool):
                    result = layer._forward_with_preselected_comm(hidden_states=x, router_logits=logits, input_ids=ids)
                if hasattr(graph, "super_kernel_optimize"):
                    graph.super_kernel_optimize(optimize_options={"dcci_after_kernel_end": [".*"]})
            finally:
                _EXTRA_CTX.in_profile_run = True
            self.graphs[graph_key] = (graph, result)
            logger.info("Captured eager-prefill MoE subgraph: layer=%s tokens=%d", layer.layer_name, stride)
        graph, result = self.graphs[graph_key]
        graph.replay()
        if isinstance(result, tuple):
            return result[0][:n].clone(), replace(result[1])
        return result[:n].clone()
