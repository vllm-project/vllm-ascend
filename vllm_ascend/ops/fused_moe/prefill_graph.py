# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Bounded, model-owned MoE graphs for eager PCP prefill."""

from dataclasses import replace

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.hardware_profile import MoECommPolicy, get_current_hardware_profile
from vllm_ascend.quantization.quant_type import QuantType


def graph_pool_slack(segments, device):
    """Private-pool free blocks cannot serve ordinary eager allocations."""
    return sum(
        segment["total_size"] - segment["allocated_size"]
        for segment in segments
        if segment["device"] == device and tuple(segment["segment_pool_id"]) != (0, 0)
    )


def prefill_moe_graph_sizes(config):
    parallel = config.parallel_config
    text = config.model_config.hf_text_config
    if not (
        config.model_config.enforce_eager
        and getattr(text, "model_type", None) in ("deepseek_v41", "deepseek_v41_text")
        and getattr(config.cache_config, "swa_bounded_replay", False)
        and parallel.tensor_parallel_size == 1
        and parallel.prefill_context_parallel_size == 4
        and parallel.data_parallel_size == 2
        and not parallel.use_ubatching
        and config.lora_config is None
        and not parallel.enable_eplb
        and not get_ascend_config().multistream_overlap_shared_expert
        and get_current_hardware_profile().moe_comm_policy == MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY
    ):
        return ()
    full = config.scheduler_config.max_num_batched_tokens // parallel.prefill_context_parallel_size
    # PCP replay keeps one local window per rank, rather than dividing a
    # single window between PCP peers.
    tail = text.sliding_window
    # Keep the validated graph budget bounded. Other shapes remain eager.
    return (full, tail) if (full, tail) == (1024, 128) else ()


class PrefillMoEGraphs:
    """Share scratch in serial layer order; copy outputs before pool reuse."""

    def __init__(self, config):
        self.sizes = prefill_moe_graph_sizes(config)
        self.cut = max(config.model_config.hf_text_config.kv_source_layer_ids)
        self.pool = torch.npu.graph_pool_handle()
        self.buffers = {}
        self.graphs = {}

    def run(self, layer, hidden_states, router_logits, input_ids):
        stride = _EXTRA_CTX.max_tokens_across_dp
        parts = layer.layer_name.rsplit(".layers.", 1)
        if len(parts) != 2 or not parts[1].split(".", 1)[0].isdecimal():
            return None
        index = int(parts[1].split(".", 1)[0])
        if (
            stride not in self.sizes
            or (stride == self.sizes[0] and index > self.cut)
            or (stride == self.sizes[1] and index <= self.cut)
            or _EXTRA_CTX.is_draft_model
            or _EXTRA_CTX.moe_comm_type != MoECommType.ALLGATHER
            or layer.quant_type != QuantType.W4A8
            or layer.router.eplb_state is not None
        ):
            return None
        n = hidden_states.shape[0]
        key = stride, hidden_states.dtype, router_logits.dtype, input_ids.dtype if input_ids is not None else None
        if key not in self.buffers:
            self.buffers[key] = (
                hidden_states.new_empty((stride, hidden_states.shape[-1])),
                router_logits.new_empty((stride, router_logits.shape[-1])),
                input_ids.new_empty(stride) if input_ids is not None else None,
            )
        x, logits, ids = self.buffers[key]
        if n < stride:
            x.zero_()
            logits.zero_()
            if ids is not None:
                ids.zero_()
        x[:n].copy_(hidden_states)
        logits[:n].copy_(router_logits)
        if ids is not None:
            ids[:n].copy_(input_ids)
        graph_key = layer.layer_name, key
        if graph_key not in self.graphs:
            # All intended shapes are prewarmed before KV memory planning.
            # A new graph after that point would invalidate its memory budget.
            if not _EXTRA_CTX.in_profile_run:
                return None
            profile = _EXTRA_CTX.in_profile_run
            _EXTRA_CTX.in_profile_run = False
            try:
                layer._forward_impl_eager(hidden_states=x, router_logits=logits, input_ids=ids)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, pool=self.pool):
                    result = layer._forward_impl_eager(hidden_states=x, router_logits=logits, input_ids=ids)
            finally:
                _EXTRA_CTX.in_profile_run = profile
            self.graphs[graph_key] = graph, result
            logger.info("Captured eager-prefill MoE subgraph: layer=%s tokens=%d", layer.layer_name, stride)
        graph, result = self.graphs[graph_key]
        graph.replay()
        if isinstance(result, tuple):
            return result[0][:n].clone(), replace(result[1])
        return result[:n].clone()
