# SPDX-License-Identifier: Apache-2.0
"""Connect V2 weight ownership, router inputs and worker lifetime to CPU MoE."""

import torch
from vllm.platforms import current_platform


def physical_device(device):
    index = device.index if device.index is not None else torch.npu.current_device()
    return current_platform.visible_device_id_to_physical_device_id(index)


def initialize_cpu_experts(model, manager, config, device):
    from cpu_moe_compute.runtime import CpuMoeRuntime

    runtime = CpuMoeRuntime(config, device, physical_device(device))
    manager.cpu_runtime = runtime
    try:
        bound = {}
        for layer in model.modules():
            binding = getattr(layer, "_expert_offload_binding", None)
            if binding is None:
                continue
            binding.mapping.update(binding.slot_to_expert)
            binding.mapping.device_map.copy_(binding.mapping.host_map)
            binding.cpu_execution = runtime.add_layer(
                resident=binding.resident,
                prepared=binding.host_store.prepared,
                num_experts=binding.num_experts,
                num_slots=binding.num_slots,
                mapping=binding.mapping.device_map,
                top_k=binding.top_k,
                hidden_size=layer.moe_config.hidden_dim,
                intermediate_size=layer.moe_config.intermediate_size_per_partition,
            )
            bound[layer] = binding.cpu_execution
        if config.prefetch_enabled:
            from vllm_ascend.models.deepseek_v4.model import DeepseekV4MoE

            ordered = [
                (parent, layer)
                for parent in model.modules()
                if isinstance(parent, DeepseekV4MoE)
                for layer in parent.experts.modules()
                if layer in bound
            ]
            if len(ordered) != len(bound):
                raise ValueError("CPU MoE prefetch requires a DeepSeek V4 gate for each target layer")
            for (source, layer), (target, next_layer) in zip(ordered, ordered[1:]):
                predictor = runtime.link_prefetch(
                    bound[layer], bound[next_layer], target.gate, next_layer.router._select_experts
                )
                if target.gate.tid2eid is not None or target.gate.bias_vl is not None:
                    manager.cpu_hooks.append(
                        source.register_forward_pre_hook(predictor.remember_input_ids, with_kwargs=True)
                    )
    except BaseException:
        manager.shutdown()
        raise
