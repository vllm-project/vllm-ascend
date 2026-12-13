# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed FlashInfer QFA buffers for MRV2 full graphs."""

from dataclasses import dataclass

import torch

from vllm_ascend.attention.attention_c4_mxfp import AscendC4MXFPAttentionBackendImpl
from vllm_ascend.attention.attention_v1 import AscendMetadata


@dataclass
class _LegacyQFASchedule:
    impl: AscendC4MXFPAttentionBackendImpl
    max_query_len: int
    layout: str
    mask_mode: int
    lengths: tuple[torch.Tensor, torch.Tensor] | None = None
    schedule: torch.Tensor | None = None

    def refresh(self, lengths: tuple[torch.Tensor, torch.Tensor]) -> None:
        if self.lengths is None:
            self.lengths = lengths
            self.schedule = self.impl._build_qfa_plan(*lengths, self.max_query_len, self.mask_mode, self.layout)
            return
        for fixed, current in zip(self.lengths, lengths):
            if fixed.shape != current.shape:
                raise RuntimeError("FlashInfer QFA length buffers no longer match the captured batch")
            fixed.copy_(current)
        self.impl._build_qfa_plan(*self.lengths, self.max_query_len, self.mask_mode, self.layout, out=self.schedule)


@dataclass
class _QFAPlan:
    outputs: tuple[torch.Tensor, torch.Tensor]
    legacy_schedule: _LegacyQFASchedule | None = None


class FlashInferQFAGraphPlans:
    def __init__(self, forward_context, *, metadata_in_graph: bool = False):
        self.layers = {
            name: layer.impl
            for name, layer in forward_context.items()
            if isinstance(getattr(layer, "impl", None), AscendC4MXFPAttentionBackendImpl)
        }
        if not self.layers:
            raise RuntimeError("FlashInfer C4A4 graph setup found no C4 attention layers")
        self.metadata_in_graph = metadata_in_graph
        self.buckets: dict[tuple[int, int, int], dict[str, _QFAPlan]] = {}

    def prepare_capture(self, metadata: dict[str, AscendMetadata]) -> None:
        first = metadata[next(iter(self.layers))]
        tokens = first.num_actual_tokens
        max_query_len = first.max_query_len or tokens
        bucket = self.buckets.setdefault((tokens, first.seq_lens_gpu.numel(), max_query_len), {})
        shared_outputs: dict[tuple, _QFAPlan] = {}
        shared_schedules: dict[tuple, _LegacyQFASchedule] = {}
        bound_schedules: set[int] = set()
        for name, impl in self.layers.items():
            layer_metadata = metadata[name]
            layout = impl._qfa_query_scale_layout(impl.num_heads, max_query_len)
            mask_mode = impl._qfa_mask_mode(max_query_len)
            key = impl._qfa_plan_key(max_query_len, mask_mode, layout)
            signature = id(layer_metadata), key
            if signature not in shared_outputs:
                plan = bucket.get(name)
                if plan is None:
                    device_tensor = layer_metadata.query_start_loc_gpu
                    output = device_tensor.new_empty((tokens * impl.num_heads * impl.head_size,), dtype=torch.bfloat16)
                    outputs = (
                        output.view(tokens, impl.num_heads, impl.head_size),
                        device_tensor.new_empty((0,), dtype=torch.float32),
                    )
                    plan = _QFAPlan(outputs)
                shared_outputs[signature] = plan
            plan = shared_outputs[signature]
            bucket[name] = plan
            # For graph-safe metadata, the backend derives lengths and builds
            # the schedule during capture, using the runner's persistent inputs.
            if not self.metadata_in_graph:
                step_cache = layer_metadata.qfa_shared_metadata_cache
                schedule_key = (id(step_cache) if step_cache is not None else id(layer_metadata), key)
                schedule = shared_schedules.get(schedule_key)
                if schedule is None:
                    schedule = plan.legacy_schedule
                    if schedule is None or id(schedule) in bound_schedules:
                        schedule = _LegacyQFASchedule(impl, max_query_len, layout, mask_mode)
                    schedule.refresh(impl._qfa_step_lengths(layer_metadata, tokens))
                    shared_schedules[schedule_key] = schedule
                    bound_schedules.add(id(schedule))
                plan.legacy_schedule = schedule
                cache = impl._qfa_step_cache(layer_metadata)
                cache["lengths"] = schedule.lengths
                cache[key] = schedule.schedule
            if layer_metadata.flashinfer_qfa_out is None:
                layer_metadata.flashinfer_qfa_out = {}
            layer_metadata.flashinfer_qfa_out[key] = plan.outputs

    def refresh(self, desc, metadata: dict[str, AscendMetadata]) -> None:
        max_query_len = desc.max_query_len or desc.uniform_token_count or desc.num_tokens
        for name in self.layers:
            if (metadata[name].max_query_len or 1) > max_query_len:
                raise RuntimeError("FlashInfer QFA replay exceeds the captured query length bound")
        if self.metadata_in_graph:
            return
        bucket = self.buckets[(desc.num_tokens, desc.num_reqs, max_query_len)]
        refreshed = set()
        for name, plan in bucket.items():
            schedule = plan.legacy_schedule
            assert schedule is not None
            if id(schedule) in refreshed:
                continue
            layer_metadata = metadata[name]
            lengths = schedule.impl._qfa_step_lengths(layer_metadata, desc.num_tokens)
            schedule.refresh(lengths)
            refreshed.add(id(schedule))
