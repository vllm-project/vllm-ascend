# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Keep Qwen4 token-wise projections on the baseline prefill row shapes."""

from contextvars import ContextVar
from functools import wraps

import torch
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.gdn import supports_fused_checkpoint_prefill


class CheckpointProjections:
    """Share one host-side split plan across this model's eager forward."""

    def __init__(self, prefix: str):
        self.prefix = prefix
        self.lengths: ContextVar[tuple[int, ...]] = ContextVar("qwen4_checkpoint_lengths", default=())

    def run(self, forward, *args, **kwargs):
        metadata = get_forward_context().attn_metadata
        layer = metadata.get(self.prefix) if isinstance(metadata, dict) else None
        prefill = getattr(layer, "non_spec_prefill_metadata", None)
        plan = prefill.chunk.checkpoint_plan if prefill is not None else None
        if plan is None or not plan.projection_lengths:
            return forward(*args, **kwargs)
        token = self.lengths.set(plan.projection_lengths)
        try:
            return forward(*args, **kwargs)
        finally:
            self.lengths.reset(token)

    def bind(self, module: torch.nn.Module, *, mlp: bool = False) -> None:
        # Keep module identity, parameter names, and the upstream weight loader.
        # Only these model instances are adapted. No class-wide hooks.
        forward = module.forward
        current = self.lengths.get

        @wraps(forward)
        def project(*args, **kwargs):
            lengths = current()
            if not lengths:
                return forward(*args, **kwargs)
            x, *rest = args
            if x.shape[0] != sum(lengths):
                raise RuntimeError("Qwen4 checkpoint projection requires unsharded token rows")
            if mlp:
                # MoE may recycle its output buffer on the next invocation.
                # Copy directly into the final tensor, without clone + cat.
                output = torch.empty_like(x)
                for part, dest in zip(x.split(lengths), output.split(lengths)):
                    dest.copy_(forward(part, *rest, **kwargs))
                return output
            parts = [forward(part, *rest, **kwargs) for part in x.split(lengths)]
            # vLLM linear layers optionally return a shared, unapplied bias.
            if isinstance(parts[0], tuple):
                return (torch.cat([part[0] for part in parts]), *parts[0][1:])
            return torch.cat(parts)

        module.forward = project


def configure_checkpoint_projections(layers, config: VllmConfig) -> CheckpointProjections | None:
    gdns = [layer.linear_attn for layer in layers if hasattr(layer, "linear_attn")]
    if not gdns or not all(getattr(gdn, "_ascend_internal_checkpoint_enabled", False) for gdn in gdns):
        return None
    parallel = config.parallel_config
    if (
        config.scheduler_config.max_num_seqs != 1
        or not config.model_config.enforce_eager
        or config.model_config.dtype != torch.bfloat16
        or config.quant_config is not None
        or config.lora_config is not None
        or config.speculative_config is not None
        or config.cache_config.use_replayssm
        or parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.enable_expert_parallel
        or parallel.use_ubatching
        or any(layer.use_hc_sequence_parallel or layer.use_sequence_parallel for layer in layers)
        or any(getattr(layer.mlp, "is_sequence_parallel", False) for layer in layers)
        or any(
            getattr(layer.self_attn, "indexer", None) is None for layer in layers if not hasattr(layer, "linear_attn")
        )
        or not any(layer.ple is not None for layer in layers)
        or not supports_fused_checkpoint_prefill()
    ):
        return None

    projections = CheckpointProjections(gdns[0].prefix)
    for layer in layers:
        projections.bind(layer.mlp, mlp=True)
        if layer.ple is not None:
            projections.bind(layer.ple.kv_proj)
        if hasattr(layer, "linear_attn"):
            gdn = layer.linear_attn
            gdn.use_fused_checkpoint_prefill = True
            projections.bind(gdn.in_proj_qkvz)
            projections.bind(gdn.in_proj_ba)
            projections.bind(gdn.out_proj)
        else:
            qsa = layer.self_attn
            projections.bind(qsa.qkv_proj)
            projections.bind(qsa.o_proj)
            if hasattr(qsa.indexer, "index_qk_proj"):
                projections.bind(qsa.indexer.index_qk_proj)
    return projections
