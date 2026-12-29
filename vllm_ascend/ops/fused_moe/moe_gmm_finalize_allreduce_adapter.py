# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""FlashInfer-backed MoE tail for compatible TP16 W8A8 layers.

The normal Ascend routing and GMM1 prefix produce the inputs. Fused MoE consumes the
local shared partial or computes its Down projection from quantized activations,
then returns the already reduced, complete MoE output. Plans initialize after
weight loading, before KV cache profiling and outside graph capture.
"""

from __future__ import annotations

import math
import secrets
from contextlib import suppress
from functools import cache
from multiprocessing import shared_memory
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import build_fused_experts_input
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
from vllm_ascend.ops.fused_moe.dataclass.shared_experts import RoutedMoEMilestones
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import build_token_dispatch_input
from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method
from vllm_ascend.ops.fused_moe.moe_mlp import _unified_apply_activation, maybe_record_event
from vllm_ascend.ops.fused_moe.shared_experts import SharedExpertMLPPath, SharedExpertParallelMode
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicFusedMoEMethod,
    AscendW8A8DynamicLinearMethod,
)
from vllm_ascend.quantization.quant_type import QuantType

_TP_SIZE = 16


@cache
def _load_flashinfer():
    """Load the optional backend in each worker, before collective admission."""
    from flashinfer.fused_moe import MoeAllReduceContext, MoeGmmFinalizeAllReduce
    from flashinfer.runtime import current_hardware

    if current_hardware().soc_model != "Ascend910C":
        raise ValueError("FlashInfer fused MoE requires Atlas A3")
    if not callable(getattr(MoeAllReduceContext, "bind_current_stream", None)):
        raise RuntimeError("Update FlashInfer fused MoE: the serving-stream binding API is unavailable")
    return MoeAllReduceContext, MoeGmmFinalizeAllReduce


def _is_single_node_group(group):
    """Check shared-memory visibility without requiring a CPU process group."""
    rank = dist.get_rank(group)
    device = torch.device("npu", torch.npu.current_device())
    description: list[tuple[str, bytes] | None] = [None]
    shm = None
    visible = False
    try:
        if rank == 0:
            try:
                token = secrets.token_bytes(32)
                shm = shared_memory.SharedMemory(create=True, size=len(token))
                assert shm.buf is not None
                shm.buf[: len(token)] = token
                description[0] = (shm.name, token)
            except Exception:
                # A failed root allocation must still reach every collective.
                pass
        dist.broadcast_object_list(
            description, src=dist.get_global_rank(group, 0), group=group, device=device
        )
        if description[0] is not None:
            name, token = description[0]
            try:
                if rank != 0:
                    # Only the creator owns cleanup of this shared-memory name.
                    with patch("multiprocessing.resource_tracker.register", lambda *args, **kwargs: None):
                        shm = shared_memory.SharedMemory(name=name)
                assert shm is not None and shm.buf is not None
                visible = bytes(shm.buf[: len(token)]) == token
            except Exception:
                visible = False
        # This collective also keeps the root segment alive until all peers read it.
        result = torch.tensor([int(visible)], dtype=torch.int32, device=device)
        dist.all_reduce(result, op=dist.ReduceOp.MIN, group=group)
        return bool(result.item())
    finally:
        if shm is not None:
            # Probe cleanup must not change the collectively agreed result.
            with suppress(OSError):
                shm.close()
            if rank == 0:
                with suppress(OSError):
                    shm.unlink()


class _ModelRuntime:
    """Retain FlashInfer plans across serialized eager calls and graph replays."""

    def __init__(self, group, context_type, *, graph_enabled=False):
        self.context = context_type(group.device_group)
        self.graph_enabled = graph_enabled
        self._closing = False

    def begin_close(self):
        """Stop new submissions before the worker tears down its model runner."""
        self._closing = True

    def close(self):
        self.begin_close()
        # FlashInfer drains devices, coordinates all ranks and retains failed
        # closes for retry. Do not duplicate its communication lifecycle here.
        self.context.close()

    def launch(
        self, plan, x, token_scale, weights, row_idx, shared, *, topk_ids, shared_x=None, shared_token_scale=None
    ):
        """Submit on the serving stream, after eager warmup for graph capture."""
        if self._closing:
            raise RuntimeError("Fused MoE communicator is closing or closed")
        if torch.npu.is_current_stream_capturing() and not self.graph_enabled:
            raise RuntimeError("Fused MoE graph capture was not enabled during initialization")
        # FlashInfer synchronizes once when an eager serving stream changes.
        # Capture must already use that stream; no migration occurs in a graph.
        self.context.bind_current_stream()
        stream = torch.npu.current_stream()
        # Shared inputs originate on the shared-expert stream. Keep their
        # allocations alive through the consumption on this serving stream.
        for tensor in (x, token_scale, weights, row_idx, shared, topk_ids, shared_x, shared_token_scale):
            if tensor is not None:
                tensor.record_stream(stream)
        output = plan.run(
            x,
            token_scale,
            weights,
            row_idx,
            topk_ids,
            shared_output=shared,
            shared_x=shared_x,
            shared_token_scale=shared_token_scale,
        )
        # The plan reuses its output. Preserve each eager call/graph instance's
        # result before a subsequent invocation can overwrite that storage.
        return output.clone()


def validate_moe_runner(runner):
    """Validate static metadata once; never read routing values back to the CPU."""
    import torch_npu

    config = runner.moe_config
    layer = runner.routed_experts
    scheme = getattr(layer.quant_method, "quant_method", None)
    if not math.isfinite(runner.routed_scaling_factor) or abs(runner.routed_scaling_factor) > 3.4028234663852886e38:
        raise ValueError("Fused MoE routed scaling factor must be finite float32")
    expected = {
        "hidden_dim": 6144,
        "intermediate_size_per_partition": 128,
        "num_experts": 256,
        "num_local_experts": 256,
        "num_logical_experts": 256,
        "experts_per_token": 8,
        "tp_size": 16,
        "ep_size": 1,
        "dp_size": 1,
    }
    for name, value in expected.items():
        actual = getattr(config, name, None)
        if actual != value:
            raise ValueError(f"Fused MoE {runner.layer_name}: {name}={actual}, expected {value}")
    if config.in_dtype != torch.bfloat16 or layer.quant_type != QuantType.W8A8:
        raise ValueError("Fused MoE requires BF16 activations and INT8 W8A8 dynamic expert weights")
    if type(scheme) is not AscendW8A8DynamicFusedMoEMethod or scheme.use_expert_weight_list:
        raise ValueError("Fused MoE requires the stacked W8A8 dynamic scheme without EPLB")
    if (
        config.is_sequence_parallel
        or config.skip_final_all_reduce
        or config.has_bias
        or config.is_lora_enabled
        or config.should_defer_moe_finalize(1)
        or runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
        or runner.shared_expert_gate is not None
        or layer.apply_router_weight_on_input
        or layer.global_redundant_expert_num
    ):
        raise ValueError(
            "Fused MoE requires plain TP MoE without deferred reduction, transforms, bias or input routing weights"
        )
    shared = runner.ascend_shared_experts
    if shared is None or shared.parallel_mode() is not SharedExpertParallelMode.TENSOR_PARALLEL:
        raise ValueError("Fused MoE requires an unreduced tensor-parallel shared expert")
    w2, scale = layer.w2_weight, layer.w2_weight_scale
    if w2.dtype != torch.int8 or tuple(w2.shape) != (256, 128, 6144):
        raise ValueError("Fused MoE requires post-load w2 INT8 [256,128,6144]")
    if not w2.is_contiguous() or torch_npu.get_npu_format(w2) != 29:
        raise ValueError("Fused MoE requires post-load w2 FRACTAL_NZ (format 29)")
    if scale.dtype != torch.bfloat16 or tuple(scale.shape) != (256, 6144):
        raise ValueError("Fused MoE requires w2 scale BF16 [256,6144]")
    if not scale.is_contiguous() or torch_npu.get_npu_format(scale) != 2:
        raise ValueError("Fused MoE requires contiguous ND w2 scales")
    return scheme


def validate_shared_down(runner):
    """Check the actual shared schemes and post-load metadata before HCCL setup."""
    import torch_npu

    shared = runner.ascend_shared_experts
    layer = shared.layer
    if shared._select_mlp_path() is not SharedExpertMLPPath.A8_INT_FUSED:
        raise ValueError("Fused MoE shared Down requires the W8A8 dynamic INT8 activation path without LoRA")
    if getattr(layer, "expert_gate", None) is not None:
        raise ValueError("Fused MoE shared Down does not support a shared output gate")
    metadata = []
    for name, shape in (("gate_up_proj", (6144, 256)), ("down_proj", (128, 6144))):
        linear = getattr(layer, name)
        scheme = getattr(getattr(linear, "quant_method", None), "quant_method", None)
        if type(scheme) is not AscendW8A8DynamicLinearMethod or scheme.act_quant_type != torch.int8:
            raise ValueError(f"Fused MoE shared {name} requires the actual W8A8 dynamic INT8 linear scheme")
        if getattr(linear, "bias", None) is not None:
            raise ValueError(f"Fused MoE shared {name} does not support bias")
        weight, scale = linear.weight, linear.weight_scale
        if weight.dtype != torch.int8 or tuple(weight.shape) != shape:
            raise ValueError(f"Fused MoE shared {name} requires post-load INT8 {shape}")
        weight_format = torch_npu.get_npu_format(weight)
        if not weight.is_contiguous() or weight_format != 29:
            raise ValueError(f"Fused MoE shared {name} requires FRACTAL_NZ (format 29)")
        if scale.dtype != torch.bfloat16 or tuple(scale.shape) != (shape[1],) or not scale.is_contiguous():
            raise ValueError(f"Fused MoE shared {name} requires contiguous BF16 scale [{shape[1]}]")
        if torch_npu.get_npu_format(scale) != 2:
            raise ValueError(f"Fused MoE shared {name} requires ND scales")
        metadata.append(
            (
                name,
                type(scheme).__name__,
                tuple(weight.shape),
                str(weight.dtype),
                weight_format,
                tuple(scale.shape),
                str(scale.dtype),
            )
        )
    if not getattr(layer.down_proj, "input_is_parallel", False):
        raise ValueError("Fused MoE shared Down requires an already TP-sharded input")
    return layer.down_proj.weight, layer.down_proj.weight_scale, metadata


def _unsupported_runtime_reason(config, ascend_config) -> str | None:
    """Check model-wide contracts before loading libraries or allocating HCCL windows."""
    parallel = config.parallel_config
    for name in ("enable_expert_parallel", "enable_eplb", "enable_dbo", "use_sequence_parallel_moe"):
        if getattr(parallel, name, False):
            return f"{name} is enabled"
    required_sizes = {
        "tensor_parallel_size": _TP_SIZE,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "decode_context_parallel_size": 1,
    }
    for name, expected in required_sizes.items():
        if getattr(parallel, name, 1) != expected:
            return f"requires {name}={expected}"
    for name in ("lora_config", "speculative_config"):
        if getattr(config, name, None) is not None:
            return f"{name} is enabled"
    model = config.model_config
    if model.dtype != torch.bfloat16:
        return "requires BF16 model activations"
    if getattr(model, "enable_sleep_mode", False):
        return "persistent HCCL windows do not support sleep/wake"
    if not model.enforce_eager and config.compilation_config.cudagraph_mode not in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
    ):
        return "FlashInfer fused MoE requires eager execution or FULL_DECODE_ONLY graphs"
    offload = getattr(config, "offload_config", None)
    if (
        getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0)
        or getattr(getattr(offload, "prefetch", None), "offload_group_size", 0)
        or ascend_config.expert_offload_config.enabled
    ):
        return "requires resident weights without CPU/expert offload"
    for name in ("enable_shared_expert_dp", "enable_force_eplb", "mix_placement", "enable_fused_mc2"):
        if getattr(ascend_config, name):
            return f"{name} is enabled"
    if ascend_config.rl_config.enabled:
        return "prepared plans do not support RL weight reloading"
    if ascend_config.xlite_graph_config.enabled:
        return "Xlite graphs are unsupported"
    compilation = ascend_config.ascend_compilation_config
    if compilation.enable_static_kernel or compilation.enable_super_kernel:
        return "static kernel and super kernel execution are unsupported"
    return None


def initialize_gmm_finalize_allreduce(model):
    """Admit compatible layers at startup; the runner selects B1 at runtime."""
    if getattr(model, "_fused_moe_runtime", None) is not None:
        return
    config = get_current_vllm_config()
    group = get_tp_group()
    reason = _unsupported_runtime_reason(config, get_ascend_config())
    if group.world_size != _TP_SIZE:
        logger.info("Fused MoE auto-selection: using ordinary MoE (%s)", reason or "requires a TP16 group")
        return
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner

    runners, schemes, shared_down = [], [], []
    error = None
    try:
        if reason is not None:
            raise ValueError(reason)
        for runner in model.modules():
            if not isinstance(runner, AscendMoERunner):
                continue
            try:
                scheme = validate_moe_runner(runner)
                # Shared Down follows the effective overlap mode. Gate-Up and
                # activation stay on the shared stream, with no user switch.
                shared_weights = (
                    validate_shared_down(runner) if runner.ascend_shared_experts.multistream_overlap else None
                )
            except ValueError as exc:
                logger.debug("Fused MoE auto-selection: skip %s: %s", runner.layer_name, exc)
                continue
            runners.append(runner)
            schemes.append(scheme)
            shared_down.append(shared_weights)
        if not runners:
            error = "no compatible B1/TopK8/K128/N6144/TP16 W8A8 MoE layers"
        else:
            context_type, plan_type = _load_flashinfer()
    except Exception as exc:
        error = str(exc)
    signature = {
        "layers": [r.layer_name for r in runners],
        "routed_scales": [r.routed_scaling_factor for r in runners],
        "shared_down": [item[2] if item is not None else None for item in shared_down],
    }
    # All TP ranks must select the same layers before allocating fused MoE windows.
    # Auto-selection falls back collectively if any rank lacks a dependency.
    reports = [None] * group.world_size
    dist.all_gather_object(reports, (error, signature), group=group.device_group)
    errors = {rank: item[0] for rank, item in enumerate(reports) if item[0] is not None}
    metadata_mismatch = any(item[1] != reports[0][1] for item in reports)
    if errors or metadata_mismatch:
        if group.rank_in_group == 0:
            logger.info(
                "Fused MoE auto-selection: using ordinary MoE across TP ranks; errors=%s metadata_mismatch=%s",
                errors,
                metadata_mismatch,
            )
        return
    # The kernel uses direct MTE writes to every XOR peer; it does not have a
    # cross-node RDMA transport. Verify shared-memory visibility over HCCL.
    if not _is_single_node_group(group.device_group):
        if group.rank_in_group == 0:
            logger.info("Fused MoE auto-selection: using ordinary MoE (requires single-node TP16)")
        return
    # Once HCCL initialization starts, failures must propagate. A local
    # fallback here could leave peers waiting inside the communication setup.
    graph_enabled = (
        not config.model_config.enforce_eager
        and config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    )
    runtime = _ModelRuntime(group, context_type, graph_enabled=graph_enabled)
    model._fused_moe_runtime = runtime
    plans = []
    for index, runner in enumerate(runners):
        layer = runner.routed_experts
        shared_weights = shared_down[index]
        shared_options = (
            dict(shared_w2=shared_weights[0], shared_w2_scale=shared_weights[1])
            if shared_weights is not None
            else {}
        )
        plans.append(
            plan_type(
                runtime.context,
                layer.w2_weight,
                layer.w2_weight_scale,
                routed_scale=runner.routed_scaling_factor,
                **shared_options,
            )
        )
    # FlashInfer checks plan order and completes all-rank initialization once.
    runtime.context.seal()
    for runner, plan, scheme in zip(runners, plans, schemes):
        runner._fused_moe_allreduce = GmmFinalizeAllReduceAdapter(
            runner,
            plan,
            scheme,
            runtime=runtime,
        )
    logger.info(
        "FlashInfer fused MoE ready: layers=%d B1/TopK8/K128/N6144/TP16 graph_enabled=%s shared_down_layers=%d",
        len(runners),
        graph_enabled,
        sum(item is not None for item in shared_down),
    )


def _apply_moe_mlp_prefix(mlp_compute_input, quant_method):
    """Run GMM1/activation/quantization, stopping before the fused GMM2 tail."""
    if quant_method.supports_fused_activation(mlp_compute_input.activation):
        hidden_states, act_out_scale = quant_method.apply_gmm1_act_quant(mlp_compute_input)
    else:
        hidden_states = quant_method.apply_gmm1(mlp_compute_input)
        hidden_states = _unified_apply_activation(mlp_compute_input, hidden_states, quant_method)
        hidden_states, act_out_scale = quant_method.apply_act_quant(mlp_compute_input, hidden_states)

    return hidden_states, act_out_scale


class GmmFinalizeAllReduceAdapter:
    def __init__(self, runner, plan, quant_method, *, runtime):
        self.runner = runner
        self.plan = plan
        self.quant_method = quant_method
        self.runtime = runtime

    def forward(self, hidden_states, router_logits, shared_experts_input=None, input_ids=None):
        runner, layer = self.runner, self.runner.routed_experts
        shared = runner.ascend_shared_experts
        # Keep routing and shared-stream work inside the opaque graph entry.
        if tuple(hidden_states.shape) != (1, 6144) or hidden_states.dtype != torch.bfloat16:
            raise ValueError("Fused MoE forward requires BF16 [1,6144]")
        shared_input = shared_experts_input if shared_experts_input is not None else hidden_states
        prepared_shared = shared.prepare_input_before_routed(shared_input)
        logits, shared_ready, router_ready, submitted = runner._prepare_router_and_milestones(
            prepared_shared, shared_input, router_logits
        )
        comm = get_moe_comm_method(MoECommType.ALLGATHER, runner.moe_config)
        _EXTRA_CTX.moe_comm_method = comm
        prepared = comm.prepare(hidden_states, logits, replace_allreduce=False, quant_type=layer.quant_type)
        weights, ids = layer._select_experts(
            hidden_states=prepared.hidden_states,
            router_logits=prepared.router_logits,
            enable_force_load_balance=_EXTRA_CTX.in_profile_run,
            input_ids=input_ids,
        )
        # IDs and probabilities retain their original route order. The routing
        # dispatcher supplies route -> sorted-row indices and per-expert counts.
        ids = ids.to(torch.int32).contiguous()
        fused_input = build_fused_experts_input(
            hidden_states=prepared.hidden_states,
            topk_weights=weights,
            topk_ids=ids,
            layer=layer,
            quant_type=layer.quant_type,
            expert_map=layer.ascend_expert_map,
            pertoken_scale=prepared.pertoken_scale,
            activation=layer.activation,
        )
        dispatched = comm.token_dispatcher.token_dispatch(
            token_dispatch_input=build_token_dispatch_input(fused_experts_input=fused_input)
        )
        mlp_input = build_mlp_compute_input(
            fused_experts_input=fused_input, token_dispatch_output=dispatched, moe_config=runner.moe_config
        )
        x, token_scale = _apply_moe_mlp_prefix(mlp_input, self.quant_method)
        prefix_done = maybe_record_event()
        # Shared work must finish BEFORE Fused MoE consumes its output/quantized input.
        # Waiting for the original (post-GMM2) combine milestone would cycle.
        milestones = RoutedMoEMilestones(
            shared_input_ready=shared_ready,
            router_output_ready=router_ready,
            shared_activation_overlap_start=prefix_done,
            routed_combine_start=prefix_done,
        )
        shared_options = {}
        if self.plan.shared_w2 is not None:
            shared_x, shared_token_scale = shared.prepare_down_for_fused_moe(milestones, submitted_gate_up=submitted)
            shared_out = None
            shared_options = dict(shared_x=shared_x, shared_token_scale=shared_token_scale)
        else:
            shared_out = shared.forward(prepared_shared, milestones, submitted_gate_up=submitted)
        return self.runtime.launch(
            self.plan,
            x,
            token_scale.reshape(8).to(torch.float32).contiguous(),
            weights.contiguous(),
            dispatched.combine_metadata.expanded_row_idx,
            shared_out,
            topk_ids=ids,
            **shared_options,
        )
