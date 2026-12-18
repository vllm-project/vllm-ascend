# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Automatically selected fixed-shape Fused MoE tail for TP16 W8A8 MoE.

The normal Ascend routing and GMM1 prefix produce the inputs. Fused MoE consumes the
local shared partial or computes its Down projection from quantized activations,
then returns the already reduced, complete MoE output. Plans initialize after
weight loading, before KV cache profiling, never inside forward or ACL graph capture.
"""

from __future__ import annotations

import importlib
import math
import struct
from functools import cache

import torch
import torch.distributed as dist
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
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
_HIDDEN = 6144
_ARENA_BYTES = 110592
_WORKSPACE_WORDS = 30976
_EXTENSION_MODULE = "vllm_ascend.moe_gmm_finalize_allreduce_C"


@cache
def _load_extension():
    """Keep one native module per worker without initializing an NPU at import."""
    try:
        return importlib.import_module(_EXTENSION_MODULE)
    except ModuleNotFoundError as exc:
        if exc.name != _EXTENSION_MODULE:
            raise
        raise ModuleNotFoundError(
            "The packaged fused MoE extension is unavailable. "
            "Rebuild and reinstall vllm-ascend with fused MoE native support.",
            name=_EXTENSION_MODULE,
        ) from exc


def _build_model_config(rank: int, routed_scale: float) -> tuple[int, ...]:
    """Return mutable device epoch, FP32 routed-scale bits and rank."""
    if type(rank) is not int or not 0 <= rank < _TP_SIZE:
        raise ValueError("Fused MoE rank must be an integer in [0, 16)")
    if not math.isfinite(routed_scale):
        raise ValueError("Fused MoE routed scale must be finite float32")
    try:
        scale_bits = struct.unpack("<I", struct.pack("<f", routed_scale))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("Fused MoE routed scale must be finite float32") from exc
    return 0, scale_bits, rank


def _validate_build():
    """Require the fixed B1/TopK8/K128/N6144/TP16 UB-butterfly implementation.

    ABI 2 uses a three-word config: device epoch, routed-scale bits and rank.
    It retains two receive banks, FP32 routing weights, optional shared Down,
    and capture-safe prepared launches.
    """
    extension = _load_extension()
    if getattr(extension, "fused_moe_abi", None) != 2 or any(
        not callable(getattr(extension, name, None)) for name in ("prepare", "launch", "launch_with_inputs")
    ):
        raise RuntimeError("Fused MoE ABI mismatch: rebuild and reinstall vllm-ascend native components")
    return extension


class _ModelRuntime:
    """Own the TP16 SHMEM heap for the worker lifetime, after feature admission."""

    def __init__(self, group, layer_count, extension, *, graph_enabled=False):
        if group.world_size != _TP_SIZE or not 0 <= group.rank_in_group < _TP_SIZE:
            raise ValueError("Fused MoE requires a TP16 group")
        if type(layer_count) is not int or layer_count < 1:
            raise ValueError("Fused MoE requires at least one layer")
        self.graph_enabled = graph_enabled
        self.rank = group.rank_in_group
        self.device = torch.device("npu", torch.npu.current_device())
        self.extension = extension
        self.shmem = importlib.import_module("shmem")
        if hasattr(self.shmem, "set_conf_store_tls"):
            self._check(self.shmem.set_conf_store_tls(False, ""), "set_conf_store_tls")
        uid = [bytes(self.shmem.aclshmem_get_unique_id()) if self.rank == 0 else None]
        dist.broadcast_object_list(uid, src=group.ranks[0], group=group.cpu_group)
        # Reserve before the framework sizes its cache. SHMEM requires 2-MiB
        # alignment, and allocations cannot grow the heap during serving.
        page_bytes = 2 << 20
        heap_bytes = max(128 << 20, layer_count * _ARENA_BYTES * 2 + (64 << 20))
        heap_bytes = (heap_bytes + page_bytes - 1) // page_bytes * page_bytes
        self._check(
            self.shmem.aclshmem_init_using_unique_id(self.rank, _TP_SIZE, heap_bytes, uid[0]),
            "aclshmem_init_using_unique_id",
        )
        if int(self.shmem.my_pe()) != self.rank or int(self.shmem.pe_count()) != _TP_SIZE:
            raise RuntimeError("Fused MoE requires a dedicated TP16 SHMEM group")
        self.ffts_config = int(self.shmem.get_ffts_config())
        if not self.ffts_config:
            raise RuntimeError("SHMEM returned an empty FFTS configuration")

    @staticmethod
    def _check(result, name):
        if result not in (None, 0):
            raise RuntimeError(f"{name} failed: {result}")

    def allocate(self, size):
        pointer = int(self.shmem.aclshmem_align(64, size))
        if not pointer:
            raise RuntimeError("Fused MoE symmetric allocation failed")
        construct = getattr(self.shmem, "construct_tensor_from_ptr", None)
        if construct is None:
            from shmem.construct_tensor import construct_tensor_from_ptr as construct
        return construct(pointer, (size,), torch.uint8, self.device)


class _ModelPlan:
    """Retain layer buffers and capture handles across serialized forwards."""

    def __init__(self, runtime, w2, scale, routed_scale, *, shared_down_weight=None, shared_down_scale=None):
        if (shared_down_weight is None) != (shared_down_scale is None):
            raise ValueError("Fused MoE shared down requires both weight and weight scale")
        self.runtime, self.w2, self.scale = runtime, w2, scale
        self.shared_down_weight, self.shared_down_scale = shared_down_weight, shared_down_scale
        values = _build_model_config(runtime.rank, routed_scale)
        self.arena = runtime.allocate(_ARENA_BYTES)
        self.arena.zero_()
        # The zero template and protocol flags are initialized once. The
        # framework synchronizes every rank's initialization before warmup.
        self.workspace = torch.zeros(_WORKSPACE_WORDS, dtype=torch.int64, device=runtime.device)
        self.output = torch.empty((1, _HIDDEN), dtype=torch.bfloat16, device=runtime.device)
        self.config = torch.tensor(values, dtype=torch.int64, device=runtime.device)
        self._epoch_view = self.config[:1]
        self.stream_id = None
        self._prepared = None
        self._prepared_stream = None
        self._captured_launches = []

    def _prepare(
        self,
        x,
        token_scale,
        weights,
        row_idx,
        shared,
        stream_id,
        *,
        topk_ids,
        shared_x=None,
        shared_token_scale=None,
    ):
        shared_args = {}
        if self.shared_down_weight is not None:
            shared_args = dict(
                shared_x=shared_x,
                shared_w2=self.shared_down_weight,
                shared_w2_scale=self.shared_down_scale,
                shared_token_scale=shared_token_scale,
            )
        return self.runtime.extension.prepare(
            x,
            self.w2,
            self.scale,
            token_scale,
            weights,
            row_idx,
            self.workspace,
            self.arena,
            shared,
            self.output,
            self.config,
            stream_id,
            self.runtime.ffts_config,
            topk_ids=topk_ids,
            **shared_args,
        )

    def _advance_epoch(self, stream):
        self._epoch_view.add_(1)
        # Exposing the raw stream drains torch_npu's host task queue without
        # waiting for device completion, so ACL cannot overtake the increment.
        _ = stream.npu_stream

    def launch(self, x, token_scale, weights, row_idx, shared, *, topk_ids, shared_x=None, shared_token_scale=None):
        """Submit one execution and return its persistent output buffer."""
        capturing = torch.npu.is_current_stream_capturing()
        if capturing and not self.runtime.graph_enabled:
            raise RuntimeError("Fused MoE graph capture was not enabled during initialization")
        stream = torch.npu.current_stream()
        stream_id = int(stream.npu_stream)
        if self.stream_id is not None and self.stream_id != stream_id:
            raise RuntimeError("Fused MoE plans require a single stream")
        if capturing and self._prepared is None:
            raise RuntimeError("Fused MoE graph capture requires eager warmup on the capture stream")
        shared_args = {}
        if self.shared_down_weight is not None:
            if shared is not None or shared_x is None or shared_token_scale is None:
                raise ValueError("Fused MoE shared down requires shared=None and both shared_x/shared_token_scale")
            shared_args = dict(shared_x=shared_x, shared_token_scale=shared_token_scale)
        elif shared_x is not None or shared_token_scale is not None:
            raise ValueError("Fused MoE shared down inputs require shared weights in ModelPlan")
        self.stream_id = stream_id
        extension = self.runtime.extension
        if capturing or self._prepared is None:
            prepared = self._prepare(
                x,
                token_scale,
                weights,
                row_idx,
                shared,
                stream_id,
                topk_ids=topk_ids,
                **shared_args,
            )
            if capturing:
                # Keep captured storage alive through later eager calls and
                # recaptures, which can replace their own input pointers.
                self._captured_launches.append(prepared)
            else:
                self._prepared = prepared
                self._prepared_stream = stream
            self._advance_epoch(stream)
            extension.launch(prepared)
        else:
            self._advance_epoch(stream)
            # Refresh pointers and owners for each forward's dynamic inputs.
            extension.launch_with_inputs(
                self._prepared,
                x,
                token_scale,
                weights,
                row_idx,
                shared,
                topk_ids=topk_ids,
                **shared_args,
            )
        return self.output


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
    if torch_npu.get_npu_format(w2) != 29:
        raise ValueError("Fused MoE requires post-load w2 FRACTAL_NZ (format 29)")
    if scale.dtype != torch.bfloat16 or tuple(scale.shape) != (256, 6144):
        raise ValueError("Fused MoE requires w2 scale BF16 [256,6144]")
    return scheme


def validate_shared_down(runner):
    """Check the actual shared schemes and post-load metadata before SHMEM."""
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
        if weight_format != 29:
            raise ValueError(f"Fused MoE shared {name} requires FRACTAL_NZ (format 29)")
        if scale.dtype != torch.bfloat16 or tuple(scale.shape) != (shape[1],) or not scale.is_contiguous():
            raise ValueError(f"Fused MoE shared {name} requires contiguous BF16 scale [{shape[1]}]")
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
    """Check model-wide contracts before loading libraries or allocating SHMEM."""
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
    if not get_current_hardware_profile().supports(HardwareCapability.GMM_FINALIZE_ALLREDUCE):
        return "the device does not support the fused GMM2/finalize/AllReduce ABI"
    for name in ("lora_config", "speculative_config"):
        if getattr(config, name, None) is not None:
            return f"{name} is enabled"
    model = config.model_config
    if model.dtype != torch.bfloat16:
        return "requires BF16 model activations"
    if getattr(model, "enable_sleep_mode", False):
        return "persistent SHMEM plans do not support sleep/wake"
    if not model.enforce_eager and config.compilation_config.cudagraph_mode not in (
        CUDAGraphMode.NONE,
        CUDAGraphMode.FULL_DECODE_ONLY,
    ):
        return "requires eager execution or FULL_DECODE_ONLY graphs"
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
    """Admit compatible layers at startup; the custom op selects B1 at runtime."""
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
            extension = _validate_build()
            shmem = importlib.import_module("shmem")
            for name in (
                "aclshmem_get_unique_id",
                "aclshmem_init_using_unique_id",
                "aclshmem_align",
                "my_pe",
                "pe_count",
                "get_ffts_config",
            ):
                if not callable(getattr(shmem, name, None)):
                    raise RuntimeError(f"SHMEM Python binding is missing {name}")
            construct = getattr(shmem, "construct_tensor_from_ptr", None)
            if construct is None:
                construct = getattr(importlib.import_module("shmem.construct_tensor"), "construct_tensor_from_ptr", None)
            if not callable(construct):
                raise RuntimeError("SHMEM Python binding is missing construct_tensor_from_ptr")
    except Exception as exc:
        error = str(exc)
    signature = {
        "layers": [r.layer_name for r in runners],
        "routed_scales": [r.routed_scaling_factor for r in runners],
        "shared_down": [item[2] if item is not None else None for item in shared_down],
    }
    # All TP ranks must select the same layers before anyone initializes SHMEM.
    # Auto-selection falls back collectively if any rank lacks a dependency.
    reports = [None] * group.world_size
    dist.all_gather_object(reports, (error, signature), group=group.cpu_group)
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
    # cross-node RDMA transport. Use the framework's shared-memory node check.
    if not all(in_the_same_node_as(group.cpu_group, 0)):
        if group.rank_in_group == 0:
            logger.info("Fused MoE auto-selection: using ordinary MoE (requires single-node TP16)")
        return
    graph_enabled = (
        not config.model_config.enforce_eager
        and config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    )
    # Once SHMEM initialization starts, failures must propagate. A local
    # fallback here could leave peers waiting inside the communication setup.
    runtime = _ModelRuntime(group, len(runners), extension, graph_enabled=graph_enabled)
    model._fused_moe_runtime = runtime
    plans = []
    for index, runner in enumerate(runners):
        layer = runner.routed_experts
        shared_weights = shared_down[index]
        shared_options = (
            dict(shared_down_weight=shared_weights[0], shared_down_scale=shared_weights[1])
            if shared_weights is not None
            else {}
        )
        plans.append(
            _ModelPlan(
                runtime,
                layer.w2_weight,
                layer.w2_weight_scale,
                runner.routed_scaling_factor,
                **shared_options,
            )
        )
    # Finish arena zeroing on EVERY rank before any peer can send into it.
    # This startup barrier is required by the double-bank inbox protocol.
    torch.npu.synchronize()
    dist.barrier(group=group.cpu_group)
    stream_owner = FusedMoEServingStream(plans)
    for runner, plan, scheme in zip(runners, plans, schemes):
        runner._fused_moe_allreduce = GmmFinalizeAllReduceAdapter(
            runner,
            plan,
            scheme,
            stream_owner=stream_owner,
        )
    logger.info(
        "Fused MoE ready: layers=%d B1/TopK8/K128/N6144/TP16 shared_down_layers=%d",
        len(runners),
        sum(item is not None for item in shared_down),
    )


class FusedMoEServingStream:
    """One owner for all layers: serialize eager stream migration once per model."""

    def __init__(self, plans):
        self.plans = plans
        self.stream_id = plans[0].stream_id

    def bind(self):
        # Full-graph warmup may move to a new stream; eager work after capture
        # may move back. vLLM serializes those forwards (DBO is unsupported).
        # Migration synchronizes once across ALL layers. Graph replays must
        # stay serialized on the framework's serving stream; this Python hook
        # is not called during replay. Same-stream forwards never synchronize.
        if torch.npu.is_current_stream_capturing():
            return
        stream_id = int(torch.npu.current_stream().npu_stream)
        if self.stream_id is not None and self.stream_id != stream_id:
            torch.npu.synchronize()
            for plan in self.plans:
                plan.stream_id = None
                plan._prepared = None
                plan._prepared_stream = None
                # Preserve _captured_launches, epoch, arena and workspace.
        self.stream_id = stream_id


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
    def __init__(self, runner, plan, quant_method, *, stream_owner):
        self.runner = runner
        self.plan = plan
        self.quant_method = quant_method
        self.stream_owner = stream_owner

    def forward(self, hidden_states, router_logits, shared_experts_input=None, input_ids=None):
        runner, layer = self.runner, self.runner.routed_experts
        shared = runner.ascend_shared_experts
        # This entry is opaque to Dynamo. Only metadata is inspected here;
        # the graph records routing, prefix, shared computation and Fused MoE itself.
        if tuple(hidden_states.shape) != (1, 6144) or hidden_states.dtype != torch.bfloat16:
            raise ValueError("Fused MoE forward requires BF16 [1,6144]")
        self.stream_owner.bind()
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
        if self.plan.shared_down_weight is not None:
            shared_x, shared_token_scale = shared.prepare_down_for_fused_moe(milestones, submitted_gate_up=submitted)
            shared_out = None
            shared_options = dict(shared_x=shared_x, shared_token_scale=shared_token_scale)
        else:
            shared_out = shared.forward(prepared_shared, milestones, submitted_gate_up=submitted)
        output = self.plan.launch(
            x,
            token_scale.reshape(8).to(torch.float32).contiguous(),
            weights.contiguous(),
            dispatched.combine_metadata.expanded_row_idx,
            shared_out,
            topk_ids=ids,
            **shared_options,
        )
        # ModelPlan owns a persistent output. Return a fresh 12 KiB tensor so
        # successive eager calls/graph instances cannot overwrite prior outputs.
        return output.clone()
