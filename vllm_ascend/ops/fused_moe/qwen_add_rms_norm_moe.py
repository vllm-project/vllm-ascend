# SPDX-License-Identifier: Apache-2.0
"""Automatic Qwen residual/norm/MoE fusion for dedicated prefill nodes.

Use the W4A8 loader's final NZ storage for FlashInfer and keep the original
GMM parameters and descriptors intact for fallback.
"""

import math
import weakref
from collections.abc import Callable
from functools import partial

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.quantization.quant_type import QuantType

MAX_TOKENS = 32768
NZ_K = 16
INT4_PER_INT32 = 8
NZ_PACKED_N = 64 // INT4_PER_INT32


def to_nd(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(tensor) != 2:
            tensor = torch_npu.npu_format_cast(tensor, 2)
    return tensor.detach().contiguous()


def configuration_reason(config) -> str | None:
    """Reject incompatible workers before importing FlashInfer or inspecting weights."""
    transfer = getattr(config, "kv_transfer_config", None)
    if transfer is None or not transfer.is_kv_producer or transfer.is_kv_consumer:
        return "not_prefill_node"
    text_config = getattr(config.model_config, "hf_text_config", None)
    if getattr(text_config, "model_type", None) != "qwen3_5_moe_text":
        return "model_type"
    parallel = config.parallel_config
    # DP and PCP can be folded into the MoE TP/EP group even when TP is one.
    if (
        parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.enable_expert_parallel
        or parallel.enable_eplb
        or parallel.use_sequence_parallel_moe
    ):
        return "parallel_collective_required"
    if config.lora_config is not None:
        return "lora"
    try:
        ascend = get_ascend_config()
    except RuntimeError:
        # Standalone weight conversion has no initialized worker policy.
        return "missing_worker_config"
    if ascend.enable_force_eplb or ascend.enable_fused_mc2 or parallel.enable_dbo:
        return "unsupported_execution_policy"
    if getattr(ascend.expert_offload_config, "enabled", False):
        return "expert_offload"
    return None


def is_local_moe(moe_config) -> bool:
    """The fused kernel has no dispatch, gather or reduction across ranks."""
    # Check the resolved layer topology too. ALLGATHER is also the default
    # route on one rank, so the communication method alone is insufficient.
    ep_group = getattr(moe_config, "ep_group", None)
    return (
        moe_config is not None
        and (ep_group is None or ep_group.world_size == 1)
        and moe_config.tp_size == moe_config.dp_size == moe_config.pcp_size == 1
        and moe_config.ep_size == moe_config.sp_size == 1
        and not moe_config.use_ep
        and moe_config.num_local_experts == moe_config.num_experts
        and moe_config.tp_group.world_size == moe_config.dp_group.world_size == 1
    )


def qwen_moe_capture(
    attention: torch.Tensor, residual: torch.Tensor, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve the path in eager or capture. Graph replay skips Python checks."""
    decoder = get_forward_context().no_compile_layers[layer_name]
    adapter = decoder._qwen_moe_adapter
    if adapter.can_run(attention, residual):
        return adapter(attention, residual)
    normalized, residual_out = adapter.original_norm(attention, residual)
    return adapter.original_mlp(normalized), residual_out


def qwen_moe_capture_fake(
    attention: torch.Tensor, residual: torch.Tensor, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    # Both paths return fresh tensors with the same shape/dtype as attention.
    return torch.empty_like(attention), torch.empty_like(attention)


direct_register_custom_op(
    op_name="ascend_qwen_moe_capture",
    op_func=qwen_moe_capture,
    fake_impl=qwen_moe_capture_fake,
    dispatch_key="PrivateUse1",
)


def load_backend() -> Callable:
    # Only eligible workers need the optional 910C binary.
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    if get_ascend_device_type() != AscendDeviceType.A3:
        raise ValueError("unsupported_soc")
    from flashinfer.fused_moe import add_rms_norm_moe
    from flashinfer.runtime import Backend, GraphCapability, current_hardware, get_global_registry

    try:
        soc = current_hardware().soc_model
        kernel_ids = [
            desc.kernel_id
            for desc in get_global_registry().descriptors("fused_moe.add_rms_norm_moe")
            if desc.backend == Backend.ASCENDC
            and desc.target_soc == soc
            and desc.graph_capability == GraphCapability.CAPTURE_SAFE
            and not desc.graph_param_updates
        ]
    except (AttributeError, KeyError) as exc:
        raise ValueError("Missing FlashInfer kernel metadata") from exc
    if len(kernel_ids) != 1:
        raise ValueError(f"Expected one capture-safe AddRmsNormMoe kernel for {soc}, found {len(kernel_ids)}")
    # Pin the checked implementation so capture cannot select a different one.
    return partial(add_rms_norm_moe, kernel_id=kernel_ids[0])


def alias_nz_storage(weight: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Share the bytes, keeping the NZ descriptor intact for GMM fallback.

    The ND descriptor does not own the allocation. ExpertCarriers keeps it alive.
    """
    import torch_npu

    core = torch_npu._C
    names = ("_construct_storage_from_data_pointer", "_construct_NPU_Tensor_From_Storage_And_Metadata")
    if any(not callable(getattr(core, name, None)) for name in names):
        raise ValueError("raw_storage_alias_api_unavailable")
    expected_bytes = math.prod(shape) * weight.element_size()
    if (
        weight.dtype != torch.int32
        or weight.device.type != "npu"
        or not weight.is_contiguous()
        or weight.storage_offset() != 0
        or weight.untyped_storage().nbytes() != expected_bytes
        or torch_npu.get_npu_format(weight) != 29
    ):
        raise ValueError("nz_storage_geometry")
    strides = tuple(math.prod(shape[index + 1 :]) for index in range(len(shape)))
    storage = core._construct_storage_from_data_pointer(weight.data_ptr(), weight.device, expected_bytes)
    if storage._cdata == weight.untyped_storage()._cdata:
        raise ValueError("raw_alias_requires_independent_storage_descriptor")
    alias = core._construct_NPU_Tensor_From_Storage_And_Metadata(
        {"size": shape, "stride": strides, "dtype": torch.int32, "storage_offset": 0, "npu_format": 2}, storage
    )
    if (
        alias.data_ptr() != weight.data_ptr()
        or alias.untyped_storage().nbytes() != expected_bytes
        or alias.dtype != torch.int32
        or alias.device != weight.device
        or alias.storage_offset() != 0
        or tuple(alias.shape) != shape
        or not alias.is_contiguous()
        or torch_npu.get_npu_format(alias) != 2
        or torch_npu.get_npu_format(weight) != 29
    ):
        raise ValueError("nz_storage_alias_not_supported")
    return alias


def nz_shape(experts: int, k: int, packed_n: int) -> tuple[int, ...]:
    """Map the W4A8 loader's packed INT32 shape to physical NZ tiles."""
    if k % NZ_K or packed_n % NZ_PACKED_N:
        raise ValueError("weight_alignment")
    return experts, packed_n // NZ_PACKED_N, k // NZ_K, NZ_K, NZ_PACKED_N


class ExpertCarriers:
    """Keep both allocations alive even when a parameter's storage is replaced."""

    def __init__(self, layer):
        self._weights = [(weakref.ref(w), w.detach()) for w in (layer.w13_weight, layer.w2_weight)]
        self.w13, self.w2 = (alias_nz_storage(owner, nz_shape(*owner.shape)) for _, owner in self._weights)

    def is_current(self) -> bool:
        for reference, owner in self._weights:
            source = reference()
            if (
                source is None
                or source.data_ptr() != owner.data_ptr()
                or source.storage_offset() != 0
                or source.dtype != owner.dtype
                or source.shape != owner.shape
            ):
                return False
        return True


def layer_reason(decoder) -> str | None:
    mlp = decoder.mlp
    # Hooks would observe the combined output at the norm boundary.
    if any(
        getattr(module, "_forward_hooks", None) or getattr(module, "_forward_pre_hooks", None)
        for module in (decoder.post_attention_layernorm, mlp)
    ):
        return "forward_hooks"
    runner = getattr(mlp, "experts", None)
    routed = getattr(runner, "routed_experts", None)
    if runner is None or routed is None or routed.quant_type != QuantType.W4A8:
        return "quant_scheme"
    if getattr(decoder, "use_attn_reduce_scatter_for_moe", False) or mlp.is_sequence_parallel:
        return "sequence_parallel"
    if mlp.tp_size != 1 or mlp.ep_size != 1 or not is_local_moe(runner.moe_config):
        return "parallel_collective_required"
    router = runner.router
    unsupported = ("e_score_correction_bias", "custom_routing_function", "tid2eid", "bias_vl", "_expert_pool_binding")
    if (
        router.scoring_func != "softmax"
        or not router.renormalize
        or getattr(router, "use_grouped_topk", False)
        or router.top_k not in (8, 10)
        or getattr(router, "num_expert_group", None) not in (None, 1)
        or getattr(router, "topk_group", None) not in (None, 1)
        or getattr(router, "routed_scaling_factor", 1.0) != 1.0
        or any(getattr(router, field, None) is not None for field in unsupported)
    ):
        return "router_semantics"
    if (
        runner.routed_scaling_factor != 1.0
        or runner.routed_input_transform is not None
        or runner.routed_output_transform is not None
        or routed.apply_router_weight_on_input
        or getattr(routed, "global_redundant_expert_num", 0)
        or getattr(routed, "_static_logical_to_local_slot", None) is not None
        or mlp.enable_eplb
        or mlp.is_fused_shared_expert_enabled
    ):
        return "moe_semantics"
    shared = mlp.shared_expert
    if shared is None:
        return "shared_layout"
    activation = getattr(routed.activation, "value", routed.activation)
    if (
        activation != "silu"
        or getattr(runner.moe_config, "swiglu_limit", 0.0)
        or getattr(runner.moe_config, "swiglu_alpha", None) not in (None, 1.0)
        or getattr(runner.moe_config, "swiglu_beta", None) not in (None, 0.0)
        or type(shared.act_fn).__name__ not in ("SiluAndMul", "AscendSiluAndMul")
    ):
        return "activation"
    return None


class QwenMoEAdapter(torch.nn.Module):
    """Non-persistent buffers and fixed backend; original modules stay intact."""

    def __init__(self, decoder, backend: Callable):
        super().__init__()
        self.backend = backend
        norm = decoder.post_attention_layernorm
        mlp = decoder.mlp
        routed = mlp.experts.routed_experts
        shared = mlp.shared_expert
        self.top_k = mlp.experts.router.top_k
        self.epsilon = norm.variance_epsilon
        h, e, i = norm.weight.numel(), mlp.gate.weight.shape[0], shared.down_proj.weight.shape[1]
        if h not in (2048, 4096) or i not in (512, 1024) or e not in (256, 512):
            raise ValueError("unsupported_shape")
        # Include FP32 subnormals, down to the smallest positive value.
        if not 2.0**-149 <= self.epsilon <= torch.finfo(torch.float32).max:
            raise ValueError("epsilon")
        for linear in (mlp.gate, shared.gate_up_proj, shared.down_proj, mlp.shared_expert_gate):
            if getattr(linear, "bias", None) is not None:
                raise ValueError("linear_bias")

        self.hidden_size = h
        self.carriers = ExpertCarriers(routed)
        # Preserve Gemma's BF16 addition. Keep the arguments in FlashInfer order.
        gamma = 1.0 + norm.weight.detach()
        params = (
            (gamma, (h,), torch.bfloat16),
            (mlp.gate.weight, (e, h), torch.bfloat16),
            (self.carriers.w13, nz_shape(e, h, 2 * i // INT4_PER_INT32), torch.int32),
            (routed.w13_weight_scale, (e, 2 * i), torch.int64),
            (routed.w13_scale_bias, (e, 2 * i), torch.float32),
            (self.carriers.w2, nz_shape(e, i, h // INT4_PER_INT32), torch.int32),
            (routed.w2_weight_scale.squeeze(1), (e, h), torch.int64),
            (routed.w2_scale_bias, (e, h), torch.float32),
            (shared.gate_up_proj.weight, (2 * i, h), torch.bfloat16),
            (shared.down_proj.weight, (h, i), torch.bfloat16),
            (mlp.shared_expert_gate.weight, (1, h), torch.bfloat16),
        )
        for index, (tensor, shape, dtype) in enumerate(params):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != gamma.device:
                raise ValueError(f"parameter_{index}_shape_dtype_device")
            # A format cast would invalidate the shared W4 views.
            is_alias = tensor is self.carriers.w13 or tensor is self.carriers.w2
            value = tensor.detach() if is_alias else to_nd(tensor)
            self.register_buffer(f"arg_{index}", value, persistent=False)

    def can_run(self, attention: torch.Tensor, residual: torch.Tensor) -> bool:
        if not self.carriers.is_current():
            reason = "weight_storage_changed"
        elif not (
            attention.ndim == 2
            and attention.shape == residual.shape
            and attention.shape[1] == self.hidden_size
            and 1 <= attention.shape[0] <= MAX_TOKENS
            and attention.dtype == residual.dtype == torch.bfloat16
            and attention.device == residual.device == self.arg_0.device
            and attention.is_contiguous()
            and residual.is_contiguous()
        ):
            reason = "call_layout"
        elif attention.device.type == "npu":
            import torch_npu

            if torch_npu.get_npu_format(attention) == torch_npu.get_npu_format(residual) == 2:
                return True
            reason = "call_storage_format"
        else:
            return True
        logger.info_once("Qwen fused MoE call uses original path: %s", reason)
        return False

    def run(self, attention: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            # GemmaRMSNorm returns a single tensor without a residual.
            return self.original_mlp(self.original_norm(attention))
        return torch.ops.vllm.ascend_qwen_moe_capture(attention, residual, self.layer_name)

    def forward(self, attention: torch.Tensor, residual: torch.Tensor):
        # No exception fallback here: errors may be asynchronous after launch.
        return self.backend(
            attention,
            residual,
            *(getattr(self, f"arg_{i}") for i in range(11)),
            top_k=self.top_k,
            epsilon=self.epsilon,
            # FlashInfer requires explicit outputs owned by the graph pool during capture.
            out=(torch.empty_like(attention), torch.empty_like(attention)),
        )


def _passthrough_mlp(hidden_states: torch.Tensor) -> torch.Tensor:
    return hidden_states


def bind_qwen_moe_adapter(decoder, adapter: QwenMoEAdapter) -> None:
    """Fuse at the norm call and bypass the following MLP on this layer only."""
    adapter.original_norm = decoder.post_attention_layernorm.forward
    adapter.original_mlp = decoder.mlp.forward
    decoder._qwen_moe_adapter = adapter
    decoder.post_attention_layernorm.forward = adapter.run
    decoder.mlp.forward = _passthrough_mlp


def initialize_qwen_moe_adapters(model, config) -> None:
    """Prepare only target-model decoder layers, before memory profiling."""
    reason = configuration_reason(config)
    if reason is not None:
        if reason == "parallel_collective_required":
            logger.info("Qwen fused MoE skipped for parallel execution")
        return
    from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer

    context = config.compilation_config.static_forward_context
    backend = None
    backend_checked = False
    for name, decoder in list(model.named_modules()):
        if not isinstance(decoder, Qwen3_5DecoderLayer) or not hasattr(decoder.mlp, "experts"):
            continue
        if decoder.layer_idx >= config.model_config.hf_text_config.num_hidden_layers:
            continue
        layer_name = f"{name}._qwen_moe_boundary"
        if layer_name in context:
            # The model hook also runs on reload. Restore the original callables
            # before rebuilding derived weights or falling back for this layer.
            previous = getattr(decoder, "_qwen_moe_adapter", None)
            if context[layer_name] is not decoder or previous is None:
                continue
            decoder.post_attention_layernorm.forward = previous.original_norm
            decoder.mlp.forward = previous.original_mlp
            del decoder._qwen_moe_adapter
            del context[layer_name]
        try:
            if reason := layer_reason(decoder):
                raise ValueError(reason)
            # Resolve once per load. On failure still undo old bindings on later layers.
            if not backend_checked:
                backend_checked = True
                backend = load_backend()
            if backend is None:
                continue
            adapter = QwenMoEAdapter(decoder, backend)
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError) as exc:
            logger.info("Qwen fused MoE fallback for %s: %s", name, exc)
            continue
        adapter.layer_name = layer_name
        bind_qwen_moe_adapter(decoder, adapter)
        context[layer_name] = decoder
        logger.info("Qwen fused MoE prepared for %s (top_k=%d, CAPTURE_SAFE)", name, adapter.top_k)
