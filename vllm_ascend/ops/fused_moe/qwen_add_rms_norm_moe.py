# SPDX-License-Identifier: Apache-2.0
"""Optional Qwen residual/norm/MoE adapter for dedicated prefill nodes.

Fingerprint physical bytes while weights are logical ND; after normal NZ
conversion expose verified, non-owning ND descriptors over the same allocation.
The original GMM descriptors and parameters remain intact for fallback.
"""

import hashlib
import inspect
import math
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend import envs
from vllm_ascend.ascend_config import get_ascend_config, is_qwen_moe_prefill_node
from vllm_ascend.quantization.quant_type import QuantType

MAX_TOKENS = 32768
NZ_K = 16
NZ_N = 64
INT4_PER_BYTE = 2
INT4_OFFSET = 8
QWEN_A3_KERNEL = "ascendc/fused_moe/add_rms_norm_moe/catlass/op_package/Ascend910C"


def to_nd(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type == "npu":
        import torch_npu

        if torch_npu.get_npu_format(tensor) != 2:
            tensor = torch_npu.npu_format_cast(tensor, 2)
    return tensor.detach().contiguous()


def norm_gamma(norm) -> torch.Tensor:
    return to_nd(1.0 + norm.weight.detach())


class UnsupportedQwenMoE(ValueError):
    """An unsupported input detected before submitting the fused operator."""


def configuration_reason(config) -> str | None:
    """Static P-only policy, followed by the supported execution constraints."""
    if not is_qwen_moe_prefill_node(config):
        return "not_prefill_node"
    parallel = config.parallel_config
    for name in (
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "prefill_context_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel, name, 1) != 1:
            return "parallel_collective_required"
    if parallel.enable_expert_parallel or parallel.enable_eplb or parallel.use_sequence_parallel_moe:
        return "parallel_collective_required"
    if config.model_config.hf_text_config.model_type != "qwen3_5_moe_text":
        return "model_type"
    if config.lora_config is not None:
        return "lora"
    return None


def qwen_moe_eager(
    attention: torch.Tensor,
    residual: torch.Tensor | None,
    layer_name: str,
    output: torch.Tensor,
    residual_out: torch.Tensor,
) -> None:
    """Write into graph-owned buffers across the PIECEWISE split."""
    if attention.device.type == "npu" and torch.npu.is_current_stream_capturing():
        raise UnsupportedQwenMoE("Qwen MoE must execute outside capture; use PIECEWISE with the MoE split op")
    decoder = get_forward_context().no_compile_layers[layer_name]
    adapter = decoder._qwen_moe_adapter
    if adapter.can_run(attention, residual):
        if adapter.supports_out:
            adapter(attention, residual, out=(output, residual_out))
            return
        y, r = adapter(attention, residual)
    else:
        normalized, r = adapter.original_norm(attention, residual)
        y = adapter.original_mlp(normalized)
    output.copy_(y)
    residual_out.copy_(r)


def qwen_moe_eager_fake(
    attention: torch.Tensor,
    residual: torch.Tensor | None,
    layer_name: str,
    output: torch.Tensor,
    residual_out: torch.Tensor,
) -> None:
    pass


def qwen_moe_capture(
    attention: torch.Tensor, residual: torch.Tensor | None, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve the fixed layer path during eager execution or graph capture.

    Replay runs the recorded device work, not these Python eligibility checks.
    Weights, backend and routing policy must remain fixed for the graph lifetime.
    """
    decoder = get_forward_context().no_compile_layers[layer_name]
    adapter = decoder._qwen_moe_adapter
    if attention.device.type == "npu" and torch.npu.is_current_stream_capturing() and not adapter.graph_capture_safe:
        raise UnsupportedQwenMoE("Qwen MoE backend does not declare CAPTURE_SAFE")
    if adapter.can_run(attention, residual):
        # The A3 public API requires explicit output buffers during capture.
        # The graph pool owns both allocations for the lifetime of this piece.
        outputs = (torch.empty_like(attention), torch.empty_like(attention))
        return adapter(attention, residual, out=outputs)
    normalized, residual_out = adapter.original_norm(attention, residual)
    return adapter.original_mlp(normalized), residual_out


def qwen_moe_capture_fake(
    attention: torch.Tensor, residual: torch.Tensor | None, layer_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
    # Both paths return fresh tensors with the same shape/dtype as attention.
    return torch.empty_like(attention), torch.empty_like(attention)


direct_register_custom_op(
    op_name="ascend_qwen_moe_eager",
    op_func=qwen_moe_eager,
    fake_impl=qwen_moe_eager_fake,
    mutates_args=["output", "residual_out"],
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="ascend_qwen_moe_capture",
    op_func=qwen_moe_capture,
    fake_impl=qwen_moe_capture_fake,
    dispatch_key="PrivateUse1",
)


def load_backend() -> Callable:
    # Import only in the worker, with the optional feature enabled. The binary
    # is specific to 910C; hardware identity is part of this external ABI.
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType

    if get_ascend_device_type() != AscendDeviceType.A3:
        raise UnsupportedQwenMoE("unsupported_soc")
    if envs.TASK_QUEUE_ENABLE != "0":
        raise UnsupportedQwenMoE("task_queue_requires_zero")
    from flashinfer.fused_moe import add_rms_norm_moe

    try:
        from flashinfer.runtime import GraphCapability, get_global_registry

        capability, updates = get_global_registry().graph_requirements(QWEN_A3_KERNEL)
    except (ImportError, AttributeError, KeyError):
        # Older packages still work through the eager splitting boundary.
        return add_rms_norm_moe
    if capability == GraphCapability.CAPTURE_SAFE and not updates:
        # Pin the implementation whose declaration we checked. An unrelated
        # dispatch override must not select a non-capturable backend later.
        backend = partial(add_rms_norm_moe, kernel_id=QWEN_A3_KERNEL)
        backend.graph_capture_safe = True
        return backend
    return add_rms_norm_moe


def pack_nz(packed: torch.Tensor) -> torch.Tensor:
    """Logical [E,K,N/2] packed INT4 bytes -> ND INT32 physical NZ."""
    if packed.dtype != torch.int8 or packed.ndim != 3:
        raise UnsupportedQwenMoE("weight_layout")
    experts, k, half_n = packed.shape
    n = INT4_PER_BYTE * half_n
    if k % NZ_K or n % NZ_N:
        raise UnsupportedQwenMoE("weight_alignment")
    return (
        packed.reshape(experts, k // NZ_K, NZ_K, n // NZ_N, NZ_N // INT4_PER_BYTE)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
        .view(torch.int32)
    )


def validate_assist(
    packed: torch.Tensor, scale: torch.Tensor, assist: torch.Tensor, *, fingerprint: bool = False
) -> tuple[str, ...]:
    """Load-time CPU validation, one expert at a time to bound temporary memory."""
    experts, _, half_n = packed.shape
    n = INT4_PER_BYTE * half_n
    if scale.dtype != torch.int64 or assist.dtype != torch.float32:
        raise UnsupportedQwenMoE("scale_dtype")
    if scale.numel() != experts * n or assist.numel() != experts * n:
        raise UnsupportedQwenMoE("scale_shape")
    bits = scale.detach().reshape(experts, n).cpu()
    actual = assist.detach().reshape(experts, n).cpu()
    if torch.any(bits >> 32):
        raise UnsupportedQwenMoE("scale_bits")
    scales = bits.to(torch.int32).view(torch.float32)
    if not torch.isfinite(scales).all() or not torch.all(scales > 0):
        raise UnsupportedQwenMoE("scale_values")
    digests = []
    for expert in range(experts):
        cpu_bytes = packed[expert].detach().cpu()
        raw = cpu_bytes.to(torch.int32)
        low, high = raw & 15, (raw >> 4) & 15
        low = torch.where(low >= INT4_OFFSET, low - 16, low)
        high = torch.where(high >= INT4_OFFSET, high - 16, high)
        sums = torch.stack((low.sum(0), high.sum(0)), dim=-1).reshape(n).float()
        expected = INT4_OFFSET * sums * scales[expert]
        if not torch.allclose(actual[expert], expected, rtol=1e-4, atol=1e-5):
            raise UnsupportedQwenMoE("assist_semantics")
        if fingerprint:
            physical = pack_nz(cpu_bytes.unsqueeze(0))
            digests.append(byte_digest(physical))
    return tuple(digests)


def byte_digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@dataclass(frozen=True)
class WeightLayout:
    shape: tuple[int, ...]
    digests: tuple[str, ...]


def capture_expert_layouts(layer) -> dict[str, WeightLayout]:
    layouts = {}
    for stem, weight, scale, assist in (
        ("w13", layer.w13_weight, layer.w13_weight_scale, layer.w13_scale_bias),
        ("w2", layer.w2_weight, layer.w2_weight_scale, layer.w2_scale_bias),
    ):
        experts, k, half_n = weight.shape
        shape = (experts, 2 * half_n // NZ_N, k // NZ_K, NZ_K, NZ_N // 8)
        layouts[stem] = WeightLayout(shape, validate_assist(weight, scale, assist, fingerprint=True))
    return layouts


def raw_view_api():
    import torch_npu

    core = torch_npu._C
    names = ("_construct_storage_from_data_pointer", "_construct_NPU_Tensor_From_Storage_And_Metadata")
    if any(not callable(getattr(core, name, None)) for name in names):
        raise UnsupportedQwenMoE("raw_storage_alias_api_unavailable")
    return core


def alias_nz_storage(weight: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """Independent ND storage descriptor, same bytes, no allocator ownership.

    Never set_ or format_cast the original NZ storage descriptor: TorchNPU
    stores that metadata on StorageImpl, so doing so could corrupt fallback.
    Callers must retain an owning Tensor for the entire alias lifetime.
    """
    import torch_npu

    core = raw_view_api()
    expected_bytes = math.prod(shape) * torch.empty((), dtype=torch.int32).element_size()
    if (
        weight.dtype != torch.int32
        or weight.device.type != "npu"
        or weight.storage_offset() != 0
        or weight.untyped_storage().nbytes() != expected_bytes
        or torch_npu.get_npu_format(weight) != 29
    ):
        raise UnsupportedQwenMoE("nz_storage_geometry")
    strides = tuple(math.prod(shape[index + 1 :]) for index in range(len(shape)))
    storage = core._construct_storage_from_data_pointer(weight.data_ptr(), weight.device, expected_bytes)
    if storage._cdata == weight.untyped_storage()._cdata:
        raise UnsupportedQwenMoE("raw_alias_requires_independent_storage_descriptor")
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
        raise UnsupportedQwenMoE("nz_storage_alias_not_supported")
    return alias


class ExpertCarriers(torch.nn.Module):
    def __init__(self, layer, layouts: dict[str, WeightLayout]):
        super().__init__()
        # Raw aliases have no deleter. Detached owners retain the allocator's
        # original allocations even if the parameter's .data is replaced.
        self._owners = (layer.w13_weight.detach(), layer.w2_weight.detach())
        self._sources = (weakref.ref(layer.w13_weight), weakref.ref(layer.w2_weight))
        for stem, owner in zip(("w13", "w2"), self._owners):
            layout = layouts[stem]
            alias = alias_nz_storage(owner, layout.shape)
            if len(layout.digests) != layout.shape[0]:
                raise UnsupportedQwenMoE("nz_fingerprint_shape")
            # Check ALL experts, bounded CPU staging. No second device copy.
            for expert, expected in enumerate(layout.digests):
                if byte_digest(alias[expert]) != expected:
                    raise UnsupportedQwenMoE("nz_physical_bytes_mismatch")
            self.register_buffer(stem, alias, persistent=False)

    def is_current(self) -> bool:
        for reference, owner in zip(self._sources, self._owners):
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


def prepare_expert_carriers(layer, config) -> None:
    """Called after logical weight processing, BEFORE the existing NZ cast."""
    if config is None or not is_qwen_moe_prefill_node(config):
        return
    try:
        mode = get_ascend_config().ascend_fusion_config.qwen_add_rms_norm_moe
    except RuntimeError:
        # Standalone weight conversion can run without a worker configuration.
        # No initialized configuration means this optional path was not enabled.
        return
    if mode == "off" or configuration_reason(config) is not None:
        return
    try:
        load_backend()
        raw_view_api()
        # Do not allocate for a sharded/draft shape that cannot use this ABI.
        e, h, half_gu = layer.w13_weight.shape
        i = half_gu
        if h not in (2048, 4096) or i not in (512, 1024) or e not in (256, 512):
            raise UnsupportedQwenMoE("unsupported_shape")
        if tuple(layer.w2_weight.shape) != (e, i, h // INT4_PER_BYTE):
            raise UnsupportedQwenMoE("weight_shape")
        # Host metadata only. Actual aliases are bound AFTER original GMM NZ
        # conversion, so that they point at the exact fallback allocations.
        layer._qwen_moe_layouts = capture_expert_layouts(layer)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        # No fused device work has been submitted. Keep normal loading intact;
        # required-mode errors are raised later only for target decoder layers.
        layer._qwen_moe_prepare_error = str(exc)


def finalize_expert_carriers(layer) -> None:
    layouts = getattr(layer, "_qwen_moe_layouts", None)
    if layouts is None:
        return
    try:
        layer._qwen_moe_carriers = ExpertCarriers(layer, layouts)
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError) as exc:
        layer._qwen_moe_prepare_error = str(exc)
        # No persistent duplicate is retained; original GMM stays usable.
    finally:
        del layer._qwen_moe_layouts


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
    if routed is None or routed.quant_type != QuantType.W4A8:
        return "quant_scheme"
    if getattr(decoder, "use_attn_reduce_scatter_for_moe", False) or mlp.is_sequence_parallel:
        return "sequence_parallel"
    if not hasattr(routed, "_qwen_moe_carriers"):
        return "weight_layout: " + getattr(routed, "_qwen_moe_prepare_error", "carriers not prepared")
    router = runner.router
    if (
        router.scoring_func != "softmax"
        or not router.renormalize
        or getattr(router, "use_grouped_topk", False)
        or router.top_k not in (8, 10)
        or getattr(router, "e_score_correction_bias", None) is not None
        or getattr(router, "num_expert_group", None) not in (None, 1)
        or getattr(router, "topk_group", None) not in (None, 1)
        or getattr(router, "custom_routing_function", None) is not None
        or getattr(router, "routed_scaling_factor", 1.0) != 1.0
        or getattr(router, "tid2eid", None) is not None
        or getattr(router, "bias_vl", None) is not None
        or getattr(router, "_expert_pool_binding", None) is not None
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
    if activation != "silu" or getattr(runner.moe_config, "swiglu_limit", 0.0):
        return "activation"
    if getattr(runner.moe_config, "swiglu_alpha", None) not in (None, 1.0):
        return "activation"
    if getattr(runner.moe_config, "swiglu_beta", None) not in (None, 0.0):
        return "activation"
    if shared.act_fn.__class__.__name__ not in ("SiluAndMul", "AscendSiluAndMul"):
        return "activation"
    return None


class QwenMoEAdapter(torch.nn.Module):
    """Non-persistent buffers and fixed backend; original modules stay intact."""

    def __init__(self, decoder, mode: str, backend: Callable):
        super().__init__()
        self.mode = mode
        self.backend = backend
        try:
            self.supports_out = "out" in inspect.signature(backend).parameters
        except (TypeError, ValueError):
            self.supports_out = False
        self.graph_capture_safe = getattr(backend, "graph_capture_safe", False) is True
        self._fallback_reasons: set[str] = set()
        mlp = decoder.mlp
        routed = mlp.experts.routed_experts
        carriers = routed._qwen_moe_carriers
        self._carrier_storage = carriers
        shared = mlp.shared_expert
        self.top_k = mlp.experts.router.top_k
        self.epsilon = decoder.post_attention_layernorm.variance_epsilon
        # Match the original Gemma norm's BF16 addition, not an FP32 rewrite.
        gamma = norm_gamma(decoder.post_attention_layernorm)
        tensors = (
            gamma,
            mlp.gate.weight,
            carriers.w13,
            routed.w13_weight_scale,
            routed.w13_scale_bias,
            carriers.w2,
            routed.w2_weight_scale.squeeze(1),
            routed.w2_scale_bias,
            shared.gate_up_proj.weight,
            shared.down_proj.weight,
            mlp.shared_expert_gate.weight,
        )
        h = gamma.numel()
        e = mlp.gate.weight.shape[0]
        i = shared.down_proj.weight.shape[1]
        shapes = (
            (h,),
            (e, h),
            (e, 2 * i // NZ_N, h // NZ_K, NZ_K, NZ_N // 8),
            (e, 2 * i),
            (e, 2 * i),
            (e, h // NZ_N, i // NZ_K, NZ_K, NZ_N // 8),
            (e, h),
            (e, h),
            (2 * i, h),
            (h, i),
            (1, h),
        )
        dtypes = (
            torch.bfloat16,
            torch.bfloat16,
            torch.int32,
            torch.int64,
            torch.float32,
            torch.int32,
            torch.int64,
            torch.float32,
            torch.bfloat16,
            torch.bfloat16,
            torch.bfloat16,
        )
        if h not in (2048, 4096) or i not in (512, 1024) or e not in (256, 512):
            raise UnsupportedQwenMoE("unsupported_shape")
        if not math.isfinite(self.epsilon) or not 1.401298464324817e-45 <= self.epsilon <= 3.4028234663852886e38:
            raise UnsupportedQwenMoE("epsilon")
        for index, (tensor, shape, dtype) in enumerate(zip(tensors, shapes, dtypes)):
            if tuple(tensor.shape) != shape or tensor.dtype != dtype or tensor.device != gamma.device:
                raise UnsupportedQwenMoE(f"parameter_{index}_shape_dtype_device")
            # Never format_cast the raw W4 aliases; that could allocate a copy
            # or discard their independent descriptor. They were verified ND.
            value = tensor.detach() if index in (2, 5) else to_nd(tensor)
            self.register_buffer(f"arg_{index}", value, persistent=False)
        for linear in (mlp.gate, shared.gate_up_proj, shared.down_proj, mlp.shared_expert_gate):
            if getattr(linear, "bias", None) is not None:
                raise UnsupportedQwenMoE("linear_bias")
        self.hidden_size = h

    def can_run(self, attention: torch.Tensor, residual: torch.Tensor | None) -> bool:
        if not self._carrier_storage.is_current():
            reason = "weight_storage_changed"
        elif residual is None:
            reason = "missing_residual"
        elif (
            attention.ndim != 2
            or attention.shape != residual.shape
            or attention.shape[1] != self.hidden_size
            or not 1 <= attention.shape[0] <= MAX_TOKENS
            or attention.dtype != torch.bfloat16
            or residual.dtype != torch.bfloat16
            or attention.device != self.arg_0.device
            or residual.device != attention.device
            or not attention.is_contiguous()
            or not residual.is_contiguous()
        ):
            reason = "call_layout"
        else:
            # The existing profile/dummy path can request forced balanced routing.
            from vllm_ascend.ascend_forward_context import _EXTRA_CTX, get_mrv2_in_profile_run

            reason = "diagnostic_routing" if _EXTRA_CTX.in_profile_run or get_mrv2_in_profile_run() else None
            if reason is None and attention.device.type == "npu":
                import torch_npu

                if torch_npu.get_npu_format(attention) != 2 or torch_npu.get_npu_format(residual) != 2:
                    reason = "call_storage_format"
        if reason is not None and self.mode == "required":
            # Memory profiling may intentionally use diagnostic routing. It must
            # retain its original semantics, even under required mode.
            if reason != "diagnostic_routing":
                raise UnsupportedQwenMoE(reason)
        if reason is not None and reason not in self._fallback_reasons:
            self._fallback_reasons.add(reason)
            logger.info("Qwen fused MoE call uses original path: %s", reason)
        return reason is None

    def run(self, attention: torch.Tensor, residual: torch.Tensor | None):
        # Both ops are opaque to Dynamo. Only the legacy op splits PIECEWISE;
        # the capture-safe op records the selected device path in the graph.
        if self.graph_capture_safe:
            return torch.ops.vllm.ascend_qwen_moe_capture(attention, residual, self.layer_name)
        # Allocate in the preceding graph so the next graph replays with
        # the same two addresses even if eager allocations change order.
        output = torch.empty_like(attention)
        residual_out = torch.empty_like(attention)
        torch.ops.vllm.ascend_qwen_moe_eager(attention, residual, self.layer_name, output, residual_out)
        return output, residual_out

    def forward(self, attention: torch.Tensor, residual: torch.Tensor, *, out=None):
        # No exception fallback here: errors may be asynchronous after launch.
        return self.backend(
            attention,
            residual,
            *(getattr(self, f"arg_{i}") for i in range(11)),
            top_k=self.top_k,
            epsilon=self.epsilon,
            **({"out": out} if out is not None else {}),
        )


def _passthrough_mlp(hidden_states: torch.Tensor) -> torch.Tensor:
    return hidden_states


def bind_qwen_moe_adapter(decoder, adapter: QwenMoEAdapter) -> None:
    """Fuse at the only call that sees both inputs, on this decoder instance.

    The non-SP decoder calls norm and then MLP exactly once. Preserve the
    original bound methods for fallback before replacing either entry point.
    """
    adapter.original_norm = decoder.post_attention_layernorm.forward
    adapter.original_mlp = decoder.mlp.forward
    decoder._qwen_moe_adapter = adapter
    decoder.post_attention_layernorm.forward = adapter.run
    decoder.mlp.forward = _passthrough_mlp


def initialize_qwen_moe_adapters(model, config) -> None:
    """Prepare only target-model decoder layers, before memory profiling."""
    mode = get_ascend_config().ascend_fusion_config.qwen_add_rms_norm_moe
    if (
        mode == "off"
        or not is_qwen_moe_prefill_node(config)
        or config.model_config.hf_text_config.model_type != "qwen3_5_moe_text"
    ):
        return
    from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer

    policy_reason = configuration_reason(config)
    ascend = get_ascend_config()
    if ascend.enable_force_eplb or ascend.enable_fused_mc2 or config.parallel_config.enable_dbo:
        policy_reason = "unsupported_execution_policy"
    if getattr(ascend, "expert_offload_config", None) is not None:
        # Offload is managed separately; do not retain stale weight references.
        offload = ascend.expert_offload_config
        if getattr(offload, "enabled", False):
            policy_reason = "expert_offload"
    for name, decoder in list(model.named_modules()):
        if not isinstance(decoder, Qwen3_5DecoderLayer) or not hasattr(decoder.mlp, "experts"):
            continue
        if decoder.layer_idx >= config.model_config.hf_text_config.num_hidden_layers:
            continue
        # The main model is prepared here; draft/MTP models load separately.
        try:
            reason = policy_reason or layer_reason(decoder)
            if reason:
                raise UnsupportedQwenMoE(reason)
            adapter = QwenMoEAdapter(decoder, mode, load_backend())
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
            if mode == "required":
                raise UnsupportedQwenMoE(f"{name}: {exc}") from exc
            logger.info("Qwen fused MoE fallback for %s: %s", name, exc)
            routed = getattr(decoder.mlp.experts, "routed_experts", None)
            if routed is not None and hasattr(routed, "_qwen_moe_carriers"):
                del routed._qwen_moe_carriers
            continue
        layer_name = f"{name}._qwen_moe_boundary"
        context = config.compilation_config.static_forward_context
        if layer_name in context:
            raise UnsupportedQwenMoE(f"duplicate boundary: {layer_name}")
        adapter.layer_name = layer_name
        bind_qwen_moe_adapter(decoder, adapter)
        context[layer_name] = decoder
        logger.info(
            "Qwen fused MoE prepared for %s (top_k=%d, graph_capture_safe=%s)",
            name,
            adapter.top_k,
            adapter.graph_capture_safe,
        )


def profile_qwen_moe_workspace(model, max_tokens: int) -> None:
    """Include fused temporary allocations even when dummy routing falls back.

    Keep the original forward's activation high-water mark alive as a guard
    while probing one layer per signature. This deliberately overestimates
    the peak instead of allocating the KV cache from fallback-only evidence.
    """
    adapters = [module for module in model.modules() if isinstance(module, QwenMoEAdapter)]
    if not adapters:
        return
    torch.npu.synchronize()
    guard_bytes = max(0, torch.npu.max_memory_allocated() - torch.npu.memory_allocated())
    guard = torch.empty(guard_bytes, dtype=torch.uint8, device=adapters[0].arg_0.device)
    seen = set()
    for adapter in adapters:
        signature = (tuple(adapter.arg_2.shape), adapter.top_k)
        if signature in seen:
            continue
        seen.add(signature)
        attention = torch.zeros(
            (min(max_tokens, MAX_TOKENS), adapter.hidden_size), dtype=torch.bfloat16, device=adapter.arg_0.device
        )
        outputs = adapter(attention, torch.zeros_like(attention))
        torch.npu.synchronize()
        del outputs, attention
    del guard
