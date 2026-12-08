# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel row linear with a single RS output contract."""

# TODO: The scenarios where this operator pays off are not fully determined
# yet, so this is a temporary standalone implementation. Once the benefits
# are confirmed, it will be moved into RowParallelLinear.
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm_ascend.ops.linear_op import CustomRowParallelOp
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ


class SequenceParallelMMReduceScatterOp(CustomRowParallelOp):
    """Unquantized BF16 projection owning the post-attention ReduceScatter.

    The model installs the op on the O-projection when sequence parallelism
    is active (without SP the projection keeps its plain GEMM forward). It
    replaces the whole forward: fused MMRS when possible, otherwise plain
    MM + ReduceScatter. Both paths return the SP token shard, so the caller
    never branches.

    Every gate is evaluated dynamically in _can_fuse, keeping the only
    fused/fallback branch in run(). Facts that cannot change after loading
    (config, hardware capability, layer layout) are cached once at
    construction; the weight layout is re-checked per forward (a cheap
    metadata read) and passed as a fresh transposed view. The backend
    targets BF16 MMRS with BF16 output and requires ND weights (the
    production BF16 configuration, weight_nz_mode=1); any other weight
    format stays on the fallback.
    """

    SUPPORTED_TP_SIZES = (2, 4, 8)
    # GEMM inner-dimension range supported by the fused kernel, same bounds
    # as the Kimi O-projection backend.
    MIN_K = 256
    MAX_K = 65535
    HARDWARE_CAPABILITY = HardwareCapability.MM_REDUCE_SCATTER_BF16
    PREFILL_ONLY = True

    def __init__(self, layer, attention_layer_name: str, *, min_tokens: int = 1, max_tokens: int | None = None):
        super().__init__(layer)
        self.update_attrs()
        self.attention_layer_name = attention_layer_name
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        # A custom op already owning the layer's communication (e.g.
        # fine-grained OTP) keeps ownership; this op only delegates to it.
        self._previous_op = layer.custom_op
        self._static_reason = self._find_static_reason()
        if self._static_reason is None:
            logger.info_once("Layer MMRS enabled for %s", self.prefix)
        else:
            logger.info_once("Layer MMRS disabled for %s: %s", self.prefix, self._static_reason)

    def _find_static_reason(self) -> str | None:
        """Collect the facts fixed after loading; None leaves fusion possible."""
        layer = self.layer
        if self._previous_op is not None:
            return "an existing custom linear op owns the communication"
        if layer.reduce_results or not layer.input_is_parallel or layer.disable_tp:
            return "requires a TP-partitioned input and an external ReduceScatter"
        if layer.bias is not None:
            return "only bias-free projections are supported"
        if self.tp_size not in self.SUPPORTED_TP_SIZES:
            return f"requires TP size in {self.SUPPORTED_TP_SIZES}"
        if not callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None)):
            return "requires the torch_npu fused MM+ReduceScatter interface"
        if reason := self._find_linear_reason():
            return reason
        config = get_current_vllm_config()
        # The BF16 path requires prefill, so a pure decode node cannot use it.
        # Quantized projections instead use the model-supplied M limit.
        transfer = config.kv_transfer_config
        if self.PREFILL_ONLY and transfer is not None and transfer.is_kv_consumer and not transfer.is_kv_producer:
            return "a pure decode node never runs a prefill batch"
        if config.lora_config is not None:
            return "LoRA owns the projection weights"
        # Context-parallel weight/group adaptations have a separate
        # ownership contract. Only the original TP group is supported.
        if (
            config.parallel_config.prefill_context_parallel_size != 1
            or config.parallel_config.decode_context_parallel_size != 1
        ):
            return "context parallelism owns the TP group"
        if not get_current_hardware_profile().supports(self.HARDWARE_CAPABILITY):
            return "hardware does not support this MM ReduceScatter kernel"
        return None

    def _find_linear_reason(self) -> str | None:
        if not isinstance(self.quant_method, UnquantizedLinearMethod):
            return "requires an unquantized linear method"
        weight = getattr(self.layer, "weight", None)
        if weight is None or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            return "requires unquantized BF16 projection weights"
        return None

    @property
    def hcom(self) -> str:
        """Current HCCL communicator name from the active TP device group."""
        backend = self.comm_group.device_group._get_backend(torch.device("npu"))
        hcom: str = backend.get_hccl_comm_name(self.tp_rank)
        return hcom

    @property
    def enabled(self) -> bool:
        """Whether static preconditions allow this op to own the SP ReduceScatter."""
        return self._static_reason is None

    def _can_direct_reduce_scatter(self, parallel_output: torch.Tensor, output: torch.Tensor) -> bool:
        if parallel_output.ndim != 2 or parallel_output.shape[0] == 0:
            return False
        if parallel_output.shape[0] % self.tp_size != 0:
            return False
        if not output.is_contiguous() or output.dtype != parallel_output.dtype:
            return False
        if output.shape != (parallel_output.shape[0] // self.tp_size, parallel_output.shape[1]):
            return False
        device_communicator = getattr(self.comm_group, "device_communicator", None)
        return getattr(device_communicator, "custom_reduce_scatter", None) is None

    def apply_impl(self, input_: torch.Tensor):
        if self._previous_op is not None:
            return self._previous_op.apply_impl(input_)
        return self.run(input_), self.bias if self.skip_bias_add else None

    def apply_into(self, input_: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        """Write the sharded projection directly into the caller-owned buffer.

        Uses the fused MM+ReduceScatter path for eligible batches,
        and writes ``dist.reduce_scatter_tensor`` straight into ``output`` for
        aligned decode/mixed batches when no custom reduce-scatter is installed
        to avoid an intermediate shard copy.
        """
        if self._previous_op is not None:
            result, _ = self._previous_op.apply_impl(input_)
            output.copy_(result)
            return output
        if self._can_fuse(input_):
            output.copy_(self._run_fused(input_))
            return output
        assert self.quant_method is not None
        input_parallel = self.get_input_parallel(input_)
        bias = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        parallel_output = self.quant_method.apply(self.layer, input_parallel, bias)
        if self._can_direct_reduce_scatter(parallel_output, output):
            dist.reduce_scatter_tensor(output, parallel_output.contiguous(), group=self.comm_group.device_group)
            return output
        output.copy_(sp_reduce_scatter(parallel_output))
        return output

    def run(self, input_: torch.Tensor) -> torch.Tensor:
        # The only fused/fallback branch; every gate lives in _can_fuse and
        # is evaluated per forward, before any collective.
        if not self._can_fuse(input_):
            return self._run_fallback(input_)
        return self._run_fused(input_)

    def _can_fuse(self, x: torch.Tensor | PreparedLinearInput) -> bool:
        if self._static_reason is not None:
            return False
        if not is_forward_context_available():
            return False
        if self.PREFILL_ONLY:
            metadata = get_forward_context().attn_metadata
            if isinstance(metadata, dict):
                metadata = metadata.get(self.attention_layer_name)
            if (
                metadata is None
                or getattr(metadata, "num_prefills", 0) <= 0
                or getattr(metadata, "num_decodes", None) != 0
            ):
                return False
        if not self._input_supported(x):
            return False
        tensor = x.quantized if isinstance(x, PreparedLinearInput) else x
        if not self.MIN_K <= tensor.shape[1] < self.MAX_K:
            return False
        # Optional model-supplied token limits; TP ranks see the same count
        # after the SP all-gather.
        if tensor.shape[0] < self.min_tokens or (self.max_tokens is not None and tensor.shape[0] >= self.max_tokens):
            return False
        return self._weight_supported(tensor)

    def _input_supported(self, x: torch.Tensor | PreparedLinearInput) -> bool:
        return isinstance(x, torch.Tensor) and x.ndim == 2 and x.dtype == torch.bfloat16 and x.shape[0] > 0

    @torch.compiler.assume_constant_result
    def _get_weight_format(self) -> int:
        """Specialize compiled graphs to the loaded weight's storage format."""
        return int(torch_npu.get_npu_format(self.layer.weight))

    def _weight_supported(self, x: torch.Tensor) -> bool:
        """Check the weight layout for the fused kernel, per forward.

        The loaded weight is [N, K]; the fused operator takes a fresh
        transposed [K, N] view of it (no copy, nothing cached), so a
        replaced or in-place-mutated weight is seen on the very next call.
        """
        weight = self.layer.weight
        basic = (
            weight.ndim == 2
            and weight.dtype == torch.bfloat16
            and weight.shape[0] == self.layer.output_size
            and weight.shape[1] == x.shape[1]
            and self.layer.output_size > 0
            and weight.is_contiguous()
        )
        return basic and self._get_weight_format() == ACL_FORMAT_FRACTAL_ND

    def _run_fallback(self, input_: torch.Tensor) -> torch.Tensor:
        """Plain MM + ReduceScatter fallback returning the SP token shard."""
        assert self.quant_method is not None
        input_parallel = self.get_input_parallel(input_)
        # Only rank 0 adds the bias, so the ReduceScatter does not duplicate it.
        bias = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        output = self.quant_method.apply(self.layer, input_parallel, bias)
        # The caller dropped its external ReduceScatter; this op returns
        # the SP token shard on every path.
        return sp_reduce_scatter(output)

    def _run_fused(self, input_: torch.Tensor) -> torch.Tensor:
        """BF16 MM + ReduceScatter through the fused path.

        sp_reduce_scatter zero-pads the GEMM result to the TP multiple, so
        padding the bias-free input rows beforehand yields the same shard.
        _can_fuse has already validated the weight layout; the [K, N]
        transposed view is created here per call (no copy).
        """
        logger.info_once("Layer MMRS fused path active")
        padding = (-input_.shape[0]) % self.tp_size
        if padding:
            input_ = F.pad(input_, (0, 0, 0, padding))
        # comm_mode is left to the device adaptor's per-platform default
        # (AIV on A2/A3, AI CPU or CCU on A5).
        return DeviceOperator.npu_mm_reduce_scatter_base(
            input_.contiguous(),
            self.layer.weight.t(),
            self.hcom,
            self.tp_size,
            reduce_op="sum",
        )


class SequenceParallelW8A8MMReduceScatterOp(SequenceParallelMMReduceScatterOp):
    """Fuse dynamic per-token INT8 projections with their SP ReduceScatter.

    Quantization schemes own the activation quantization. The fused call takes
    the loaded [K, N] INT8 weight directly and dequantizes each rank's partial
    output before reduction. Static/asymmetric quantization keeps its original
    bias/offset handling through the fallback.
    """

    SUPPORTED_TP_SIZES = (2, 4)
    HARDWARE_CAPABILITY = HardwareCapability.MM_REDUCE_SCATTER_INT8
    # Model-supplied M limits also apply to dummy/profile and graph capture.
    PREFILL_ONLY = False

    @staticmethod
    def supports_quant_method(method) -> bool:
        scheme = getattr(method, "quant_method", None)
        return isinstance(scheme, AscendW8A8DynamicLinearMethod) and scheme.act_quant_type == torch.int8

    def _find_linear_reason(self) -> str | None:
        if not self.supports_quant_method(self.quant_method):
            return "requires dynamic per-token W8A8 INT8 quantization"
        if not self._int8_interface_available():
            return "the torch_npu MMRS interface does not expose INT8 scale parameters"
        weight = getattr(self.layer, "weight", None)
        if weight is None or weight.ndim != 2 or weight.dtype != torch.int8:
            return "requires INT8 projection weights"
        return None

    @staticmethod
    def _int8_interface_available() -> bool:
        try:
            schema = torch.ops.npu.npu_mm_reduce_scatter_base.default._schema
        except AttributeError:
            return False
        names = {arg.name for arg in schema.arguments}
        return {"x1_scale", "x2_scale", "output_dtype", "comm_mode"} <= names

    def _input_supported(self, x: torch.Tensor | PreparedLinearInput) -> bool:
        if isinstance(x, PreparedLinearInput):
            tensor, scale = x.quantized, x.scale
            return (
                tensor.ndim == 2
                and tensor.shape[0] > 0
                and tensor.dtype == torch.int8
                and x.output_dtype in (torch.bfloat16, torch.float16)
                and scale is not None
                and scale.dtype == torch.float32
                and tuple(scale.shape) in ((tensor.shape[0],), (tensor.shape[0], 1))
            )
        return x.ndim == 2 and x.shape[0] > 0 and x.dtype in (torch.bfloat16, torch.float16)

    def _weight_supported(self, x: torch.Tensor) -> bool:
        weight = self.layer.weight
        scale = getattr(self.layer, "weight_scale", None)
        return (
            weight.ndim == 2
            and weight.dtype == torch.int8
            and tuple(weight.shape) == (x.shape[1], self.layer.output_size)
            and self.layer.output_size > 0
            and weight.is_contiguous()
            and self._get_weight_format() in (ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ)
            and isinstance(scale, torch.Tensor)
            and tuple(scale.shape) in ((self.layer.output_size,), (1, self.layer.output_size))
            and scale.dtype in (torch.float32, torch.bfloat16, torch.float16)
        )

    def _run_fused(self, input_: torch.Tensor | PreparedLinearInput) -> torch.Tensor:
        assert self.quant_method is not None
        if isinstance(input_, PreparedLinearInput):
            prepared = input_
        else:
            prepared = self.quant_method.quant_method.prepare_input_for_overlap(self.layer, input_)
        assert prepared is not None and prepared.scale is not None
        quantized = prepared.quantized
        token_scale = prepared.scale.reshape(-1, 1)
        padding = (-quantized.shape[0]) % self.tp_size
        if padding:
            quantized = F.pad(quantized, (0, 0, 0, padding))
            token_scale = F.pad(token_scale, (0, 0, 0, padding), value=1.0)
        logger.info_once("Layer W8A8 MMRS fused path active for %s", self.prefix)
        return DeviceOperator.npu_mm_reduce_scatter_base(
            quantized.contiguous(),
            self.layer.weight,
            self.hcom,
            self.tp_size,
            reduce_op="sum",
            x1_scale=token_scale.contiguous(),
            # Read the current scale rather than a cached FP32 copy, so weight
            # reloads and in-place updates are visible on the next forward.
            x2_scale=self.layer.weight_scale.float().reshape(1, -1).contiguous(),
            output_dtype=prepared.output_dtype,
            comm_mode="aiv",
        )
