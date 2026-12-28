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

from vllm_ascend.ascend_forward_context import use_cann_megamoe
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.models.common.ops.sequence_parallel import sp_reduce_scatter
from vllm_ascend.ops.linear_op import CustomRowParallelOp
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    AscendDeviceType,
    get_ascend_device_type,
    is_internal_npu_format,
)


class SequenceParallelMMReduceScatterOp(CustomRowParallelOp):
    """Sequence-parallel projection owning the post-attention ReduceScatter.

    The model installs the op on the O-projection when sequence parallelism
    is active (without SP the projection keeps its plain GEMM forward). It
    replaces the whole forward: fused MMRS when possible, otherwise plain
    MM + ReduceScatter. Both paths return the SP token shard, so the caller
    never branches.

    Every gate is evaluated dynamically in _can_fuse, keeping the only
    fused/fallback branch in run(). Facts that cannot change after loading
    (config, hardware capability, layer layout) are cached once at
    construction; the weight layout is re-checked per forward (a cheap
    metadata read). BF16 uses a fresh transposed view. INT8 keeps a
    separate ND view for MMRS so fallback retains its regular layout.
    """

    SUPPORTED_TP_SIZES = (2, 4, 8)
    # GEMM inner-dimension range supported by the fused kernel, same bounds
    # as the Kimi O-projection backend.
    MIN_K = 256
    MAX_K = 65535
    TP4_INT8_MIN_TOKENS = 1000
    TP4_INT8_DEFAULT_MIN_TOKENS = 8192
    TP4_INT8_MAX_TOKENS = 32768
    TP2_INT8_PREFILL_TOKENS = 16384

    def __init__(
        self,
        layer,
        attention_layer_name: str,
        *,
        min_tokens: int,
        max_tokens: int,
        enable_int8_overlap: bool = False,
    ):
        super().__init__(layer)
        self.update_attrs()
        self.attention_layer_name = attention_layer_name
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        # A custom op already owning the layer's communication (e.g.
        # fine-grained OTP) keeps ownership; this op only delegates to it.
        self._previous_op = layer.custom_op
        method = layer.quant_method
        self.int8_overlap = (
            enable_int8_overlap
            and (
                self.tp_size == 4
                or (self.tp_size == 2 and layer.input_size_per_partition == 4096 and layer.output_size == 6144)
            )
            and get_ascend_device_type() == AscendDeviceType.A3
            and isinstance(method, AscendLinearMethod)
            and type(method.quant_method) is AscendW8A8DynamicLinearMethod
            and callable(getattr(torch_npu, "npu_quant_mm_reduce_scatter", None))
        )
        if self.int8_overlap:
            if self.tp_size == 2:
                lower = upper = self.TP2_INT8_PREFILL_TOKENS
            else:
                # Only MiniMax M3.1 TP4 was qualified for short prefill.
                short = (layer.input_size_per_partition, layer.output_size) == (2048, 6144)
                lower = self.TP4_INT8_MIN_TOKENS if short else self.TP4_INT8_DEFAULT_MIN_TOKENS
                upper = self.TP4_INT8_MAX_TOKENS
            self.min_tokens = max(min_tokens, lower)
            self.max_tokens = min(max_tokens, upper + 1)
        self._static_reason = self._find_static_reason()
        # MegaMoe owns the device AI CPU (KFC) comm resources; the fused MM+RS
        # kernel must not run in the same process (507018). The op stays
        # installed so aligned decode batches keep the sharded direct write.
        self._block_fused_kernel = self._static_reason is None and use_cann_megamoe(get_current_vllm_config())
        self.keep_transposed_nd_weight = (
            self.int8_overlap and self._static_reason is None and not self._block_fused_kernel
        )
        if self._static_reason is None:
            logger.info_once("Layer MMRS enabled for %s", self.prefix)
        else:
            logger.info_once("Layer MMRS disabled for %s: %s", self.prefix, self._static_reason)
        if self._block_fused_kernel:
            logger.info_once(
                "Layer MMRS fused kernel blocked for %s: MegaMoe owns the AI CPU communication resources", self.prefix
            )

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
            return "requires TP size 2, 4 or 8"
        if not callable(getattr(torch_npu, "npu_mm_reduce_scatter_base", None)):
            return "requires the torch_npu fused MM+ReduceScatter interface"
        if not self.int8_overlap and not isinstance(layer.quant_method, UnquantizedLinearMethod):
            return "requires an unquantized linear method"
        weight = getattr(layer, "weight", None)
        expected_dtype = torch.int8 if self.int8_overlap else torch.bfloat16
        if weight is None or weight.ndim != 2 or weight.dtype != expected_dtype:
            return (
                "requires INT8 projection weights"
                if self.int8_overlap
                else "requires unquantized BF16 projection weights"
            )
        config = get_current_vllm_config()
        if self.int8_overlap:
            if self.tp_size == 4 and not self.MIN_K <= layer.input_size_per_partition <= 2560:
                return "unsupported TP4 INT8 projection width"
            if self.min_tokens >= self.max_tokens or config.scheduler_config.max_num_batched_tokens < self.min_tokens:
                return "the model or scheduler token limits exclude INT8 MMRS"
        # Pure decode nodes (PD-disaggregated kv_consumer) never see a
        # prefill batch, so the fused path could never fire.
        transfer = config.kv_transfer_config
        if transfer is not None and transfer.is_kv_consumer and not transfer.is_kv_producer:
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
        if not get_current_hardware_profile().supports(HardwareCapability.MM_REDUCE_SCATTER_BF16):
            return "hardware does not support the BF16 MM ReduceScatter kernel"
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

        Uses the fused MM+ReduceScatter path for eligible pure-prefill batches,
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

    def _can_fuse(self, x: torch.Tensor) -> bool:
        if self._static_reason is not None or self._block_fused_kernel:
            return False
        if not is_forward_context_available():
            return False
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, dict):
            metadata = metadata.get(self.attention_layer_name)
        # Missing metadata includes dummy/profile runs. Decode and mixed
        # batches stay on the existing path, including FULL_DECODE_ONLY capture.
        if metadata is None or getattr(metadata, "num_prefills", 0) <= 0 or getattr(metadata, "num_decodes", None) != 0:
            return False
        if x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[0] == 0:
            return False
        if not self.MIN_K <= x.shape[1] < self.MAX_K:
            return False
        # The model gates the token count to the range where fusion pays
        # off; TP ranks see the same count after the SP all-gather.
        if not self.min_tokens <= x.shape[0] < self.max_tokens:
            return False
        if self.int8_overlap and x.shape[1] != self.layer.input_size_per_partition:
            return False
        return self._weight_supported(x)

    @staticmethod
    def _weight_key(weight: torch.Tensor) -> tuple[int, int, int | None]:
        # Inference tensors have no version counter. Reloads refresh the buffer
        # in process_weights_after_loading, including repeated loads.
        return id(weight), weight.data_ptr(), None if weight.is_inference() else weight._version

    def prepare_mmrs_weight(self, weight: torch.Tensor) -> None:
        """Retain the checkpoint view separately from QuantMatmul's packed weight."""
        self.layer.register_buffer("mmrs_weight", weight, persistent=False)
        self._mmrs_source = self._weight_key(self.layer.weight)

    def _weight_supported(self, x: torch.Tensor) -> bool:
        """Check the weight layout for the fused kernel, per forward.

        INT8 uses the retained transposed ND view. For BF16,
        the loaded weight is [N, K]; the fused operator takes a fresh
        transposed [K, N] view of it (no copy, nothing cached), so a
        replaced or in-place-mutated weight is seen on the very next call.
        """
        weight = self.layer.weight
        if self.int8_overlap:
            cached = getattr(self.layer, "mmrs_weight", None)
            if cached is None or self._weight_key(weight) != self._mmrs_source:
                return False
            weight = cached
            return (
                weight.dtype == torch.int8
                and weight.device == x.device
                and weight.shape == (x.shape[1], self.layer.output_size)
                and weight.t().is_contiguous()
                and not is_internal_npu_format(weight)
            )
        basic = (
            weight.ndim == 2
            and weight.dtype == torch.bfloat16
            and weight.shape[0] == self.layer.output_size
            and weight.shape[1] == x.shape[1]
            and self.layer.output_size > 0
            and weight.is_contiguous()
        )
        return basic and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_ND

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
        """BF16 or dynamic W8A8 MM + ReduceScatter through the fused path.

        sp_reduce_scatter zero-pads the GEMM result to the TP multiple, so
        padding the bias-free input rows beforehand yields the same shard.
        _can_fuse has already validated the weight layout. INT8 reuses
        the [K, N] view retained during loading. BF16 transposes per call.
        """
        logger.info_once("Layer MMRS fused path active")
        padding = (-input_.shape[0]) % self.tp_size
        if padding:
            input_ = F.pad(input_, (0, 0, 0, padding))
        if self.int8_overlap:
            quantized, token_scale = torch_npu.npu_dynamic_quant(input_.contiguous())
            output, _ = torch_npu.npu_quant_mm_reduce_scatter(
                quantized,
                self.layer.mmrs_weight,
                self.hcom,
                self.tp_size,
                x1_scale=token_scale.reshape(-1, 1),
                x2_scale=self.layer.weight_scale_fp32.reshape(1, -1),
                y_dtype=torch.bfloat16,
                comm_mode="aiv",
            )
            logger.info_once(
                "MiniMax INT8 MMRS V2 dispatched M=%d K=%d N=%d TP=%d weight_stride=%s",
                input_.shape[0],
                input_.shape[1],
                output.shape[1],
                self.tp_size,
                self.layer.mmrs_weight.stride(),
            )
            return output
        # comm_mode is left to the device adaptor's per-platform default
        # (AIV on A2/A3, AI CPU or CCU on A5).
        return DeviceOperator.npu_mm_reduce_scatter_base(
            input_.contiguous(),
            self.layer.weight.t(),
            self.hcom,
            self.tp_size,
            reduce_op="sum",
        )
