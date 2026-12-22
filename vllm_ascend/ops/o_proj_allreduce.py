# SPDX-License-Identifier: Apache-2.0
"""W8A8 output projection and TP AllReduce on Ascend A3."""

from contextvars import ContextVar

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation, as_quantized_activation
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.layers.quantization.utils.quant_utils import kInt8DynamicTokenSym, kInt8StaticTensorSym
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, get_mrv2_draft_routing_config
from vllm_ascend.ops.linear_op import CustomRowParallelOp, apply_prequantized_row
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    ASCEND_QUANTIZATION_METHOD,
    COMPRESSED_TENSORS_METHOD,
    is_internal_npu_format,
)

O_PROJ_MAX_BATCH_SIZE = 8


class OProjContext:
    """All bound layers share the runner's workspace and context-local decode decision."""

    def __init__(self):
        self.workspace: torch.Tensor | None = None
        self.max_batch_size = O_PROJ_MAX_BATCH_SIZE
        self.decode: ContextVar[bool | None] = ContextVar("o_proj_decode", default=None)

    def is_decode(self) -> bool:
        return self.workspace is not None and self.decode.get() is True and get_mrv2_draft_routing_config() is None

    def capture_enabled(self) -> bool:
        # ModelWithContext already marks the actual FULL recording, excluding warmup.
        return (
            self.workspace is not None
            and is_forward_context_available()
            and _EXTRA_CTX.capturing is True
            and get_forward_context().cudagraph_runtime_mode == CUDAGraphMode.FULL
            and not _EXTRA_CTX.is_draft_model
            and get_mrv2_draft_routing_config() is None
            and 1 <= (_EXTRA_CTX.num_tokens or 0) <= self.max_batch_size
        )


def _native_projection(layer, input_):
    from vllm_ascend.ops.linear import _is_prequantized_input

    if _is_prequantized_input(input_):
        return apply_prequantized_row(layer, input_)
    return RowParallelLinear.forward(layer, input_)


def _o_proj_dispatch(x: torch.Tensor, scale: torch.Tensor | None, layer_name: str, output_size: int) -> torch.Tensor:
    # Look up the current binding at execution time. A failed reload can detach
    # the op while a compiled callable still references the original layer.
    layer = get_forward_context().no_compile_layers[layer_name]
    input_ = PreparedLinearInput(x, scale, torch.bfloat16) if x.dtype == torch.int8 else x
    op = layer.custom_op
    result = op._run(input_) if isinstance(op, W8A8OProjAllReduceOp) else _native_projection(layer, input_)
    return result[0] if layer.return_bias else result


def _o_proj_dispatch_fake(
    x: torch.Tensor, scale: torch.Tensor | None, layer_name: str, output_size: int
) -> torch.Tensor:
    return x.new_empty((x.shape[0], output_size), dtype=torch.bfloat16)


direct_register_custom_op(
    op_name="ascend_o_proj_allreduce",
    op_func=_o_proj_dispatch,
    fake_impl=_o_proj_dispatch_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


class W8A8OProjAllReduceOp(CustomRowParallelOp):
    """W8A8 decode output projection on the model runner's TP workspace."""

    @staticmethod
    def mode_for(layer, rank: int, world: int) -> str | None:
        # Load quantization adapters only when inspecting an o_proj layer.
        from vllm_ascend.ops.linear import AscendRowParallelLinear
        from vllm_ascend.quantization.method_adapters import AscendLinearMethod
        from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
        from vllm_ascend.quantization.methods.w8a8.w8a8_pdmix import AscendW8A8PDMixLinearMethod
        from vllm_ascend.quantization.methods.w8a8.w8a8_static import AscendW8A8LinearMethod

        if (
            type(layer) is not AscendRowParallelLinear
            or not layer.input_is_parallel
            or not layer.reduce_results
            or layer.bias is not None
            or (layer.tp_rank, layer.tp_size) != (rank, world)
            or layer.params_dtype != torch.bfloat16
            or layer.out_dtype not in (None, torch.bfloat16)
            or type(layer.quant_method) is not AscendLinearMethod
        ):
            return None
        k, n = layer.input_size_per_partition, layer.output_size
        if (
            not (0 < k <= 1024 and k % 64 == 0 and 0 < n <= 6144 and n % 256 == 0)
            or layer.weight.dtype != torch.int8
            or layer.weight.shape != (k, n)
            or int(torch_npu.get_npu_format(layer.weight)) not in (0, ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ)
        ):
            return None
        scheme = layer.quant_method.quant_method
        if type(scheme) is AscendW8A8PDMixLinearMethod:
            scheme = scheme._static_method if layer.is_kv_consumer else scheme._dynamic_method
        if type(scheme) is AscendW8A8DynamicLinearMethod:
            if (
                scheme.input_quant_key() == kInt8DynamicTokenSym
                and layer.weight_scale.numel() == n
                and layer.weight_scale.dtype in (torch.float32, torch.bfloat16)
            ):
                return "dynamic"
        elif (
            type(scheme) is AscendW8A8LinearMethod
            and scheme.input_quant_key() == kInt8StaticTensorSym
            and layer.deq_scale.numel() == n
            and layer.deq_scale.dtype in (torch.float32, torch.bfloat16)
            and layer.aclnn_input_scale_reciprocal.numel() == k
            and layer.aclnn_input_offset.numel() == k
        ):
            if scheme.quant_method == COMPRESSED_TENSORS_METHOD:
                return "symmetric"
            if (
                scheme.quant_method == ASCEND_QUANTIZATION_METHOD
                and layer.quant_bias.dtype == torch.int32
                and layer.quant_bias.numel() == n
            ):
                return "static"
        return None

    def compatible(self) -> bool:
        """A hot reload must preserve both the layer binding and the packed buffer layout."""
        return (
            self.layer.custom_op is self
            and self.layer.weight.device == self.weight.device
            and self.layer.weight.shape == (self.k, self.n)
            and self.mode_for(self.layer, self.rank, self.world) == self.mode
        )

    @staticmethod
    def pack_weight(weight: torch.Tensor) -> torch.Tensor:
        """Pack logical [K, N] once into [N/256, K/32, 256, 32] for L1."""
        if weight.device.type == "npu" and int(torch_npu.get_npu_format(weight)) == ACL_FORMAT_FRACTAL_NZ:
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_ND)
        k, n = weight.shape
        return weight.t().reshape(n // 256, 256, k // 32, 32).permute(0, 2, 1, 3).contiguous().view(-1)

    def __init__(self, layer, mode: str, context: OProjContext, layer_name: str):
        super().__init__(layer)
        self.update_attrs()
        self.layer_name = layer_name
        self.mode = mode
        self.context = context
        self.rank, self.world = layer.tp_rank, layer.tp_size
        self.k, self.n = layer.weight.shape
        device = layer.weight.device
        self.scale = torch.ones(1, device=device, dtype=torch.float32)
        self.offset = torch.zeros_like(self.scale)
        self.deq_scale = torch.empty(self.n, device=device, dtype=torch.float32)
        self.quant_bias = torch.zeros(self.n, device=device, dtype=torch.int32)
        self.weight = torch.empty(self.k * self.n, dtype=torch.int8, device=device)
        self.refresh()

    @torch.inference_mode()
    def refresh(self) -> None:
        """Update private buffers in place after a successful target weight reload."""
        layer = self.layer
        if layer.weight.shape != (self.k, self.n) or layer.weight.dtype != torch.int8:
            raise RuntimeError("o_proj weight shape or dtype changed. Reload the model to rebuild the fusion plan.")
        self.weight.copy_(self.pack_weight(layer.weight))
        if self.mode == "dynamic":
            self.deq_scale.copy_(layer.weight_scale.reshape(self.n))
        else:
            # The static scheme expands a single value to K for npu_quantize.
            self.scale.copy_(layer.aclnn_input_scale_reciprocal[:1])
            self.offset.copy_(layer.aclnn_input_offset[:1])
            self.deq_scale.copy_(layer.deq_scale.reshape(self.n))
            if self.mode == "static" and self.rank == 0:
                self.quant_bias.copy_(layer.quant_bias.reshape(self.n))

    @staticmethod
    def _dense_input(tensor: torch.Tensor, *, align_32: bool) -> torch.Tensor:
        if is_internal_npu_format(tensor):
            tensor = torch_npu.npu_format_cast(tensor, ACL_FORMAT_FRACTAL_ND)
        # contiguous() can return the same unaligned slice.
        if align_32 and tensor.data_ptr() % 32:
            return tensor.clone(memory_format=torch.contiguous_format)
        return tensor.contiguous()

    def _unpack(self, x):
        token_scale = None
        if isinstance(x, PreparedLinearInput):
            if x.output_dtype != torch.bfloat16 or x.quantized.dtype != torch.int8:
                return None
            x, token_scale = x.quantized, x.scale
        elif isinstance(x, QuantizedActivation):
            key = kInt8DynamicTokenSym if self.mode == "dynamic" else kInt8StaticTensorSym
            qa = as_quantized_activation(x, key)
            if qa is None or qa.orig_dtype != torch.bfloat16 or qa.data.dtype != torch.int8:
                return None
            x, token_scale = qa.data, qa.scale
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or x.shape[1] != self.k
            or x.dtype not in (torch.bfloat16, torch.int8)
        ):
            return None
        if x.dtype == torch.int8 and self.mode == "dynamic" and (token_scale is None or token_scale.ndim != 1):
            return None
        return x, token_scale

    def _inputs(self, input_):
        unpacked = self._unpack(input_)
        if unpacked is None:
            return None
        x, token_scale = unpacked
        if not 1 <= x.shape[0] <= self.context.max_batch_size or x.device != self.weight.device:
            return None
        scale = self.scale
        if x.dtype == torch.int8 and self.mode == "dynamic":
            if (
                token_scale.shape != (x.shape[0],)
                or token_scale.dtype != torch.float32
                or token_scale.device != x.device
            ):
                return None
            scale = self._dense_input(token_scale, align_32=False)
        # Strides and storage offsets can differ across TP ranks. Normalize them
        # locally so all ranks use the same collective for the same logical input.
        return self._dense_input(x, align_32=True), scale

    def apply(self, input_):
        if not torch.compiler.is_compiling():
            return self._run(input_)
        # A prefill trace may be reused for small decode batches. Keep the row
        # count, graph mode and workspace decision inside the real operator.
        unpacked = self._unpack(input_)
        if unpacked is None:
            return _native_projection(self.layer, input_)
        x, scale = unpacked
        out = torch.ops.vllm.ascend_o_proj_allreduce(x, scale, self.layer_name, self.n)
        return (out, None) if self.return_bias else out

    def _run(self, input_):
        inputs = self._inputs(input_) if self.context.is_decode() or self.context.capture_enabled() else None
        if inputs is None:
            return _native_projection(self.layer, input_)

        x, scale = inputs
        out = torch.empty((x.shape[0], self.n), dtype=torch.bfloat16, device=x.device)
        torch.ops._C_ascend.o_proj_allreduce(
            x,
            self.weight,
            scale,
            self.offset,
            self.deq_scale,
            self.quant_bias,
            out,
            self.context.workspace,
            self.rank,
            self.world,
            self.mode == "dynamic",
        )
        return (out, None) if self.return_bias else out
