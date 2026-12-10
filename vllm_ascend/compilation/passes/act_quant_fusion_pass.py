# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from torch._inductor.pattern_matcher import PatternMatcherPass
from vllm.compilation.passes.inductor_pass import get_pass_context
from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass
from vllm.config import VllmConfig
from vllm.config.compilation import Range
from vllm.logger import logger

from vllm_ascend.compilation.constants import ACTIVATION_QUANT_DECODE_MAX_TOKENS
from vllm_ascend.compilation.passes.base_pattern import BasePattern
from vllm_ascend.compilation.passes.utils.npugraph_ex_utils_check import extra_stream_scope_check


def _shape_within_decode_budget(shape) -> bool:
    if not shape:
        return False
    token_count = 1
    for dim in shape[:-1]:
        if isinstance(dim, int):
            token_count *= dim
            continue
        hint = getattr(getattr(dim, "node", None), "hint", None)
        if hint is None:
            return False
        token_count *= int(hint)
    return token_count <= ACTIVATION_QUANT_DECODE_MAX_TOKENS


def _activation_quant_extra_check(match) -> bool:
    """Keep the global npugraph_ex registration decode-sized."""
    if not extra_stream_scope_check(match):
        return False

    try:
        compile_range = get_pass_context().compile_range
    except (AssertionError, RuntimeError):
        compile_range = None
    if compile_range is not None:
        return compile_range.end <= ACTIVATION_QUANT_DECODE_MAX_TOKENS

    quant_matmul = torch.ops.npu.npu_quant_matmul.default
    for node in match.nodes:
        if getattr(node, "target", None) is not quant_matmul:
            continue
        activation_node = node.args[0]
        for value_node in (activation_node, node):
            value = value_node.meta.get("val", value_node.meta.get("example_value"))
            shape = getattr(value, "shape", None)
            if shape is not None:
                return _shape_within_decode_budget(shape)
        return False
    return False


class QuantMatmulDequantSwigluQuantPattern(BasePattern):
    """Match INT8 quantized matmul followed by SwiGLU and dynamic quant."""

    def get_inputs(self):
        quantized_x = torch.empty((2, 128), dtype=torch.int8, device="npu")
        weight = torch.empty((128, 512), dtype=torch.int8, device="npu")
        weight_scale = torch.empty((512,), dtype=torch.bfloat16, device="npu")
        activation_scale = torch.empty((2,), dtype=torch.float32, device="npu")
        return [quantized_x, weight, weight_scale, activation_scale]

    def get_pattern(self):
        def pattern(
            quantized_x: torch.Tensor,
            weight: torch.Tensor,
            weight_scale: torch.Tensor,
            activation_scale: torch.Tensor,
        ):
            gate_up = torch.ops.npu.npu_quant_matmul(
                quantized_x,
                weight,
                weight_scale,
                offset=None,
                pertoken_scale=activation_scale,
                bias=None,
                output_dtype=self.dtype,
            )
            activated = torch.ops.npu.npu_swiglu(gate_up, dim=-1)
            return torch.ops.npu.npu_dynamic_quant(activated, dst_type=torch.int8)

        return pattern

    def get_replacement(self):
        def replacement(
            quantized_x: torch.Tensor,
            weight: torch.Tensor,
            weight_scale: torch.Tensor,
            activation_scale: torch.Tensor,
        ):
            gate_up = torch.ops.npu.npu_quant_matmul(
                quantized_x,
                weight,
                weight_scale,
                offset=None,
                pertoken_scale=activation_scale,
                bias=None,
                output_dtype=self.dtype,
            )
            return torch.ops.npu.npu_dequant_swiglu_quant(
                gate_up,
                weight_scale=None,
                activation_scale=None,
                bias=None,
                quant_scale=None,
                quant_offset=None,
                group_index=None,
                activate_left=True,
                quant_mode=1,
            )

        return replacement

    def get_extra_stream_scope_check(self):
        return _activation_quant_extra_check


class ActivationQuantFusionPass(VllmInductorPass):
    """Fuse dense W8A8 SwiGLU and INT8 activation quant."""

    def __init__(self, vllm_config: VllmConfig):
        super().__init__(vllm_config)
        self.pattern_match_passes = PatternMatcherPass(pass_name="ascend_activation_quant_fusion_pass")

        if vllm_config.model_config.dtype != torch.bfloat16:
            logger.debug(
                "Activation quant fusion not enabled: unsupported dtype %s",
                vllm_config.model_config.dtype,
            )
            return

        QuantMatmulDequantSwigluQuantPattern(vllm_config).register(self.pattern_match_passes)

    def __call__(self, graph: torch.fx.Graph):
        self.begin()
        self.matched_count = self.pattern_match_passes.apply(graph)
        logger.debug("Fused %s activation quant patterns", self.matched_count)
        self.end_and_log()

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        # The fused form is faster only for small decode batches. Larger
        # compilations keep the original three-op path.
        return compile_range.end <= ACTIVATION_QUANT_DECODE_MAX_TOKENS
