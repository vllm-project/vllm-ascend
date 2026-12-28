# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Register the optional FlashInfer GDN prefill op before model compilation."""

import torch
from torch.utils._pytree import tree_flatten


def refresh_cached_tensors(cached, updated) -> bool:
    old, spec = tree_flatten(cached)
    new, new_spec = tree_flatten(updated)
    if spec != new_spec:
        return False
    for dst, src in zip(old, new, strict=True):
        if dst is None or src is None:
            if dst is not src:
                return False
        elif dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
            return False
    for dst, src in zip(old, new, strict=True):
        if dst is not None and dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
    return True


def _supported_projection(projection, inputs: int, outputs: int) -> bool:
    weight = getattr(projection, "weight", None)
    if weight is None:
        return False
    if weight.dtype == torch.bfloat16:
        return tuple(weight.shape) in ((outputs, inputs), (inputs, outputs))
    scale = getattr(projection, "weight_scale", None)
    return (
        weight.dtype == torch.int8
        and tuple(weight.shape) == (inputs, outputs)
        and isinstance(scale, torch.Tensor)
        and scale.is_floating_point()
        and tuple(scale.shape) in ((outputs,), (outputs, 1))
    )


def supports_mega_gdn_weights(layer) -> bool:
    return (
        _supported_projection(getattr(layer, "in_proj_qkvz", None), 2048, 12288)
        and _supported_projection(getattr(layer, "in_proj_ba", None), 2048, 64)
        and _supported_projection(getattr(layer, "out_proj", None), 4096, 2048)
    )


def register_mega_gdn_prefill() -> None:
    if hasattr(torch.ops.vllm, "ascend_mega_gdn_prefill_with_output"):
        return

    # Older FlashInfer wheels may lack the Qwen namespace or the metadata API.
    try:
        from flashinfer.qwen import mega_gdn_prefill, validate_mega_gdn_prefill_metadata  # noqa: F401
    except ImportError:
        return

    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.forward_context import get_forward_context
    from vllm.logger import logger
    from vllm.utils.torch_utils import direct_register_custom_op

    from vllm_ascend.attention.mega_gdn_prefill import try_mega_gdn_prefill

    @eager_break_during_capture
    def ascend_mega_gdn_prefill_with_output(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
        layer = get_forward_context().no_compile_layers[layer_name]
        if try_mega_gdn_prefill(layer, hidden_states, output):
            logger.info_once("Mega GDN Prefill custom operator executed on NPU.", scope="process")
        else:
            layer._forward_default(hidden_states, output)

    def _fake(hidden_states: torch.Tensor, output: torch.Tensor, layer_name: str) -> None:
        # The caller supplies the output shape and storage. No layer/cache access here.
        return None

    direct_register_custom_op(
        op_name="ascend_mega_gdn_prefill_with_output",
        op_func=ascend_mega_gdn_prefill_with_output,
        mutates_args=["output"],
        fake_impl=_fake,
    )
