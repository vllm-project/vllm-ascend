from functools import cache

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface

# vLLM #63384 moved OLMoE to the Transformers backend, whose
# `vllm_attention_forward` bakes a layout-dependent `aten.view`.
_VLLM_ATTENTION_IMPL = "vllm"


@cache
def _materialize_attention_layout(forward):
    """Wrap a Transformers attention forward so q/k/v arrive with a concrete layout.

    `vllm_attention_forward` rewrites q/k/v as `transpose(1, 2)` followed by
    `reshape(hidden, -1)`, and whether that reshape stays a view is decided
    at trace time from the *meta* strides of the RoPE output. ATen's meta
    for elementwise ops keeps the first operand's strides, while the
    AscendC kernels always return a contiguous tensor, so the traced layout
    can differ from the runtime layout and the baked `aten.view` then
    raises "view size is not compatible with input tensor's size and
    stride" (OLMoE LoRA with graph mode, vLLM #63384). An unconditional
    contiguous clone makes both layouts identical; `.contiguous()` cannot
    be used because it is a no-op for the already-"contiguous" fake tensor
    and disappears from the traced graph.
    """

    def forward_with_contiguous_layout(module, query, key, value, attention_mask, **kwargs):
        query, key, value = (
            x.transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2) for x in (query, key, value)
        )
        return forward(module, query, key, value, attention_mask, **kwargs)

    return forward_with_contiguous_layout


_assign_attention_impl = AttentionInterface.register.__func__


def _register_attention_impl(cls, name, forward):
    # vLLM imports its Transformers backend lazily while loading the model,
    # so intercept the registration instead of importing the backend (and
    # with it `transformers.models`) in every worker.
    if name == _VLLM_ATTENTION_IMPL:
        forward = _materialize_attention_layout(forward)
    _assign_attention_impl(cls, name, forward)


AttentionInterface.register = classmethod(_register_attention_impl)

# Cover the case where the Transformers backend was imported before this
# patch: registering again goes through the hook and replaces vLLM's
# forward in place.
if _VLLM_ATTENTION_IMPL in ALL_ATTENTION_FUNCTIONS:
    ALL_ATTENTION_FUNCTIONS.register(_VLLM_ATTENTION_IMPL, ALL_ATTENTION_FUNCTIONS[_VLLM_ATTENTION_IMPL])
