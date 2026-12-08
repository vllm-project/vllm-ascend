"""Compile native operations hidden inside the opaque A3 QFA attention call."""

import torch

from vllm_ascend.compilation.static_kernel import (
    initialize_static_kernel_runtime,
    prepare_static_kernels,
)
from vllm_ascend.ops.a3_quant_ops import clip, real_div, round_even, transpose_descale
from vllm_ascend.ops.static_cast import static_cast
from vllm_ascend.utils import logger

_PREPARED = set()


def prepare_qfa_quant_static_ops(vllm_config, compilation, num_tokens, num_reqs):
    """Cover each real capture descriptor without tracing the opaque attention op.

    npugraph_ex compiles FX-visible operations. The QFA implementation launches
    these native operations inside unified_attention_with_output, so their
    binaries need an explicit collection pass before the full graph capture.
    The temporary tensors do not reference or modify model weights or KV cache.
    """
    if num_reqs is None:
        return
    text = vllm_config.model_config.hf_text_config
    tp = vllm_config.parallel_config.tensor_parallel_size
    kv_heads = max(1, text.num_key_value_heads // tp)
    q_heads = text.num_attention_heads // tp
    head_dim = getattr(text, "head_dim", text.hidden_size // text.num_attention_heads)
    dtype = vllm_config.model_config.dtype
    key = (torch.npu.current_device(), num_tokens, num_reqs, kv_heads, q_heads, head_dim, dtype)
    if key in _PREPARED:
        return
    initialize_static_kernel_runtime(vllm_config)
    device = torch.device("npu", torch.npu.current_device())
    value = torch.zeros((num_tokens, kv_heads, head_dim), dtype=dtype, device=device)
    scale = torch.ones((1, kv_heads, 1), dtype=torch.float32, device=device)
    descale = torch.ones((num_tokens, q_heads), dtype=torch.float32, device=device)
    query_start = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    seq_lens = torch.ones(num_reqs, dtype=torch.int32, device=device)
    slots = torch.zeros(num_tokens, dtype=torch.int64, device=device)
    outputs = []

    def collect(_mode):
        outputs[:] = [
            clip(round_even(real_div(static_cast(value, torch.float32), scale)), -127.0, 127.0),
            transpose_descale(descale),
            clip(query_start, min=0, max=num_tokens),
            clip(seq_lens, min=1),
            clip(slots, min=0),
        ]

    prepare_static_kernels(collect, compilation)
    _PREPARED.add(key)
    logger.info("QFA nested AscendC static warmup complete: tokens=%s requests=%s", num_tokens, num_reqs)
