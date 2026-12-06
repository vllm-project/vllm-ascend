# SPDX-License-Identifier: Apache-2.0
"""CPU-only specialization contract shared by build, dispatch and allocation."""

import math
from dataclasses import asdict, dataclass

import torch

KEY_HEADS = 8
VALUE_HEADS = 24
HEAD_DIM = 128
KEY_HEADS_PER_TASK = 2
VALUE_HEADS_PER_KEY = 3


@dataclass(frozen=True)
class Specification:
    key_heads: int = 8
    value_heads: int = 24
    activation: str = "sigmoid"
    max_tokens: int = 8192
    max_sequences: int = 128
    max_chunks: int = 256
    chunk: int = 64
    head_dim: int = 128

    def __post_init__(self):
        if self.key_heads != KEY_HEADS or self.value_heads != VALUE_HEADS:
            raise ValueError("Requires HK8 and HV24")
        if self.activation != "sigmoid":
            raise ValueError("Unsupported output gate")
        if self.chunk != 64 or self.head_dim != 128:
            raise ValueError("Requires Chunk64 and head dimension 128")
        if not (0 < self.max_tokens <= 16384 and 0 < self.max_sequences <= 128):
            raise ValueError("Unsupported token/sequence capacity")
        # The largest number of nonempty fragments for N tokens and S sequences.
        active = min(self.max_tokens, self.max_sequences)
        required = active + (self.max_tokens - active) // self.chunk
        if not required <= self.max_chunks <= 384:
            raise ValueError(f"Chunk capacity must cover {required} fragments")

    def to_dict(self):
        return asdict(self)


def validate_boundaries(cu, spec):
    if len(cu) < 2 or cu[0] != 0 or any(a > b for a, b in zip(cu, cu[1:])):
        raise ValueError("Invalid CPU sequence boundaries")
    if cu[-1] > spec.max_tokens or len(cu) - 1 > spec.max_sequences:
        raise ValueError("Exceeds precompiled capacity")
    count = sum((b - a + spec.chunk - 1) // spec.chunk for a, b in zip(cu, cu[1:]))
    if count > spec.max_chunks:
        raise ValueError("Exceeds precompiled chunk capacity")
    return count


def is_supported(q, k, v, g, beta, initial_state, scale, meta, *, post_norm=False, z=None, weight=None, spec=None):
    spec = spec or Specification()
    key_heads, value_heads = spec.key_heads, spec.value_heads
    if q.device.type != "npu" or any(t.device != q.device for t in [k, v, g, beta, initial_state]):
        return False, "device"
    if any(t.dtype != torch.bfloat16 for t in [q, k, v, beta]) or g.dtype != torch.float32:
        return False, "input_dtype"
    if meta is None or getattr(meta, "head_sharded_pcp", False):
        return False, "metadata_or_PCP"
    cu = getattr(meta, "cu_seqlens_host", None)
    if not isinstance(cu, (tuple, list)) or len(cu) < 2:
        return False, "host_boundaries"
    if cu[0] != 0 or any(a > b for a, b in zip(cu, cu[1:])):
        return False, "invalid_boundaries"
    sequences, tokens = len(cu) - 1, int(cu[-1])
    try:
        validate_boundaries(cu, spec)
    except ValueError:
        return False, "capacity"
    if not isinstance(scale, (int, float)) or not math.isclose(scale, HEAD_DIM**-0.5, rel_tol=1e-7):
        return False, "scale"
    for tensor, heads, dimension in [
        (q, key_heads, HEAD_DIM),
        (k, key_heads, HEAD_DIM),
        (v, value_heads, HEAD_DIM),
        (g, value_heads, None),
        (beta, value_heads, None),
    ]:
        shape = tuple(tensor.shape)
        rank = 3 if dimension else 2
        if len(shape) == rank + 1 and shape[0] == 1:
            shape = shape[1:]
        expected = (tokens, heads, dimension) if dimension else (tokens, heads)
        if shape != expected:
            return False, "heads_or_shape"
        strides = tuple(tensor.stride())[-rank:]
        span = 1 + sum((n - 1) * stride for n, stride in zip(shape, strides))
        if any(stride <= 0 or stride >= 2**31 for stride in strides):
            return False, "stride"
        if dimension and strides[-1] != 1:
            return False, "last_stride"
        if tokens and not 0 < span < 2**31:
            return False, "span"
    if (
        initial_state.dtype != torch.float32
        or not initial_state.is_contiguous()
        or tuple(initial_state.shape) != (sequences, value_heads, HEAD_DIM, HEAD_DIM)
    ):
        return False, "state_contract"
    if post_norm:
        if z is None or weight is None or z.device != q.device or weight.device != q.device:
            return False, "norm_inputs"
        if z.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return False, "norm_dtype"
        shape = tuple(z.shape)
        if len(shape) == 4 and shape[0] == 1:
            shape = shape[1:]
        if shape != (tokens, value_heads, HEAD_DIM) or tuple(weight.shape) != (HEAD_DIM,) or not weight.is_contiguous():
            return False, "norm_shape"
        strides = tuple(z.stride())[-3:]
        span = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
        if strides[-1] != 1 or any(s <= 0 or s >= 2**31 for s in strides) or (tokens and not 0 < span < 2**31):
            return False, "norm_stride"
    return True, "supported"
