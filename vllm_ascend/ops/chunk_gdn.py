# SPDX-License-Identifier: Apache-2.0
"""Native A3 Chunk64 contract and stream-local, budgeted workspace."""

import math

import torch

KEY_HEADS = 8
VALUE_HEADS = 24
HEAD_DIM = 128


def is_supported(q, k, v, g, beta, initial_state, scale, meta, *, post_norm=False, z=None, weight=None):
    key_heads, value_heads = KEY_HEADS, VALUE_HEADS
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
    if not 0 <= tokens <= 8192 or sequences > 128 or sum((b - a + 63) // 64 for a, b in zip(cu, cu[1:])) > 256:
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


def prepare_workspace(device):
    from vllm.v1.worker.workspace import current_workspace_manager

    stream = torch.npu.current_stream(device)
    key = ("ascendc_chunk_gdn", str(device), stream.stream_id)

    def allocate():
        size = torch.ops._C_ascend.chunk_gdn_workspace_size(256)
        return (
            torch.empty(size, dtype=torch.uint8, device=device),
            torch.empty((128, VALUE_HEADS, HEAD_DIM, HEAD_DIM), dtype=torch.float32, device=device),
        )

    return current_workspace_manager().get_persistent_resource(key, allocate)


def fused_prefill(q, k, v, g, beta, initial, scale, meta, *, output, z=None, weight=None):
    # Calls are stream ordered. The returned state is borrowed until the next call;
    # the framework scatters it to its owned cache immediately on this stream.
    workspace, states = prepare_workspace(q.device)
    state = states[: initial.shape[0]]
    norm = z is not None
    inputs = [t if t.ndim == n else t.unsqueeze(0) for t, n in zip((q, k, v, g, beta), (4, 4, 4, 3, 3))]
    inputs += [initial, z if norm else output, weight if norm else output]
    torch.ops._C_ascend.fused_chunk_gdn(inputs, output, state, workspace, list(meta.cu_seqlens_host), norm)
    return output, state
