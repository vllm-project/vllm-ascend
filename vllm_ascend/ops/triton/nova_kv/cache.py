# SPDX-License-Identifier: Apache-2.0
"""Write NOVA-KV packets to allocator-owned cache pages."""

from vllm.triton_utils import tl, triton


@triton.jit
def _write_planar(
    K,
    V,
    S,
    SLOTS,
    KEY_ADDR,
    VALUE_ADDR,
    SCALE_ADDR,
    H: tl.constexpr,
    PAYLOAD: tl.constexpr,
    PAGE: tl.constexpr,
    CODE_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
):
    row, head = tl.program_id(0), tl.program_id(1)
    slot = tl.load(SLOTS + row)
    if slot >= 0:
        page = (slot // PAGE).to(tl.int64)
        token = (slot % PAGE).to(tl.int32)
        # Form the absolute page address before casting to a pointer. The
        # Ascend strided-store lowering can truncate a large tensor offset.
        key_page = (KEY_ADDR + page * CODE_STRIDE).to(tl.pointer_type(tl.uint8))
        value_page = (VALUE_ADDR + page * CODE_STRIDE).to(tl.pointer_type(tl.uint8))
        scale_page = (SCALE_ADDR + page * (SCALE_STRIDE * 2)).to(tl.pointer_type(tl.bfloat16))
        group = tl.arange(0, PAYLOAD)
        src = (row * H + head) * PAYLOAD + group
        dst = (head * PAYLOAD + group) * PAGE + token
        tl.store(key_page + dst, tl.load(K + src))
        tl.store(value_page + dst, tl.load(V + src))
        component = tl.arange(0, 4)
        scale = tl.load(S + (row * H + head) * 3 + component, component < 3, 0)
        tl.store(scale_page + (head * 3 + component) * PAGE + token, scale, component < 3)


def write_planar_packets(views, slots, key_codes, value_codes, scales):
    key, value, scale_cache = views
    rows, heads, payload = key_codes.shape
    if not all(x.is_contiguous() for x in (slots, key_codes, value_codes, scales)):
        raise ValueError("packet writer requires contiguous encoded input")
    if value_codes.shape != key_codes.shape or scales.shape != (rows, heads, 3):
        raise ValueError("invalid packet component geometry")
    if slots.numel() != rows or key.shape[1:3] != (heads, payload):
        raise ValueError("slots or cache geometry does not match packets")
    if rows:
        _write_planar[(rows, heads)](
            key_codes,
            value_codes,
            scales,
            slots,
            key.data_ptr(),
            value.data_ptr(),
            scale_cache.data_ptr(),
            heads,
            payload,
            key.shape[-1],
            key.stride(0),
            scale_cache.stride(0),
        )
