# SPDX-License-Identifier: Apache-2.0
"""Encode NOVA-KV keys and VQ values directly into paged decode storage."""

from vllm.triton_utils import tl, triton

from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import head_transform


def prepare_encoder(codec):
    if not hasattr(codec, "_encoder_books"):
        codec._encoder_books = codec._books_float.transpose(-1, -2).contiguous()
        codec._encoder_vbooks = codec._vbooks_float.transpose(-1, -2).contiguous()


@triton.jit
def _encode_write(
    K,
    V,
    BOOK,
    NORM,
    VBOOK,
    VNORM,
    TOKEN_SLOTS,
    KEY_ADDR,
    VALUE_ADDR,
    SCALE_ADDR,
    H: tl.constexpr,
    PAGE: tl.constexpr,
    KS: tl.constexpr,
    SS: tl.constexpr,
    Q: tl.constexpr,
):
    rh, group_tile = tl.program_id(0), tl.program_id(1)
    token, head = rh // H, rh % H
    slot = tl.load(TOKEN_SLOTS + token).to(tl.int64)
    valid = slot >= 0
    if valid:
        dim = tl.arange(0, 256)
        groups = group_tile * Q + tl.arange(0, Q)
        c = tl.arange(0, 256)
        comp = tl.arange(0, 4)
        k = tl.load(K + rh * 256 + dim)
        rho = tl.maximum(tl.sqrt(tl.sum(k * k, 0) * (1 / 256.0)), 1e-8)
        row = tl.load(K + rh * 256 + groups[:, None] * 4 + comp[None, :]) / rho
        lookup = tl.load(
            BOOK + ((head * 64 + groups[:, None, None]) * 4 + comp[None, :, None]) * 256 + c[None, None, :]
        )
        dot = tl.sum(lookup * row[:, :, None], 1)
        norm = tl.load(NORM + (head * 64 + groups[:, None]) * 256 + c[None, :])
        distance = tl.sum(row * row, 1)[:, None] + norm - 2.0 * dot
        code = tl.argmin(distance, 1, tie_break_left=True)
        v = tl.load(V + rh * 256 + dim)
        step = tl.maximum(tl.sqrt(tl.sum(v * v, 0) * (1 / 256.0)), 1e-8)
        vrow = tl.load(V + rh * 256 + groups[:, None] * 4 + comp[None, :]) / step
        vlookup = tl.load(
            VBOOK + ((head * 64 + groups[:, None, None]) * 4 + comp[None, :, None]) * 256 + c[None, None, :]
        )
        vdot = tl.sum(vlookup * vrow[:, :, None], 1)
        vnorm = tl.load(VNORM + (head * 64 + groups[:, None]) * 256 + c[None, :])
        vdist = tl.sum(vrow * vrow, 1)[:, None] + vnorm - 2.0 * vdot
        packed = tl.argmin(vdist, 1, tie_break_left=True)
        page, offset = slot // PAGE, (slot % PAGE).to(tl.int32)
        key_page = (KEY_ADDR + page * KS).to(tl.pointer_type(tl.uint8))
        value_page = (VALUE_ADDR + page * KS).to(tl.pointer_type(tl.uint8))
        dst = (head * 64 + groups) * PAGE + offset
        tl.store(key_page + dst, code)
        tl.store(value_page + dst, packed)
        if group_tile == 0:
            scale_page = (SCALE_ADDR + page * (SS * 2)).to(tl.pointer_type(tl.bfloat16))
            scales = scale_page + head * 3 * PAGE + offset
            tl.store(scales, rho)
            tl.store(scales + PAGE, step)
            tl.store(scales + 2 * PAGE, 0.0)


def encode_and_store_decode_kv(key, value, codec, views, slots, groups=4):
    rows, heads, dim = key.shape
    if dim != 256 or rows > 4 or value.shape != key.shape or groups not in (1, 2, 4, 8):
        raise ValueError("NOVA-KV decode cache encoding expects up to four tokens and D256")
    if slots.numel() != rows or not slots.is_contiguous():
        raise ValueError("NOVA-KV requires one contiguous slot per token")
    if not hasattr(codec, "_encoder_books"):
        raise RuntimeError("prepare encoder before launching")
    k = head_transform(key.float() - codec.key_mean, codec.key_transform).contiguous()
    v = head_transform(value, codec.value_transform).contiguous()
    kc, vc, sc = views
    _encode_write[(rows * heads, 64 // groups)](
        k,
        v,
        codec._encoder_books,
        codec._book_norms,
        codec._encoder_vbooks,
        codec._vbook_norms,
        slots,
        kc.data_ptr(),
        vc.data_ptr(),
        sc.data_ptr(),
        heads,
        kc.shape[-1],
        kc.stride(0),
        sc.stride(0),
        groups,
        compile_mode="simd",
        num_stages=1,
        enable_fp_fusion=False,
        enable_auto_bind_sub_block=False,
    )
