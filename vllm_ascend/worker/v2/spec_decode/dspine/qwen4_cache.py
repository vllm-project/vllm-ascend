# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Huawei Technologies Co., Ltd.
import torch
from torch import nn

from vllm_ascend.models.qwen4_exp.c8_formats import (
    QSAKVCacheFormat,
    layer_kv_format,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, resolve_qsa_kv_layout


def read_qsa_rows(attn: nn.Module, physical: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fmt = layer_kv_format(attn)
    if fmt not in (QSAKVCacheFormat.BF16, QSAKVCacheFormat.INT8_C8):
        raise NotImplementedError(f"DSpine2 only supports BF16 and INT8 C8 QSA caches, got {fmt.value}.")
    key, value = attn.kv_cache[:2]
    heads, layout = resolve_qsa_kv_layout(key)
    if layout == "PA_BNBD":
        key, value = key.transpose(1, 2), value.transpose(1, 2)
    page = physical // GBSA_PAGE_SIZE
    valid = valid & (page >= 0) & (page < key.shape[0])
    page = page.clamp(0, key.shape[0] - 1)
    token = physical % GBSA_PAGE_SIZE
    k, v = key[page, token], value[page, token]
    if fmt is QSAKVCacheFormat.INT8_C8:
        scale = getattr(getattr(attn, "fa_v", None), "scale", None)
        if not isinstance(scale, torch.Tensor) or scale.shape != (heads, key.shape[-1]):
            raise ValueError("DSpine2 requires processed layer.fa_v.scale per KV channel.")
        if len(attn.kv_cache) < 3 or key.dtype != torch.int8 or value.dtype != torch.int8:
            raise ValueError("DSpine2 requires INT8 K/V with dynamic K scales.")
        # C8 stores K scales in HND order independently of the KV layout.
        scales = attn.kv_cache[2].reshape(key.shape[0], heads, GBSA_PAGE_SIZE)
        ks = scales.transpose(1, 2)[page, token]
        # Promote INT8 against FP32 scales and round only the product.
        k = (k * ks.float()[..., None]).bfloat16()
        v = (v * scale.float()).bfloat16()
    elif key.dtype != torch.bfloat16 or value.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 QSA K/V.")
    mask = ~valid[..., None, None]
    return k.masked_fill_(mask, 0), v.masked_fill_(mask, 0)
