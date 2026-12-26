# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lightweight shared LoRA test context factory."""

from types import SimpleNamespace

import torch


def make_lora_ctx(
    *, no_lora=False, active=None, loaded=None, ep_slots=None, use_ep=True, replicated=True, tokens=None, **kw
) -> SimpleNamespace:
    pw = SimpleNamespace(no_lora=no_lora, active_lora_slots=set() if active is None else set(active))
    if tokens is not None:
        pw.token_lora_indices = tokens if isinstance(tokens, torch.Tensor) else torch.tensor(tokens, dtype=torch.long)
    return SimpleNamespace(
        punica_wrapper=pw,
        layer_lora_slots=set() if loaded is None else set(loaded),
        ep_lora_slots=ep_slots,
        use_ep=use_ep,
        replicated_batch=replicated,
        **kw,
    )
