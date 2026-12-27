# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ascend Qwen4 exports."""

from importlib import import_module

__all__ = [
    "AscendQwen4ExpForCausalLM",
    "AscendQwen4ExpForConditionalGeneration",
    "AscendQwen4ExpMTP",
    "AscendQwen4ExpModel",
    "AscendQwen4ExpMultiTokenPredictor",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = ".mtp" if name in ("AscendQwen4ExpMTP", "AscendQwen4ExpMultiTokenPredictor") else ".model"
    return getattr(import_module(module, __name__), name)


CACHE_REUSE_MODEL_TYPES = ("qwen4_exp", "qwen4_exp_text")


def get_cache_reuse_policy():
    from .cache_reuse import QWEN4_EXP_CACHE_REUSE_POLICY

    return QWEN4_EXP_CACHE_REUSE_POLICY
