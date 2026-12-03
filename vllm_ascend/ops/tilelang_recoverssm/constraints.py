# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile-time tensor capabilities; no model names or TP configuration."""


def validate_geometry(platform, hk, hv, key_dim, value_dim, window, state_dtype):
    if platform not in ("a3", "a5"):
        raise ValueError("TileLang GDN requires Ascend A3 or A5")
    if (key_dim, value_dim) != (128, 128):
        raise ValueError("TileLang GDN requires K=V=128")
    if hk < 1 or hv < 1 or hv % hk or hv // hk > 16:
        raise ValueError("TileLang GDN requires integral GQA in [1, 16]")
    if state_dtype not in ("float32", "bfloat16") or not 1 <= window <= 32:
        raise ValueError("Unsupported GDN state precision or replay window")
    if platform == "a3" and (state_dtype != "float32" or window != 4 or hv > 32):
        raise ValueError("A3 TileLang requires FP32 state, window=4 and at most 32 value heads")
