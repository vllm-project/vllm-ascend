# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in FlashInfer Ascend kernels for Kimi on Ascend 950."""

from functools import cache
from importlib import import_module

from vllm_ascend.device.device_config import is_950


def flashinfer_kimi_enabled(vllm_config, *, require_eager: bool = False) -> bool:
    return (
        (getattr(vllm_config, "additional_config", None) or {}).get("enable_flashinfer_kimi") is True
        and is_950()
        and (not require_eager or vllm_config.model_config.enforce_eager)
    )


@cache
def load_flashinfer_op(module: str, name: str):
    # Import the optional package only when a supported layer requests it.
    return getattr(import_module(f"flashinfer.{module}"), name)
