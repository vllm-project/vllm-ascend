# SPDX-License-Identifier: Apache-2.0
"""Quantization and safetensors loader for the Ascend GLM-5.4 image."""


def register() -> None:
    # Delay framework imports until vLLM has selected the platform.
    from vllm.platforms import current_platform

    if current_platform.device_type == "npu":
        from .plugin import register_backend

        register_backend()
