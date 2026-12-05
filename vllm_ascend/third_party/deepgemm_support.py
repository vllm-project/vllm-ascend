# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from importlib.util import find_spec

from vllm import envs

from vllm_ascend.device.device_config import is_950


def is_deepgemm_available_on_a5() -> bool:
    """Require the bundled runtime and the active device's 32-Cube tiling."""
    if not envs.VLLM_USE_DEEP_GEMM or not is_950():
        return False

    import torch_npu

    if not torch_npu.npu.is_available():
        return False
    properties = torch_npu.npu.get_device_properties(torch_npu.npu.current_device())
    if getattr(properties, "cube_core_num", None) != 32:
        return False

    if find_spec("vllm_ascend.third_party.deepgemm") is None:
        return False
    from vllm_ascend.third_party.deepgemm import has_bundled_deepgemm

    return has_bundled_deepgemm()
