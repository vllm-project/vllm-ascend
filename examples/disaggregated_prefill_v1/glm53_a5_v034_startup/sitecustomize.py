# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Opt-in GLM-5.3 Decode startup workaround for A5 on v0.34."""

import os
import sys
from dataclasses import replace

try:
    from vllm_ascend.device import hardware_profile as profile
    from vllm_ascend.device.device_config import is_950

    if not is_950():
        raise RuntimeError("This startup workaround requires an A5 build")

    original = profile.get_current_hardware_profile()
    profile._CURRENT_HARDWARE_PROFILE = replace(original, moe_comm_policy=profile.MoECommPolicy.ALLGATHER)
    if profile.get_current_hardware_profile().moe_comm_policy is not profile.MoECommPolicy.ALLGATHER:
        raise RuntimeError("AllGather policy is not active")

    print(
        f"[glm53-compat] pid={os.getpid()} MoE policy={original.moe_comm_policy.name}->ALLGATHER",
        file=sys.stderr,
        flush=True,
    )
except Exception as error:
    # Python would otherwise report a sitecustomize exception and keep starting.
    raise SystemExit(f"Failed to apply GLM AllGather compatibility: {error}") from error
