# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from typing import Any

from vllm import platforms
from vllm.v1.executor import abstract as executor

_upstream_check_worker_profile_kwargs = executor._check_worker_profile_kwargs


def _check_worker_profile_kwargs(worker_cls: str, kwargs: dict[str, Any]) -> None:
    _upstream_check_worker_profile_kwargs(worker_cls, kwargs)
    if "profiler_kwargs" in kwargs and platforms.current_platform.device_type == "npu":
        from vllm_ascend.profiler.torch_npu_profiler import get_with_stack_override

        get_with_stack_override(kwargs["profiler_kwargs"])


executor._check_worker_profile_kwargs = _check_worker_profile_kwargs
