#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Allow Engram host table sharing across PCP replicas."""

import importlib.util
from collections.abc import Callable
from copy import copy
from functools import wraps

# Older vLLM builds have no Engram config to patch.
if importlib.util.find_spec("vllm.config.engram") is not None:
    from vllm.config.engram import EngramConfig
    from vllm.config.parallel import ParallelConfig

    # TODO: Remove once supported vLLM versions handle dp_shared_memory for Ascend PCP peers
    # (https://github.com/vllm-project/vllm/pull/61554 adds separate opt-in PCP sharing).
    def _with_pcp_peers(method: Callable[..., None], *, sharing: bool | None) -> Callable[..., None]:
        @wraps(method)
        def wrapped(self: EngramConfig, parallel_config: ParallelConfig, *args, **kwargs) -> None:
            if (
                getattr(self, "dp_shared_memory", None) is sharing
                and parallel_config.data_parallel_size == 1
                and parallel_config.prefill_context_parallel_size > 1
            ):
                parallel_config = copy(parallel_config)
                parallel_config.data_parallel_size = parallel_config.prefill_context_parallel_size
            method(self, parallel_config, *args, **kwargs)

        return wrapped

    EngramConfig.verify_parallel_config = _with_pcp_peers(EngramConfig.verify_parallel_config, sharing=True)

    _upstream_resolve = getattr(EngramConfig, "resolve_dp_shared_memory", None)
    if _upstream_resolve is not None:
        EngramConfig.resolve_dp_shared_memory = _with_pcp_peers(_upstream_resolve, sharing=None)
