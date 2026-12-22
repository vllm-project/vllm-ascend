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
from copy import copy
from dataclasses import replace
from functools import wraps

# Older vLLM builds have no Engram config to patch.
if importlib.util.find_spec("vllm.config.engram") is not None:
    from vllm.config.engram import EngramConfig

    # TODO: Remove the saved verifier, wrapper and assignment below once the
    # verified vLLM revision includes https://github.com/vllm-project/vllm/pull/70177.
    # Track this separately from the PCP/config adapters: https://github.com/vllm-project/vllm-ascend/issues/25860.
    _verify_model_config = EngramConfig.verify_model_config

    def verify_model_config(self, model_config):
        # Older verified vLLM revisions reject HY4 shared host tables.
        # Validate a copy to bypass only Flash's unsupported-sharing check:
        # the actual config keeps sharing enabled and every other check still runs.
        if (
            getattr(model_config, "architecture", None)
            in {"HYV4FlashForCausalLM", "HYV4FlashVLForConditionalGeneration"}
            and self.cpu_offload
            and self.dp_shared_memory
        ):
            return _verify_model_config(replace(self, dp_shared_memory=False), model_config)
        # Other architectures and private/device tables use upstream unchanged.
        return _verify_model_config(self, model_config)

    EngramConfig.verify_model_config = verify_model_config

    # TODO: Remove once upstream counts PCP replicas for shared Engram tables.
    _verify_parallel_config = EngramConfig.verify_parallel_config

    @wraps(_verify_parallel_config)
    def verify_parallel_config(self, parallel_config) -> None:
        if (
            self.dp_shared_memory
            and parallel_config.data_parallel_size == 1
            and parallel_config.prefill_context_parallel_size > 1
        ):
            # Only the verifier needs to count PCP replicas as sharing peers.
            parallel_config = copy(parallel_config)
            parallel_config.data_parallel_size = parallel_config.prefill_context_parallel_size
        return _verify_parallel_config(self, parallel_config)

    EngramConfig.verify_parallel_config = verify_parallel_config

    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import has_deepseek_v41_engram, normalize_engram_config

    _resolve_engram_config = VllmConfig._resolve_and_verify_engram_config

    @wraps(_resolve_engram_config)
    def resolve_engram_config(self):
        normalize_engram_config(self)
        # Upstream only counts DP peers when it resolves an omitted sharing option.
        parallel = self.parallel_config
        if (
            parallel.data_parallel_size == 1
            and parallel.prefill_context_parallel_size > 1
            and has_deepseek_v41_engram(self)
        ):
            engram = self.engram_config
            if engram is None:
                self.engram_config = EngramConfig(dp_shared_memory=True)
            elif engram.cpu_offload and engram.dp_shared_memory is None:
                self.engram_config = replace(engram, dp_shared_memory=True)
        return _resolve_engram_config(self)

    # Remove this adapter once upstream handles unified input and PCP sharing defaults.
    VllmConfig._resolve_and_verify_engram_config = resolve_engram_config
