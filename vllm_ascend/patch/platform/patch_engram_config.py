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

"""Allow Engram host table sharing across PCP replicas and Qwen4 MoE PLE config."""

import importlib.util

# Older vLLM builds have no Engram config to patch.
if importlib.util.find_spec("vllm.config.engram") is not None:
    from vllm.config import engram as vllm_engram
    from vllm.config.engram import EngramConfig

    # TODO: Remove once all supported vLLM versions include
    # Qwen4MoeForConditionalGeneration in _NGRAM_LAYER_FIELDS (vllm#71659).
    ngram_layer_fields = getattr(vllm_engram, "_NGRAM_LAYER_FIELDS", None)
    if isinstance(ngram_layer_fields, dict):
        ngram_layer_fields.setdefault("Qwen4MoeForConditionalGeneration", "ple_layer_ids")

    # TODO: Remove this override once all supported vLLM versions natively
    # support Engram PCP, including DP x PCP groups and parallel validation.
    def verify_parallel_config(self, parallel_config) -> None:
        """Reject unsupported embedding parallel topologies."""
        if self.dp_shared_memory:
            if parallel_config.data_parallel_size <= 1 and parallel_config.prefill_context_parallel_size <= 1:
                raise ValueError(
                    "dp_shared_memory requires data_parallel_size > 1 or prefill_context_parallel_size > 1."
                )
            if parallel_config.enable_elastic_ep:
                raise ValueError("dp_shared_memory is not supported with elastic EP.")
        if self.embedding_across_dp and parallel_config.data_parallel_size > 1 and parallel_config.enable_elastic_ep:
            raise ValueError("Engram embedding_across_dp is not supported with elastic EP yet.")

    EngramConfig.verify_parallel_config = verify_parallel_config
