# SPDX-License-Identifier: Apache-2.0
"""Expose short-convolution support only for the Ascend BI layer."""

from vllm_ascend.attention.batch_invariant import validate_attention_config
from vllm_ascend.models.qwen4_exp.ple import AscendPLEBackend, AscendPLELayer


class BatchInvariantPLEBackend(AscendPLEBackend):
    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class BatchInvariantPLELayer(AscendPLELayer):
    def __init__(self, config, vllm_config, **kwargs):
        validate_attention_config(vllm_config, "PLE")
        super().__init__(config, vllm_config=vllm_config, **kwargs)

    def get_attn_backend(self) -> type[BatchInvariantPLEBackend]:
        return BatchInvariantPLEBackend


def register(use_batch_invariant_impl):
    @use_batch_invariant_impl("ple")
    def build_ple(config, vllm_config, **kwargs):
        return BatchInvariantPLELayer(config, vllm_config=vllm_config, **kwargs)
