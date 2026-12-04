# SPDX-License-Identifier: Apache-2.0
"""Reject stochastic DMTP requests before they reach a running worker."""

from functools import wraps

from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams

_original_validate = SamplingParams.verify


@wraps(_original_validate)
def _verify(self, model_config, speculative_config, structured_outputs_config, tokenizer):
    if getattr(speculative_config, "custom_method", None) == "dmtp" and self.temperature != 0:
        raise VLLMValidationError("DMTP supports greedy decoding only. Set temperature=0.")
    return _original_validate(self, model_config, speculative_config, structured_outputs_config, tokenizer)


SamplingParams.verify = _verify
