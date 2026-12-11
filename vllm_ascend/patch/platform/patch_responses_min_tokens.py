# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Backport vllm-project/vllm#71191 for the 0.34 Responses API."""

from functools import wraps

from pydantic.fields import FieldInfo
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.sampling_params import SamplingParams

if "min_tokens" not in ResponsesRequest.model_fields:
    # Keep the same model object used by the Responses server and its OpenAPI schema.
    ResponsesRequest.model_fields["min_tokens"] = FieldInfo(annotation=int, default=0)
    ResponsesRequest.model_rebuild(force=True)
    ResponsesRequest.field_names = None

    _original_to_sampling_params = ResponsesRequest.to_sampling_params

    @wraps(_original_to_sampling_params)
    def _to_sampling_params(
        self: ResponsesRequest, default_max_tokens: int, default_sampling_params: dict | None = None
    ) -> SamplingParams:
        params = _original_to_sampling_params(self, default_max_tokens, default_sampling_params)
        if self.min_tokens != 0:
            params.min_tokens = self.min_tokens
            # Run the native checks against the effective per-request output budget.
            params._verify_args()
        return params

    ResponsesRequest.to_sampling_params = _to_sampling_params
