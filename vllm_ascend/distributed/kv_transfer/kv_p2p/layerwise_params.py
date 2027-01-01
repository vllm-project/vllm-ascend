# SPDX-License-Identifier: Apache-2.0
"""Per-prompt routing for connectors using the layerwise proxy."""

from typing import TYPE_CHECKING, Any

from vllm import envs

if TYPE_CHECKING:
    from vllm.v1.request import Request

BATCH_KV_TRANSFER_PARAMS = "batch_kv_transfer_params"
# InputProcessor.assign_request_id appends a hyphen and eight UUID characters.
_RANDOM_REQUEST_ID_SUFFIX_LENGTH = 9


def get_external_request_id(request_id: str) -> str:
    """Match vLLM even when an external ID ends in a suffix-like string."""
    # A short ID cannot contain a nonempty external ID plus the engine suffix.
    if envs.VLLM_DISABLE_REQUEST_ID_RANDOMIZATION or len(request_id) <= _RANDOM_REQUEST_ID_SUFFIX_LENGTH:
        return request_id
    return request_id[:-_RANDOM_REQUEST_ID_SUFFIX_LENGTH]


def resolve_layerwise_params(request: "Request") -> dict[str, Any] | None:
    """Give each prompt its own mutable transfer state before reading either role."""
    params = request.kv_transfer_params
    if params is None or BATCH_KV_TRANSFER_PARAMS not in params:
        return params
    # Legacy envelopes also carry the first child's destination at the top
    # level. Never use it as a fallback for another prompt.
    batch = params[BATCH_KV_TRANSFER_PARAMS]
    child_id = get_external_request_id(request.request_id)
    child = batch.get(child_id) if isinstance(batch, dict) else None
    if not isinstance(child, dict):
        raise ValueError(f"Missing layerwise transfer parameters for child {child_id!r}")
    decode = child.get("do_remote_decode", False)
    prefill = child.get("do_remote_prefill", False)
    if not isinstance(decode, bool) or not isinstance(prefill, bool) or decode == prefill:
        raise ValueError(f"Invalid layerwise transfer flags for child {child_id!r}")
    request.kv_transfer_params = child.copy()
    return request.kv_transfer_params
