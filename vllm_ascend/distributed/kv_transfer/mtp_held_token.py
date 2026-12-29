# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Internal producer continuation for a truncated target-dependent MTP prompt."""

from copy import copy

MTP_HELD_TOKEN_KEY = "_ascend_mtp_held_token"


def preserve_mtp_held_token(request) -> None:
    """Keep the known continuation without extending target prefill progress."""
    if request.prompt_token_ids is None:
        raise ValueError("MTP PD truncation requires a token-ID prompt")
    params = copy(request.sampling_params)
    if params is None:
        raise ValueError("MTP PD truncation requires sampling parameters")
    extras = dict(params.extra_args or {})
    if MTP_HELD_TOKEN_KEY in extras:
        raise ValueError("reserved MTP held-token request field already supplied")
    extras[MTP_HELD_TOKEN_KEY] = {
        "token_id": request.prompt_token_ids[-1],
        "boundary": request.num_prompt_tokens - 1,
    }
    params.extra_args = extras
    request.sampling_params = params


def read_mtp_held_token(new_req_data, vocab_size: int) -> tuple[int, int]:
    """Validate worker admission; zero boundary means no producer override."""
    params = new_req_data.sampling_params
    extras = params.extra_args if params is not None else None
    value = (extras or {}).get(MTP_HELD_TOKEN_KEY)
    if value is None:
        return 0, 0
    if not isinstance(value, dict) or set(value) != {"token_id", "boundary"}:
        raise ValueError("invalid MTP held-token producer metadata")
    token, boundary = value["token_id"], value["boundary"]
    if type(token) is not int or not 0 <= token < vocab_size:
        raise ValueError("invalid MTP held-token vocabulary ID")
    if type(boundary) is not int or boundary < 1 or boundary != new_req_data.prompt_len:
        raise ValueError("MTP held-token boundary must equal the truncated prompt length")
    return token, boundary
