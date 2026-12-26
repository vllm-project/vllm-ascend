# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Shared metaserver HTTP timeout and URL validation helpers for KV P2P connectors."""

from __future__ import annotations

from typing import Any

import httpx
from vllm import envs


class InvalidMetaserverURLError(ValueError):
    """Raised when a metaserver endpoint URL is missing, malformed, or not HTTP(S)."""


def build_metaserver_timeout() -> httpx.Timeout:
    """Build the bounded HTTP timeout shared by KV P2P metaserver clients."""
    return httpx.Timeout(
        envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
        connect=envs.VLLM_MOONCAKE_CONNECTOR_TIMEOUT,
    )


def validate_metaserver_url(url: Any) -> str:
    """Validate that a metaserver URL is an absolute HTTP(S) URL with a non-empty host."""
    if not isinstance(url, str):
        raise InvalidMetaserverURLError("Metaserver URL is missing or is not a string")
    try:
        parsed_url = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise InvalidMetaserverURLError("Metaserver requires an absolute HTTP(S) URL") from exc
    if parsed_url.scheme not in ("http", "https") or not parsed_url.host:
        raise InvalidMetaserverURLError("Metaserver requires an absolute HTTP(S) URL")
    return url
