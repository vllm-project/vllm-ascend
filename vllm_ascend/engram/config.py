# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Parse the unified Ascend Engram configuration.

This module owns the first ``--engram-config`` phase: split Ascend-specific
owner options out of the upstream Engram JSON, validate them, and merge them
into ``additional_config["shared_engram"]`` for the existing consumer path.
"""

from __future__ import annotations

import json
import sys
from dataclasses import field
from typing import Any

from pydantic import model_validator
from pydantic_core import ArgsKwargs

from vllm_ascend.config_utils import config

ASCEND_ENGRAM_KEYS = frozenset({"endpoint", "endpoints", "capacity", "library_path", "listen_port", "local_comm_res"})

_ENDPOINT_PORT_MIN = 1
_ENDPOINT_PORT_MAX = 65535
_CAPACITY_MIN = 1
_CAPACITY_MAX = 262144
_ENGRAM_CONFIG_FLAG = "--engram-config"
_DEVICE_BACKENDS = {"A2": "a2", "A3": "a3", "A5": "a5"}


@config
class AscendEngramOptions:
    """Owner-side Engram options accepted under ``--engram-config``."""

    endpoints: list[str] = field(default_factory=list)
    endpoints_provided: bool = field(default=False, repr=False)
    capacity: int | None = None
    library_path: str | None = None
    listen_port: int | None = None
    local_comm_res: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy_endpoint(cls, data: Any) -> Any:
        if isinstance(data, ArgsKwargs):
            if data.kwargs is None:
                return data
            options = dict(data.kwargs)
            normalized = cls._normalize_endpoint_mapping(options)
            return ArgsKwargs(data.args, normalized)
        if isinstance(data, dict):
            return cls._normalize_endpoint_mapping(dict(data))
        return data

    @staticmethod
    def _normalize_endpoint_mapping(options: dict[str, Any]) -> dict[str, Any]:
        if "endpoint" not in options:
            return options
        if "endpoints" in options:
            raise ValueError("set only one of Engram endpoint or endpoints")
        endpoint = options.pop("endpoint")
        if not isinstance(endpoint, str):
            raise ValueError("legacy Engram endpoint must be a single host:port string")
        options["endpoints"] = [endpoint]
        return options

    @model_validator(mode="after")
    def _validate(self):
        seen: set[str] = set()
        for endpoint in self.endpoints:
            host, separator, port = endpoint.rpartition(":")
            if (
                not separator
                or not host
                or not port.isdigit()
                or not _ENDPOINT_PORT_MIN <= int(port) <= _ENDPOINT_PORT_MAX
            ):
                raise ValueError(f"Engram endpoint must be host:port, got {endpoint!r}")
            if endpoint in seen:
                raise ValueError(f"Engram endpoints must be distinct, got duplicate {endpoint!r}")
            seen.add(endpoint)
        if self.capacity is not None and not _CAPACITY_MIN <= self.capacity <= _CAPACITY_MAX:
            raise ValueError(f"Engram capacity must be in [{_CAPACITY_MIN}, {_CAPACITY_MAX}]")
        if self.listen_port is not None and not _ENDPOINT_PORT_MIN <= self.listen_port <= _ENDPOINT_PORT_MAX:
            raise ValueError(f"Engram listen_port must be in [{_ENDPOINT_PORT_MIN}, {_ENDPOINT_PORT_MAX}]")
        if self.listen_port is not None and self.local_comm_res is not None:
            raise ValueError("Engram listen_port and local_comm_res are mutually exclusive")
        return self


def split_engram_options(raw: str) -> tuple[dict[str, Any], AscendEngramOptions | None]:
    """Split Ascend owner options out of one ``--engram-config`` JSON string.

    Unknown keys stay in the upstream mapping so upstream validation rejects
    them with its own error.
    """
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Engram config must be a JSON object")
    present = ASCEND_ENGRAM_KEYS.intersection(data)
    if not present:
        return data, None
    upstream = {key: value for key, value in data.items() if key not in ASCEND_ENGRAM_KEYS}
    options = AscendEngramOptions(**{key: data[key] for key in present})
    options.endpoints_provided = "endpoints" in data or "endpoint" in data
    return upstream, options


def detected_backend() -> str:
    """Return ``a2``/``a3``/``a5`` for the installed Ascend device."""
    from vllm_ascend.device.device_config import get_ascend_device_type

    device = get_ascend_device_type()
    backend = _DEVICE_BACKENDS.get(getattr(device, "name", ""))
    if backend is None:
        raise ValueError(f"Engram requires an A2/A3/A5 device, detected unsupported device {device!r}")
    return backend


_REMOTE_ONLY_FIELDS = ("capacity", "library_path", "listen_port", "local_comm_res")


def merge_shared_engram(
    additional_config: dict | None,
    options: AscendEngramOptions,
    *,
    backend: str | None,
) -> dict:
    """Merge Ascend owner options into ``additional_config["shared_engram"]``.

    Existing values are never overwritten: a differing value is a conflict.
    Empty endpoints keep local storage, so shared-only fields require an owner.
    """
    merged = dict(additional_config or {})
    existing = merged.get("shared_engram")
    if not options.endpoints:
        if options.endpoints_provided and isinstance(existing, dict):
            if existing.get("endpoint") or existing.get("endpoints"):
                raise ValueError("--engram-config endpoints=[] conflicts with additional_config shared_engram owners")
        if any(getattr(options, name) is not None for name in _REMOTE_ONLY_FIELDS):
            raise ValueError("shared Engram options require at least one endpoint")
        return merged
    if backend is None:
        raise ValueError("shared Engram options require a detected backend")

    if existing is None:
        shared: dict[str, Any] = {}
    elif isinstance(existing, dict):
        shared = dict(existing)
    else:
        raise ValueError("additional_config shared_engram must be a mapping")

    legacy_endpoint = shared.pop("endpoint", None)
    if legacy_endpoint is not None:
        if not isinstance(legacy_endpoint, str):
            raise ValueError("additional_config shared Engram endpoint must be a string")
        if "endpoints" in shared and shared["endpoints"] != [legacy_endpoint]:
            raise ValueError("additional_config shared Engram sets both endpoint and endpoints")
        if options.endpoints and [legacy_endpoint] != options.endpoints:
            raise ValueError(
                "shared Engram endpoint/endpoints conflict: additional_config has "
                f"{legacy_endpoint!r}, --engram-config has {options.endpoints!r}"
            )
        shared["endpoints"] = [legacy_endpoint]

    for name in ("endpoints", "capacity", "library_path", "listen_port", "local_comm_res"):
        value = getattr(options, name)
        if value is None:
            continue
        if name in shared and shared[name] != value:
            raise ValueError(
                f"shared Engram {name} conflict: additional_config has {shared[name]!r}, --engram-config has {value!r}"
            )
        shared[name] = value

    existing_backend = shared.get("backend")
    if existing_backend is None:
        shared["backend"] = backend
    elif existing_backend != backend:
        raise ValueError(
            f"shared Engram backend conflict: additional_config has {existing_backend!r}, detected {backend!r}"
        )

    merged["shared_engram"] = shared
    return merged


def _try_split_engram_options(raw: str) -> tuple[Any, AscendEngramOptions | None]:
    try:
        return split_engram_options(raw)
    except json.JSONDecodeError:
        return raw, None
    except ValueError as exc:
        if "JSON object" in str(exc):
            return raw, None
        raise


def _rewrite_engram_config_argv(argv: list[str]) -> tuple[list[str], AscendEngramOptions | None]:
    rewritten: list[str] = []
    options: AscendEngramOptions | None = None
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == _ENGRAM_CONFIG_FLAG and index + 1 < len(argv):
            raw = argv[index + 1]
            remainder, parsed = _try_split_engram_options(raw)
            rewritten.append(token)
            rewritten.append(raw if parsed is None else json.dumps(remainder))
            options = parsed
            index += 2
            continue
        prefix = _ENGRAM_CONFIG_FLAG + "="
        if token.startswith(prefix):
            raw = token[len(prefix) :]
            remainder, parsed = _try_split_engram_options(raw)
            if parsed is None:
                rewritten.append(token)
            else:
                rewritten.append(prefix + json.dumps(remainder))
            options = parsed
            index += 1
            continue
        rewritten.append(token)
        index += 1
    return rewritten, options


def install_engram_config_bridge(parser: Any) -> None:
    """Split Ascend owner options out of ``--engram-config`` before parsing.

    This is a CLI-only bridge for the current phase. The Python API path must
    keep passing the same values through ``additional_config``. The long-term
    fix is an upstream ``EngramConfig.platform_options`` field, after which
    this parser wrapper can be removed.
    """
    if getattr(parser, "_ascend_engram_bridge", False):
        return
    parser._ascend_engram_bridge = True

    for name in ("parse_args", "parse_known_args"):
        original = getattr(parser, name, None)
        if original is None:
            continue

        def wrapper(*args, _original=original, **kwargs):
            if args:
                argv = args[0]
                rest = args[1:]
            else:
                argv = kwargs.pop("args", None)
                rest = ()
            if argv is None:
                argv = sys.argv[1:]
            rewritten, options = _rewrite_engram_config_argv(list(argv))
            result = _original(rewritten, *rest, **kwargs)
            if options is not None:
                namespace = result[0] if isinstance(result, tuple) else result
                engram_config = getattr(namespace, "engram_config", None)
                enabled = (
                    engram_config.get("cpu_offload", True)
                    if isinstance(engram_config, dict)
                    else getattr(engram_config, "cpu_offload", True)
                )
                if options.endpoints and not enabled:
                    raise ValueError("--engram-config endpoints require cpu_offload=true")
                namespace.additional_config = merge_shared_engram(
                    getattr(namespace, "additional_config", None),
                    options,
                    backend=detected_backend() if options.endpoints else None,
                )
            return result

        setattr(parser, name, wrapper)
