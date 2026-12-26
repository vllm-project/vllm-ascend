#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""vLLM 0.30 fast-add compatibility: kv_hints probe and safe fallback.

vLLM 0.34 moved per-request hints to ``EngineCoreRequest.kv_hints`` and added
``external_req_id``. On older stacks (e.g. vLLM 0.30 used by the 0.30.0
vllm-ascend stack) those fields do not exist, so forwarding ``kv_hints`` from
an offline fast-add path raises or silently changes the numerical path.
This module probes the installed vLLM once and drops unsupported ``kv_hints``
so callers fall back to the standard request path with identical semantics.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, NamedTuple

import vllm_ascend.envs as envs_ascend

logger = logging.getLogger(__name__)

__all__ = [
    "FastAddCaps",
    "drop_unsupported_kv_hints",
    "fast_add_capabilities",
    "install_fast_add_compat",
    "kv_hints_supported",
    "resolve_owner_loop_enabled",
]

_REQUIRED_REQUEST_FIELDS = ("kv_hints", "external_req_id")
_REQUIRED_SAMPLING_FIELDS = ("watermarking",)


class FastAddCaps(NamedTuple):
    """Process-cached fast-add capability probe result."""

    ok: bool
    reason: str = ""
    version: str = ""
    fields: tuple[str, ...] = ()


def _vllm_version() -> str:
    try:
        import vllm  # noqa: PLC0415

        return str(getattr(vllm, "__version__", ""))
    except Exception:  # noqa: BLE001
        return ""


def _struct_fields(cls: Any) -> set[str]:
    fields = set(getattr(cls, "__annotations__", {}) or {})
    dataclass_fields = getattr(cls, "__dataclass_fields__", None)
    if dataclass_fields:
        fields.update(dataclass_fields)
    slots = getattr(cls, "__slots__", ())
    if isinstance(slots, str):
        fields.add(slots)
    else:
        fields.update(slots or ())
    return fields


@lru_cache(maxsize=1)
def _probe_fast_add() -> FastAddCaps:
    version = _vllm_version()
    try:
        from vllm.sampling_params import SamplingParams  # noqa: PLC0415
        from vllm.v1.engine.core import EngineCoreRequest  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001 - old vLLM / partial install
        return FastAddCaps(False, f"vllm request types unavailable: {exc}", version)

    request_fields = _struct_fields(EngineCoreRequest)
    sampling_fields = _struct_fields(SamplingParams)
    missing = [name for name in _REQUIRED_REQUEST_FIELDS if name not in request_fields]
    missing += [name for name in _REQUIRED_SAMPLING_FIELDS if name not in sampling_fields]
    if missing:
        return FastAddCaps(
            False,
            f"vLLM {version or 'unknown'} lacks fast-add fields: {', '.join(missing)}",
            version,
            tuple(sorted(request_fields & set(_REQUIRED_REQUEST_FIELDS))),
        )
    return FastAddCaps(
        True,
        "ok",
        version,
        tuple(sorted(request_fields & set(_REQUIRED_REQUEST_FIELDS))),
    )


def fast_add_capabilities(force: bool = False) -> FastAddCaps:
    """Return cached fast-add capability probe; ``force=True`` re-probes."""
    if force:
        _probe_fast_add.cache_clear()
    return _probe_fast_add()


def kv_hints_supported() -> bool:
    return fast_add_capabilities().ok


def drop_unsupported_kv_hints(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop ``kv_hints`` when the installed vLLM cannot consume it.

    Callers that build ``add_request`` kwargs for fast-add should pass them
    through this helper: supported stacks keep the original kwargs untouched,
    older stacks fall back to the standard path (and log the reason once).
    """
    if "kv_hints" not in kwargs:
        return kwargs
    caps = fast_add_capabilities()
    if caps.ok:
        return kwargs
    safe = dict(kwargs)
    safe.pop("kv_hints", None)
    logger.warning("[fast-add] fallback to standard request path: %s", caps.reason)
    return safe


def install_fast_add_compat() -> bool:
    """Wrap ``LLMEngine.add_request`` to drop unsupported ``kv_hints``.

    Returns ``True`` when a wrapper was installed, ``False`` when the running
    vLLM already supports ``kv_hints`` or the engine class cannot be imported.
    """
    if kv_hints_supported():
        return False
    try:
        from vllm.v1.engine.llm_engine import LLMEngine  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        return False
    original = getattr(LLMEngine, "add_request", None)
    if original is None or getattr(original, "_ascend_fast_add_compat", False):
        return False

    def add_request(self, *args, **kwargs):
        return original(self, *args, **drop_unsupported_kv_hints(kwargs))

    add_request._ascend_fast_add_compat = True  # type: ignore[attr-defined]
    LLMEngine.add_request = add_request  # type: ignore[method-assign]
    return True


def resolve_owner_loop_enabled(engine_type_name: str, env_value: str | bool | None = None) -> bool:
    """Resolve the owner-loop switch before any engine-type branch.

    ``owner_loop_on`` must be initialized unconditionally; evaluating it only
    inside the static-engine branch leaves S1/S2 paths (e.g. VllmBatchingEngine)
    referencing an unbound local. Default to ``False`` and only enable for the
    static engine when the env switch is truthy.
    """
    raw = envs_ascend.VLLM_ASCEND_OWNER_LOOP if env_value is None else env_value
    if isinstance(raw, bool):
        enabled = raw
    else:
        enabled = str(raw).strip().lower() not in ("", "0", "false", "no")
    owner_loop_on = False
    if engine_type_name == "TextStaticEngine" and enabled:
        owner_loop_on = True
    return owner_loop_on


install_fast_add_compat()
