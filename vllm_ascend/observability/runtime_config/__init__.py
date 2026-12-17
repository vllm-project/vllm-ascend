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

"""Runtime control plane (``runtime_config.json``).

Package façade: :class:`RuntimeConfig`, path helpers, and
``additional_config`` bootstrap via :func:`build_runtime_config_from_additional`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm_ascend.observability.runtime_config.config import (
        RuntimeConfig,
        resolve_runtime_config_path,
        resolve_runtime_report_dir,
    )

_LAZY_CONFIG_EXPORTS = ("RuntimeConfig", "resolve_runtime_config_path", "resolve_runtime_report_dir")


def __getattr__(name: str) -> Any:
    """Lazily re-export ``config.py`` names (PEP 562).

    The previous eager ``from ...config import RuntimeConfig, ...`` pulled
    ``config.py`` — and transitively ``_defaults`` → ``detector_catalog`` →
    every detector — into ANY import of this package, including a detector
    module importing the dependency-free ``_constants`` leaf. That made
    detector modules impossible to import directly as a process's first
    ``vllm_ascend`` module (circular import: the catalog re-imported the
    partially-initialized detector). Deferring the config import to first
    attribute access keeps the public façade intact while breaking the cycle.
    """
    if name in _LAZY_CONFIG_EXPORTS:
        from vllm_ascend.observability.runtime_config import config as _config

        # Cache in globals() so __getattr__ runs only once per name (PEP 562
        # convention): repeated attribute access and runtime introspection
        # tools (typing.get_type_hints) go through the plain module dict.
        val = getattr(_config, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


# Keys consumed here; must be stripped before AscendConfig pydantic construction.
ADDITIONAL_CONFIG_STRIP_KEYS: frozenset[str] = frozenset(
    {
        "runtime_config",
        "runtime_config_path",
        "runtime_config_hot_reload",
        "runtime_report_dir",
        "runtime_dump_dir",
    }
)


def _parse_hot_reload(raw: Any) -> bool:
    """Coerce ``runtime_config_hot_reload`` to bool (default false)."""
    if raw is None:
        return False
    if isinstance(raw, bool):
        return raw
    # Accept 0/1 ints from JSON-ish configs; reject other numbers (old interval).
    if isinstance(raw, int) and raw in (0, 1):
        return bool(raw)
    raise ValueError(
        "additional_config.runtime_config_hot_reload must be a bool "
        f"(true enables hot-reload at a fixed 3s interval), got {raw!r}."
    )


@dataclass(frozen=True)
class RuntimeConfigBootstrap:
    """AscendConfig fields derived from ``additional_config`` runtime_* keys."""

    path: str | None
    hot_reload: bool
    runtime_config: RuntimeConfig


def build_runtime_config_from_additional(additional_config: dict[str, Any]) -> RuntimeConfigBootstrap:
    """Validate runtime_* keys, construct :class:`RuntimeConfig`, start non-worker reload."""
    raw_path = additional_config.get("runtime_config_path")
    if raw_path is not None and not isinstance(raw_path, str):
        raise ValueError(f"additional_config.runtime_config_path must be a string, got {type(raw_path).__name__}.")

    hot_reload = _parse_hot_reload(additional_config.get("runtime_config_hot_reload"))

    raw_overlay = additional_config.get("runtime_config")
    if raw_overlay is not None and not isinstance(raw_overlay, dict):
        raise ValueError(f"additional_config.runtime_config must be a dict, got {type(raw_overlay).__name__}.")

    raw_report_dir = additional_config.get("runtime_report_dir")
    if raw_report_dir is not None and not isinstance(raw_report_dir, str):
        raise ValueError(f"additional_config.runtime_report_dir must be a string, got {type(raw_report_dir).__name__}.")

    raw_dump_dir = additional_config.get("runtime_dump_dir")
    if raw_dump_dir is not None and not isinstance(raw_dump_dir, str):
        raise ValueError(f"additional_config.runtime_dump_dir must be a string, got {type(raw_dump_dir).__name__}.")

    # Deferred to call time (see __getattr__ docstring): importing config.py
    # at module level would re-create the detector import cycle.
    from vllm_ascend.observability.runtime_config.config import RuntimeConfig as _RuntimeConfig

    runtime_cfg = _RuntimeConfig(
        raw_path,
        report_dir=raw_report_dir,
        hot_reload=hot_reload,
        ensure_file=False,
        dump_dir=raw_dump_dir,
        startup_overlay=raw_overlay,
    )
    runtime_cfg.apply_ascend_log_level()
    runtime_cfg.apply_metric_level()
    runtime_cfg.start_non_worker_background_reload()
    return RuntimeConfigBootstrap(
        path=raw_path,
        hot_reload=hot_reload,
        runtime_config=runtime_cfg,
    )


__all__ = [
    "ADDITIONAL_CONFIG_STRIP_KEYS",
    "RuntimeConfig",
    "RuntimeConfigBootstrap",
    "build_runtime_config_from_additional",
    "resolve_runtime_config_path",
    "resolve_runtime_report_dir",
]
