# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Read-only AOT package and API discovery for FlashInfer MegaGDN decode (#181)."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

MEGA_GDN_DECODE_GEOMETRIES = frozenset({(2048, 16, 32), (2048, 8, 16), (2560, 16, 48), (2560, 8, 24)})
_AOT_READY: bool | None = None


def is_prefill_only_node(vllm_config: Any) -> bool:
    t = getattr(vllm_config, "kv_transfer_config", None)
    is_p = bool(getattr(t, "is_kv_producer", False)) and not bool(getattr(t, "is_kv_consumer", False))
    return t is not None and (getattr(t, "kv_role", None) == "kv_producer" or is_p)


def get_mega_gdn_decode_op() -> Callable[..., Any] | None:
    try:
        from flashinfer.qwen import mega_gdn_decode

        return mega_gdn_decode if callable(mega_gdn_decode) else None
    except Exception:
        return None


def supports_gate_activation(op: Callable[..., Any] | None = None) -> bool:
    target = get_mega_gdn_decode_op() if op is None else op
    try:
        return target is not None and "gate_activation" in inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False


def find_mega_gdn_decode_aot_package(
    search_paths: Iterable[str | Path] | None = None, *, target_soc: str = "Ascend910C"
) -> Path | None:
    """Read-only scan for an installed FlashInfer #181 op-package.json."""
    if search_paths is None:
        try:
            from flashinfer.jit.discovery import op_package_search_paths

            search_paths = op_package_search_paths()
        except Exception:
            return None
    for root in (Path(p) for p in search_paths if Path(p).is_dir()):
        pkgs = (root / "op-package.json", *root.glob("*/op-package.json"), *root.glob("*/*/op-package.json"))
        for pkg in (p for p in pkgs if p.is_file()):
            try:
                data = json.loads(pkg.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rec = data.get("recipe") if isinstance(data, dict) else None
            if isinstance(rec, dict):
                tag = f"{rec.get('recipe_id', '')}:{rec.get('kernel_id', '')}:{rec.get('package_op_type', '')}"
                a3_cu = target_soc == "Ascend910C" and data.get("compute_unit") == "ascend910_93"
                lib = data.get("api_library")
                lib_ok = not isinstance(lib, str) or not lib or (pkg.parent / lib).is_file()
                if ("mega_gdn_decode" in tag or "MegaGdnDecode" in tag) and lib_ok:
                    if rec.get("target_soc") == target_soc or a3_cu:
                        return pkg
    return None


def is_mega_gdn_decode_available(vllm_config: Any = None) -> bool:
    global _AOT_READY
    if not get_current_hardware_profile().supports(HardwareCapability.FLASHINFER_MEGA_GDN):
        return False
    if vllm_config is not None and is_prefill_only_node(vllm_config):
        logger.debug("Skipping FlashInfer MegaGDN decode on prefill-only node.")
        return False
    if _AOT_READY is None:
        _AOT_READY = get_mega_gdn_decode_op() is not None and find_mega_gdn_decode_aot_package() is not None
    return _AOT_READY
