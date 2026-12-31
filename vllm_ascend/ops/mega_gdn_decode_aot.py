# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Read-only AOT package and API discovery for FlashInfer MegaGDN decode (#181)."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

MEGA_GDN_DECODE_GEOMETRIES = frozenset({(2048, 16, 32), (2048, 8, 16), (2560, 16, 48), (2560, 8, 24)})


def get_mega_gdn_decode_op() -> Callable[..., Any] | None:
    try:
        from flashinfer.qwen import mega_gdn_decode
    except Exception:
        return None
    return mega_gdn_decode if callable(mega_gdn_decode) else None


def supports_gate_activation(op: Callable[..., Any] | None = None) -> bool:
    target = get_mega_gdn_decode_op() if op is None else op
    try:
        return target is not None and "gate_activation" in inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False


def find_mega_gdn_decode_aot_package(
    search_paths: Iterable[str | Path] | None = None, *, target_soc: str = "Ascend910C"
) -> Path | None:
    if search_paths is None:
        try:
            from flashinfer.jit.discovery import op_package_search_paths

            search_paths = op_package_search_paths()
        except Exception:
            return None
    for root in (Path(p) for p in search_paths if Path(p).is_dir()):
        if (root / "op-package.json").is_file() or (root / "manifest.json").is_file():
            pkgs = [root / "op-package.json"]
        else:
            pkgs = [c / "op-package.json" for c in sorted(root.iterdir()) if c.is_dir() and not c.name.startswith(".")]
        for pkg in (p for p in pkgs if p.is_file()):
            try:
                data = json.loads(pkg.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            rec = data.get("recipe") if isinstance(data, dict) else None
            if isinstance(rec, dict):
                tag = f"{rec.get('recipe_id', '')}:{rec.get('kernel_id', '')}:{rec.get('package_op_type', '')}"
                api_lib = data.get("api_library")
                lib_ok = isinstance(api_lib, str) and bool(api_lib.strip()) and (pkg.parent / api_lib).is_file()
                a3_cu = target_soc == "Ascend910C" and data.get("compute_unit") == "ascend910_93"
                if ("mega_gdn_decode" in tag or "MegaGdnDecode" in tag) and lib_ok:
                    if rec.get("target_soc") == target_soc or a3_cu:
                        return pkg
    return None


@lru_cache(maxsize=1)
def _aot_ready() -> bool:
    return get_mega_gdn_decode_op() is not None and find_mega_gdn_decode_aot_package() is not None


def is_mega_gdn_decode_available(vllm_config: Any = None) -> bool:
    if not get_current_hardware_profile().supports(HardwareCapability.FLASHINFER_MEGA_GDN):
        return False
    t = getattr(vllm_config, "kv_transfer_config", None)
    is_p = bool(getattr(t, "is_kv_producer", False)) and not bool(getattr(t, "is_kv_consumer", False))
    if t is not None and (getattr(t, "kv_role", None) == "kv_producer" or is_p):
        logger.debug("Skipping FlashInfer MegaGDN decode on prefill-only node.")
        return False
    return _aot_ready()
