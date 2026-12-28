# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Find individual wheel assets without importing the FlashMLA dispatcher."""

from importlib.util import find_spec
from pathlib import Path


def find_flashmla_asset(name: str) -> Path | None:
    for package in ("flash_mla_ascend", "vllm_ascend_kernels"):
        spec = find_spec(package)
        if spec is not None and spec.origin is not None:
            asset = Path(spec.origin).parent / name
            if asset.exists():
                return asset
    return None
