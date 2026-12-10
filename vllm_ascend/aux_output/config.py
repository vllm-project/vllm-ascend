#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
"""Environment configuration for shared-object auxiliary outputs."""

from __future__ import annotations

import os
from dataclasses import dataclass

_ENV_STORE = "VLLM_ASCEND_AUX_OBJECT_STORE"
_ENV_PREFIX = "VLLM_ASCEND_AUX_OBJECT_PREFIX"
_DEFAULT_PREFIX = "aux"


@dataclass(frozen=True)
class AuxObjectStoreConfig:
    """Where the engine writes auxiliary-output objects and manifests."""

    root: str
    prefix: str

    @property
    def base(self) -> str:
        return os.path.join(self.root, self.prefix)

    @classmethod
    def from_env(cls) -> AuxObjectStoreConfig | None:
        root = os.environ.get(_ENV_STORE)
        if not root:
            return None
        prefix = os.environ.get(_ENV_PREFIX, _DEFAULT_PREFIX)
        if not prefix or prefix in (".", "..") or "/" in prefix or "\\" in prefix:
            raise ValueError(f"{_ENV_PREFIX} must be one non-empty path segment, got {prefix!r}")
        return cls(root=os.path.abspath(root), prefix=prefix)
