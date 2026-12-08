#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

# mypy: ignore-errors
"""Frozen rare_chars artifact hashes (review D4).

Vendored binaries (rare_gb.npz) and the native feed source ship inside the
tree; these hashes make any silent replacement visible in CI. Intentional
updates must regenerate the table (and the docstring in
``detector/rare/__init__.py``) in the same commit.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from vllm_ascend.observability.runtime_guard.detector.rare import PKG_DIR

RARE_DIR = Path(PKG_DIR)

ARTIFACT_SHA256 = {
    "tables/rare_gb.npz": "a8a3e40fe7ba9764292c71c9099cab207f488741ad226ce30864a3408f7af018",
    # Regenerated when feed_interval moved from runtime_config into the
    # packaged config (review Major 3, option B); rules/model unchanged.
    "rare.json": "5bc176f8dd7149b298431672c6ca99879f752dc3572d26a324a1bb9b7b49d18f",
    "rare_feed_native.c": "c85a5bb29be6b3e83b3247f398e45064f835aafa89c8d9175a7b66be52045320",
}


@pytest.mark.parametrize("rel,want", sorted(ARTIFACT_SHA256.items()))
def test_packaged_artifact_matches_hash(rel: str, want: str):
    path = RARE_DIR / rel
    assert path.is_file(), f"missing vendored artifact {rel}"
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    assert got == want, (
        f"{rel} changed (got {got}); if intentional, regenerate "
        "ARTIFACT_SHA256 and the docstring in detector/rare/__init__.py"
    )


def test_docstring_lists_every_hashed_artifact():
    text = (RARE_DIR / "__init__.py").read_text(encoding="utf-8")
    for want in ARTIFACT_SHA256.values():
        assert want in text, "artifact hashes must be mirrored in the package docstring"
