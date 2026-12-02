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

"""Vendored rare_chars (rc4) algorithm package for Runtime Guard.

Provenance: adapted from
https://github.com/RinshannKaihou/self_evolving_inference_detector
(package v35_detector 0.4.0; research commit 5118334 for rc4).
Upstream license must be verified Apache-2.0-compatible before merge;
record the result here when confirmed.

Doc references kept verbatim inside vendored sources (``DESIGN.md §17``
/ ``§24``, ``runs/explore/rc3_report.md`` / ``rc4_report.md``) point at
the upstream repository, not this tree.

Frozen artifacts and SHA-256 (enforced by
tests/ut/runtime_guard/test_rare_artifacts_hashes.py):
  tables/rare_gb.npz  a8a3e40fe7ba9764292c71c9099cab207f488741ad226ce30864a3408f7af018
  rare.json           a7e3a3a7060e5713d0a9e132d809939ad861687f30555d0f104ee45073088222
  rare_feed_native.c  c85a5bb29be6b3e83b3247f398e45064f835aafa89c8d9175a7b66be52045320
"""

from __future__ import annotations

import os

from .rare import RareDetector
from .rare_batch import RareRowBatch
from .result import Result

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
TABLES_DIR = os.path.join(PKG_DIR, "tables")
CONFIG_RARE = os.path.join(PKG_DIR, "rare.json")

from .rare_vocab import (  # noqa: E402
    build_from_token_bytes,
    build_from_tokenizer,
    register as register_rare_table,
    resolve_think_end_id,
)

__all__ = [
    "CONFIG_RARE",
    "PKG_DIR",
    "RareDetector",
    "RareRowBatch",
    "Result",
    "TABLES_DIR",
    "build_from_token_bytes",
    "build_from_tokenizer",
    "register_rare_table",
    "resolve_think_end_id",
]
