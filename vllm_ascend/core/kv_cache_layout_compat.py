# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Canonical classification of KV cache layouts by transfer semantics.

Upstream ``KVCacheLayout`` lists physical stride orders
(``LBHNC`` / ``LBNHC`` / ``BLHNC`` / ``BLNHC`` / ...). Transfer layers and
attention kernels only care about one question: *is the KV head an
independent axis?* When it is, Mooncake / shared-pool transfers can slice
blocks per head; when it is token-major, heads are interleaved inside each
token row and per-head transfers are impossible.

Historically each call site hand-rolled this membership test as
``layout in ("LBHNC", "HND", "BLHNC")``, which drifted (one site forgot
``BLHNC``) and made the equivalence class hard to audit. This module is
the single source of truth for that test.
"""

from vllm.v1.kv_cache_layout import KVCacheLayout

# Head is an independent axis. Covers:
#   - upstream enum members LBHNC and BLHNC (layer-outermost vs block-outermost)
#   - legacy strings "HND" (alias of LBHNC) and "NHD"-style tokens that some
#     connectors still hand back
_HEAD_MAJOR_NAMES = frozenset({"LBHNC", "BLHNC", "HND"})


def is_head_major(layout: str | KVCacheLayout | None) -> bool:
    """Return True when the layout keeps KV heads as an independent axis.

    Accepts a ``KVCacheLayout`` member, its name string, or the legacy
    ``"HND"`` / ``"NHD"`` aliases. Returns False for ``None`` and for any
    token-major layout.
    """
    if layout is None:
        return False
    name = getattr(layout, "name", layout)
    return name in _HEAD_MAJOR_NAMES
