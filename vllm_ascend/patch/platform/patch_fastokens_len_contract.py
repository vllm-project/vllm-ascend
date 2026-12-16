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

"""Restore the transformers ``len()`` contract under the fastokens shim.

With ``VLLM_USE_FASTOKENS=1`` the fastokens shim replaces the Rust backend
of every HF fast tokenizer loaded afterwards. Its
``get_vocab_size(with_added_tokens=True)`` reports capacity semantics
(``base + all added tokens``, without deduplicating added tokens whose ids
fall inside the base vocab) instead of the transformers contract (only
added tokens reachable past the base vocab). ``len(tokenizer)`` then
exceeds the reachable token space, and ids past the end decode to ``""``
with ``id_to_token() == None``.

Downstream consumers that iterate ``range(len(tokenizer))`` — notably the
Engram compressed vocab map — key those unreachable ids and fail the
``engram_compressed_vocab_size`` startup check (observed as
"built 99093 ... config expects 99092" on DeepSeek-V4.1-Flash, active only
when the shim is applied before model construction, e.g. on a PD decode
node).

Restore the contract at the transformers boundary: for shim backends,
``len(tokenizer)`` counts only ids reachable via ``id_to_token()``. Native
``tokenizers`` backends are passed through untouched, so behavior is
identical when fastokens is not installed or not enabled.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)

_orig_len: Any = None
# (base_vocab, reported_len) -> reachable added-token count. The probe
# walks the reported-but-unreachable id range once per tokenizer shape.
_reachable_cache: dict[tuple[int, int], int] = {}


def _fastokens_len(self) -> int:
    inner = getattr(self, "_tokenizer", None)
    if (
        inner is None
        or not type(inner).__module__.startswith("fastokens")
        or not hasattr(inner, "get_vocab_size")
    ):
        # Native tokenizers backend (or anything we do not recognize):
        # keep the transformers implementation untouched.
        return _orig_len(self)

    base = inner.get_vocab_size(with_added_tokens=False)
    reported = inner.get_vocab_size(with_added_tokens=True)
    if reported <= base:
        return reported

    cache_key = (base, reported)
    if cache_key not in _reachable_cache:
        reachable = sum(
            1
            for token_id in range(base, reported)
            if inner.id_to_token(token_id) is not None
        )
        _reachable_cache[cache_key] = reachable
        logger.info(
            "fastokens shim reports len=%d with %d unreachable trailing "
            "ids; restoring the transformers len() contract to %d",
            reported,
            reported - base - reachable,
            base + reachable,
        )
    return base + _reachable_cache[cache_key]


def apply_fastokens_len_contract_patch() -> None:
    global _orig_len
    from transformers import TokenizersBackend

    if getattr(TokenizersBackend.__len__, "_fastokens_len_contract", False):
        return
    _orig_len = TokenizersBackend.__len__
    _fastokens_len._fastokens_len_contract = True
    TokenizersBackend.__len__ = _fastokens_len
    logger.info("Applied fastokens len() contract patch.")


apply_fastokens_len_contract_patch()
