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


def apply_fastokens_len_contract_patch() -> None:
    """Patch ``TokenizersBackend.__len__`` once per process. The original
    implementation and the per-shape probe cache live in this closure, so
    the patch introduces no module-level mutable globals."""
    from transformers import TokenizersBackend

    if getattr(TokenizersBackend.__len__, "_fastokens_len_contract", False):
        return

    orig_len = TokenizersBackend.__len__
    # tokenizer instance id -> (instance, len-contract value). Holding the
    # instance keeps id() stable across lookups.
    contract_cache: dict[int, tuple[Any, int]] = {}

    def _fastokens_len(self) -> int:
        inner = getattr(self, "_tokenizer", None)
        if inner is None:
            return orig_len(self)

        # ``__module__`` can be missing or None on C-extension and
        # dynamically generated types; guard instead of indexing it.
        module = getattr(type(inner), "__module__", None) or ""
        if (
            not module.startswith("fastokens")
            or not hasattr(inner, "get_vocab_size")
            or not hasattr(inner, "id_to_token")
        ):
            return orig_len(self)

        # The released shim ignores ``with_added_tokens``: both flags return
        # the same capacity number, so it cannot be split into base/added
        # and the reported size cannot be trusted. Derive the contract from
        # the ids the backend actually exposes: len() counts up to the
        # highest id that ``id_to_token()`` can resolve, which is what the
        # transformers contract means and what a checkpoint's
        # engram_compressed_vocab_size was derived from. Normally only a
        # handful of trailing ids are unreachable, so the downward scan is
        # short; the result is cached per instance.
        reported = inner.get_vocab_size(with_added_tokens=True)
        cache_key = id(inner)
        if cache_key not in contract_cache:
            max_reachable = None
            for token_id in range(reported - 1, -1, -1):
                if inner.id_to_token(token_id) is not None:
                    max_reachable = token_id
                    break
            contract = reported if max_reachable is None else max_reachable + 1
            contract_cache[cache_key] = (inner, contract)
            if contract != reported:
                logger.info(
                    "fastokens shim reports len=%d with unreachable trailing "
                    "ids; restoring the transformers len() contract to %d",
                    reported,
                    contract,
                )
        return contract_cache[cache_key][1]

    # Assigning an attribute to a plain Callable needs an ignore for mypy.
    _fastokens_len._fastokens_len_contract = True  # type: ignore[attr-defined]
    TokenizersBackend.__len__ = _fastokens_len
    logger.info("Applied fastokens len() contract patch.")


apply_fastokens_len_contract_patch()
