# SPDX-License-Identifier: Apache-2.0
"""Limit only the ByteLevel decode stream's initial context on safe boundaries."""

import json
import os
from copy import copy
from functools import lru_cache, wraps


@lru_cache(maxsize=4)
def _fast_bytelevel(tokenizer):
    if type(tokenizer).__module__.split(".")[0] != "fastokens":
        return False
    try:
        return json.loads(tokenizer.to_str()).get("decoder", {}).get("type") == "ByteLevel"
    except (AttributeError, ValueError, TypeError, RuntimeError):
        return False


def tail(tokenizer, ids, skip):
    if ids is None or len(ids) <= 16:
        return ids
    from tokenizers.decoders import ByteLevel

    try:
        supported = type(getattr(tokenizer, "decoder", None)) is ByteLevel or _fast_bytelevel(tokenizer)
    except TypeError:  # Custom wrappers may not be hashable.
        return ids
    if not supported:
        return ids
    suffix = ids[-16:]
    if not isinstance(suffix, list):
        suffix = suffix.tolist() if hasattr(suffix, "tolist") else list(suffix)
    try:
        text = tokenizer.decode(suffix, skip_special_tokens=skip)
    except (ValueError, TypeError, OverflowError, RuntimeError):
        return ids
    # A complete character separates the remaining UTF-8 state from the
    # discarded prefix. Preserve native recovery for ambiguous tails.
    if not text or "\ufffd" in text:
        return ids
    return suffix


def install():
    if os.getenv("ASCEND_BYTELEVEL_SUFFIX") != "1":
        return
    from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer as Fast

    original = Fast.__init__
    if getattr(original, "_ascend_suffix", False):
        return

    @wraps(original)
    def init(self, tokenizer, request):
        ids = request.prompt_token_ids
        suffix = tail(tokenizer._tokenizer, ids, request.sampling_params.skip_special_tokens)
        if suffix is not ids:
            request = copy(request)
            request.prompt_token_ids = suffix
        original(self, tokenizer, request)

    init._ascend_suffix = True
    Fast.__init__ = init
