# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import Qwen2Tokenizer, Qwen3_5Tokenizer, TokenizersBackend
from vllm import envs
from vllm.tokenizers import hf

from vllm_ascend.patch.platform.patch_fastokens import _patch_fastokens


@pytest.mark.parametrize("modelscope,fastokens", [(False, False), (False, True), (True, False)])
def test_disabled(monkeypatch, modelscope, fastokens):
    monkeypatch.setattr(envs, "VLLM_USE_MODELSCOPE", modelscope)
    monkeypatch.setattr(envs, "VLLM_USE_FASTOKENS", fastokens)
    original = hf.get_cached_tokenizer
    _patch_fastokens()
    assert hf.get_cached_tokenizer is original


class DerivedQwenTokenizer(Qwen3_5Tokenizer):
    pass


@pytest.mark.parametrize(
    "cls,native,expected_swaps",
    [
        (Qwen2Tokenizer, True, 1),
        (Qwen3_5Tokenizer, True, 1),
        (DerivedQwenTokenizer, True, 1),
        (DerivedQwenTokenizer, False, 0),
        (TokenizersBackend, True, 0),
        (SimpleNamespace, True, 0),
        (SimpleNamespace, False, 0),
    ],
)
def test_backend_before_cache(monkeypatch, cls, native, expected_swaps):
    # Only the class and backend are relevant to the pre-cache check.
    tokenizer = cls.__new__(cls)
    original = Tokenizer(BPE()) if native else object()
    tokenizer._tokenizer = original
    shim = object()

    def swap(tok, shim_cls):
        assert tok is tokenizer
        assert shim_cls is shim
        tok._tokenizer = shim

    spy = Mock(side_effect=swap)
    monkeypatch.setitem(sys.modules, "fastokens", SimpleNamespace(_swap_backend=spy, _ConfiguredTokenizerShim=shim))
    monkeypatch.setattr(envs, "VLLM_USE_MODELSCOPE", True)
    monkeypatch.setattr(envs, "VLLM_USE_FASTOKENS", True)
    monkeypatch.setattr(hf, "get_cached_tokenizer", lambda tokenizer: tokenizer._tokenizer)
    _patch_fastokens()
    wrapped = hf.get_cached_tokenizer
    _patch_fastokens()
    assert hf.get_cached_tokenizer is wrapped
    for _ in range(2):
        assert hf.get_cached_tokenizer(tokenizer) is (shim if expected_swaps else original)
    assert spy.call_count == expected_swaps
