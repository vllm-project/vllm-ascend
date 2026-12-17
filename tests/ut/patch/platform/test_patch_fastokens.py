# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from transformers import TokenizersBackend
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


@pytest.mark.parametrize(
    "kind,native,expected_swaps",
    [
        ("base", True, 1),
        ("subclass", True, 1),
        ("subclass", False, 0),
        ("custom", True, 0),
        ("custom", False, 0),
    ],
)
def test_backend_before_cache(monkeypatch, kind, native, expected_swaps):
    class DerivedTokenizer(TokenizersBackend):
        pass

    if kind == "custom":
        tokenizer = SimpleNamespace()
    else:
        cls = DerivedTokenizer if kind == "subclass" else TokenizersBackend
        tokenizer = cls(tokenizer_object=Tokenizer(BPE()))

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
