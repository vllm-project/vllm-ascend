# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from vllm_ascend.core.bytelevel import install, tail


class Shim:
    __module__ = "fastokens"

    def __init__(self, text="hello"):
        self.text = text

    def to_str(self):
        return '{"decoder":{"type":"ByteLevel"}}'

    def decode(self, ids, skip_special_tokens):
        return self.text


@pytest.mark.parametrize("text", ["", "\ufffd", "a\ufffdb"])
def test_ambiguous_suffix_keeps_full_prompt(text):
    ids = list(range(40))
    assert tail(Shim(text), ids, True) is ids


def test_unverified_backend_and_short_prompts():
    ids = list(range(40))
    assert tail(SimpleNamespace(), ids, True) is ids
    assert tail(Shim(), None, False) is None
    short = ids[:16]
    assert tail(Shim(), short, True) is short
    tok = Shim()
    tok.to_str = lambda: '{"decoder":{"type":"Sequence"}}'
    assert tail(tok, ids, True) is ids
    assert tail(Shim(), tuple(ids), False) == ids[-16:]


def test_suffix_never_mutates_engine_request(monkeypatch):
    from vllm.v1.engine import detokenizer

    class Stream:
        def __init__(self, tokenizer, request):
            self.ids = request.prompt_token_ids

    monkeypatch.setattr(detokenizer, "FastIncrementalDetokenizer", Stream)
    monkeypatch.delenv("ASCEND_BYTELEVEL_SUFFIX", raising=False)
    ids = list(range(80))
    req = SimpleNamespace(prompt_token_ids=ids, sampling_params=SimpleNamespace(skip_special_tokens=True))
    tok = SimpleNamespace(_tokenizer=Shim())
    install()
    assert Stream(tok, req).ids is ids
    monkeypatch.setenv("ASCEND_BYTELEVEL_SUFFIX", "1")
    install()
    first = Stream.__init__
    install()
    assert first is Stream.__init__
    assert Stream(tok, req).ids == ids[-16:]
    assert req.prompt_token_ids is ids
