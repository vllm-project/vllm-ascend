# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from transformers.tokenization_utils_tokenizers import TokenizersBackend

from vllm_ascend.models.ergo.tokenizer import ErgoTokenizer


def test_ergo_tokenizer_escapes_control_prefix_in_user_text(monkeypatch):
    tokenizer = SimpleNamespace(chat_template="{{- text_of(message.content) -}}<ctrl0>")
    monkeypatch.setattr(TokenizersBackend, "from_pretrained", classmethod(lambda cls, *a, **kw: tokenizer))

    assert ErgoTokenizer.from_pretrained("ergo").chat_template == (
        "{{- text_of(message.content) | replace('<ctrl', '\uff1cctrl') -}}<ctrl0>"
    )
