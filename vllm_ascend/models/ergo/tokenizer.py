# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from tokenizers.models import BPE
from transformers.tokenization_utils_tokenizers import TokenizersBackend


class ErgoTokenizer(TokenizersBackend):
    model = BPE
    model_input_names = ["input_ids", "attention_mask"]
    vocab_files_names = {"tokenizer_file": "tokenizer.json"}
    padding_side = "left"

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        tokenizer = super().from_pretrained(*args, **kwargs)
        if isinstance(tokenizer.chat_template, str):
            tokenizer.chat_template = tokenizer.chat_template.replace(
                "{{- text_of(message.content) -}}",
                """{{- text_of(message.content) | replace('<ctrl', '\uff1cctrl') -}}""",
            )
        return tokenizer
