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
# This file is a part of the vllm-ascend project.
#

"""Build model-specific pattern-repeat lookup tables from a ByteLevel BPE tokenizer."""

import json

import numpy as np

SEP = -1
# words a no-progress reasoning loop keeps returning to (normalised form: lower-case, alphanumeric only); chosen before
# calibration from the v3.5 rule's description of such loops ("Hmm ...", "Wait, ...") and their Chinese counterparts
MARKERS = {
    "wait",
    "hmm",
    "alternatively",
    "actually",
    "maybe",
    "perhaps",
    "but",
    "however",
    "reconsider",
    "again",
    "no",
    "ok",
    "okay",
    "let",
    "不过",
    "或者",
    "等等",
    "嗯",
    "但是",
    "可能",
    "再",
    "重新",
    "还是",
    "对吗",
}


def _byte_decoder():
    """inverse of GPT-2 bytes_to_unicode (byte-level BPE alphabet -> byte)"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def build_tables(tokenizer_json, *, model_vocab_size: int, think_end: int = -1):
    from tokenizers import Tokenizer  # type: ignore[import-untyped]
    from tokenizers.models import BPE  # type: ignore[import-untyped]

    tk = Tokenizer.from_file(tokenizer_json)
    with open(tokenizer_json, encoding="utf-8") as source:
        definition = json.load(source)
        special = {a["id"] for a in definition.get("added_tokens", []) if a.get("special")}

    def has_byte_level(node):
        if isinstance(node, dict):
            return node.get("type") == "ByteLevel" or any(has_byte_level(v) for v in node.values())
        if isinstance(node, list):
            return any(has_byte_level(v) for v in node)
        return False

    if not isinstance(tk.model, BPE) or not has_byte_level(definition.get("decoder")):
        raise ValueError("Pattern table builder supports ByteLevel BPE tokenizer.json only")
    # Added tokens may have sparse IDs; the sampling head can also have
    # padding rows beyond the last tokenizer ID. Leave both kinds of holes
    # at the separator defaults, so native still counts each raw token.
    tokenizer_span = max(tk.get_vocab(with_added_tokens=True).values(), default=-1) + 1
    size = max(tokenizer_span, model_vocab_size)
    if not 0 < size <= 2**31:
        raise ValueError("pattern vocabulary must have a non-empty int32 token ID range")
    if think_end >= 0 and (think_end >= tokenizer_span or tk.id_to_token(think_end) is None):
        raise ValueError("think_end is outside the mapped tokenizer vocabulary")
    bd = _byte_decoder()
    norm: np.ndarray = np.full(size, SEP, np.int32)
    chars: np.ndarray = np.zeros(size, np.int16)
    ws: np.ndarray = np.zeros(size, np.int16)
    run_char: np.ndarray = np.full(size, -1, np.int32)
    marker: np.ndarray = np.zeros(size, bool)
    sentence_end: np.ndarray = np.zeros(size, bool)
    ids: dict[str | tuple[str, int | str], int] = {}  # normalized content -> ID (0 unused)
    for i in range(tokenizer_span):
        piece = tk.id_to_token(i)
        if piece is None:
            continue
        if i in special:
            norm[i] = ids.setdefault(("special", i), len(ids) + 1)
            chars[i] = len(piece)
            continue
        # ByteLevel maps this prefix to an ASCII space and leaves ASCII
        # letters and digits unchanged.
        leading_space = piece.startswith("Ġ")
        word = piece[1:] if leading_space else piece
        if word.isascii() and word.isalnum():
            chars[i] = min(len(piece), 32767)
            ws[i] = int(leading_space)
            if not leading_space and word == word[0] * len(word):
                run_char[i] = ord(word[0])
            key = word.lower()
            norm[i] = ids.setdefault(key, len(ids) + 1)
            marker[i] = key in MARKERS
            continue
        try:
            s = bytes(bd[c] for c in piece).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            norm[i] = ids.setdefault(("bytes", piece), len(ids) + 1)  # partial UTF-8: opaque, same bytes = same id
            chars[i] = 1
            continue
        chars[i] = min(len(s), 32767)
        sentence_end[i] = any(c in ".?!。？！\n" for c in s)
        ws[i] = min(sum(c.isspace() for c in s), 32767)
        if s and not s[0].isspace() and s == s[0] * len(s):
            run_char[i] = ord(s[0])
        key = "".join(c for c in s.lower() if c.isalnum())
        if key:
            norm[i] = ids.setdefault(key, len(ids) + 1)
            marker[i] = key in MARKERS
    return {
        "norm": norm,
        "chars": chars,
        "ws": ws,
        "run_char": run_char,
        "marker": marker,
        "sentence_end": sentence_end,
    }
