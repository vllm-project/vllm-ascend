"""Per-sample text-quality checks: 乱码 / 重复 / 火星文.

Traditional accuracy tools (evalscope, lm_eval) only report scores — a
model that emits a garbled tail, a degenerate repetition loop, or a soup
of rare/undefined Unicode characters still scores the same as a model
that answers cleanly, because the judge looks at the parsed answer. This
module adds a *qualitative* layer on top: it inspects the actual text of
each evaluated sample (the dataset input, the model output, and — when
present — the reasoning / chain-of-thought) and flags three families of
defects, with a human-readable description and a short evidence snippet
that flow into the veriflow report.

Categories
----------
``garbled`` (乱码)
    Encoding corruption / mojibake: U+FFFD replacement characters,
    stray C0/C1 control characters, the classic GBK-mishap sequences
    (``锟斤拷`` / ``烫烫烫`` / ``屯屯屯``), the Latin-1-leak ``Ã©``-style
    patterns, Unicode noncharacters and unpaired surrogates.
``weird`` (火星文)
    Rare / unexpected characters: Private-Use-Area codepoints, CJK
    radicals / Zhuyin / Yijing / Tangut / CJK-Ext-B+ blocks, and an
    excessive amount of combining marks (Zalgo-style stacking) or
    variation selectors. These signal tokenizer/vocab or template
    damage rather than a wrong answer.
``repetition`` (重复)
    Degenerate generation: a single character repeated in a long run, a
    short unit looping many times (``abcabcabc…`` / ``你好你好你好…``), a
    long block/sentence echoed repeatedly (e.g. the whole question
    replayed), or many identical lines.
``special`` (协议/特殊标记)
    Leakage of special / protocol tokens into the delivered text:
    vocabulary placeholders (``<unk>`` / ``<pad>`` / ``[MASK]`` …) and
    chat-template control / boundary markers (``<think>`` /
    ``<|im_start|>`` / ``<|endoftext|>`` / ``[INST]`` …).

Design notes
------------
* Pure standard library (``re`` / ``unicodedata``) — no new dependency.
* Detection is heuristic and deliberately conservative; every threshold
  is a module-level constant so it is easy to tune. The checks are
  **report-only**: they never change a case's PASS/FAIL verdict.
* ``detect_text`` is a pure function over a string; the
  :class:`TextQualityCollector` aggregates it across the samples of one
  evaluation case (one instance per source: input / output / reasoning).
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = [
    "GARBLED", "REPETITION", "WEIRD", "SPECIAL", "CATEGORY_LABELS",
    "SOURCE_LABELS", "Finding", "detect_text", "TextQualityCollector",
    "format_summary_zh",
]

# Category ids (stable machine keys) + their Chinese labels for the report.
GARBLED = "garbled"
REPETITION = "repetition"
WEIRD = "weird"
SPECIAL = "special"
CATEGORY_LABELS = {
    GARBLED: "乱码",
    REPETITION: "重复",
    WEIRD: "火星文/异常字符",
    SPECIAL: "协议/特殊标记",
}

# --------------------------------------------------------------------------- #
# Thresholds (all overridable by the caller / easy to tune)
# --------------------------------------------------------------------------- #
# -- garbled --
# U+FFFD is emitted by lenient decoders for every undecodable byte.
REPLACEMENT_CHAR = "\ufffd"
# Control characters that ARE expected in normal text.
_CTRL_ALLOWED = frozenset("\t\n\r")
# Classic mojibake markers. The first three are the canonical GBK/UTF-8
# mishaps Chinese users call 乱码; the rest are Latin-1-as-UTF-8 leaks of
# accented letters / smart quotes (each occurrence is a strong signal).
_MOJIBAKE_MARKERS = (
    "锟斤拷", "烫烫烫", "屯屯屯",
    "ï¿½", "Ã©", "Ã¨", "Ã¤", "Ã¶", "Ã¼", "Ã±", "Ã¡", "Ã­",
    "â€™", "â€œ", "â€", "â€“", "â€”", "â€¦",
    "ã€", "ã\x81", "ã\x82",
)

# -- repetition -- (calibrated "medium sensitivity": tuned down from the
# first, deliberately conservative pass so short/early loops are caught too)
CHAR_RUN_MIN = 10          # identical chars in a row (also the min text len)
PERIOD_MIN = 4             # loop repeats before it counts
PERIOD_MAX = 64            # longest unit length searched for a loop
PERIOD_RATIO = 0.85        # share of positions that must stay in period
PERIOD_SCAN_CHARS = 2500   # only scan this many trailing chars for loops
                           # (an un-stopped decode keeps looping to the end,
                           # so the tail suffices; keeps large evals cheap)
LINE_MIN = 5               # lines needed before line-repetition counts
LINE_UNIQUE_RATIO = 0.40   # distinct-lines / total-lines below this = looped
# Long-block echo: a tail block of this many chars appearing >= MIN_REPS
# times catches a repeated long sentence / whole question (the short-period
# loop check above cannot see a >PERIOD_MAX-char unit). Cheap: str.count is
# C-level. NOTE there is deliberately NO "low character diversity" rule —
# long CJK text legitimately has few distinct characters (a normal 3400-char
# Chinese answer uses ~200, ratio ~0.06), so that heuristic false-positives
# on ordinary output.
REPEAT_BLOCK_SIZES = (32, 64, 128, 256)
REPEAT_BLOCK_MIN_REPS = 3

# -- weird (火星文) --
# The rare-block / noncharacter check (private use, CJK radicals, Zhuyin,
# …) is safe to keep sensitive: those codepoints essentially never occur
# in legitimate output, so 2 hits (or >1% of a ≥20-char text) is enough.
# Combining marks / variation selectors stay conservative on purpose —
# emoji sequences legitimately carry VS16 and some scripts legitimately
# stack combining marks, so lowering those would false-positive.
COMBINING_MIN = 8          # combining marks before it looks like Zalgo
COMBINING_RATIO = 0.25
VS_MIN = 8                 # variation selectors before it looks abnormal
WEIRD_MIN = 2              # rare-block chars before flagging
WEIRD_RATIO = 0.01
WEIRD_RATIO_MIN_LEN = 20

# Rare / unexpected Unicode blocks treated as 火星文-ish when they appear
# in bulk. (start, end, label) — half-open-ish, both ends inclusive.
_RARE_BLOCKS = (
    (0xE000, 0xF8FF, "私用区"),
    (0xF0000, 0xFFFFD, "私用区(补充)"),
    (0x100000, 0x10FFFD, "私用区(补充)"),
    (0x2E80, 0x2EFF, "CJK部首补充"),
    (0x2F00, 0x2FDF, "康熙部首"),
    (0x2FF0, 0x2FFF, "汉字结构描述符"),
    (0x3100, 0x312F, "注音符号"),
    (0x31A0, 0x31BF, "注音扩展"),
    (0x4DC0, 0x4DFF, "易经卦象"),
    (0xA000, 0xA4CF, "彝文"),
    (0x17000, 0x187FF, "西夏文"),
    (0x20000, 0x2FA1F, "CJK扩展B+"),
)

# -- special / protocol markers (协议/特殊标记) --
# Curated tokens whose appearance in the DELIVERED text is an outright
# leak. Kept explicit (not a broad <word> regex) so code/HTML output
# (e.g. <div>, <br>) does not false-positive; pipe-delimited tokens are
# covered generically by _SPECIAL_PATTERNS below. Grouped by kind:
#   语义占位标记 / 协议控制标记 / 内容边界标记
_PLACEHOLDER_MARKERS = (
    # 词表 / 语义占位标记
    "<unk>", "<pad>", "<mask>", "<s>", "</s>",
    "[UNK]", "[PAD]", "[MASK]", "[CLS]", "[SEP]", "[BOS]", "[EOS]",
)
_PROTOCOL_MARKERS = (
    # 对话 / 推理 / 工具 协议控制标记
    "<think>", "<｜end▁of▁thinking｜>", "<thinking>", "</thinking>",
    "[INST]", "[/INST]", "<<SYS>>", "<</SYS>>",
    "<start_of_turn>", "<end_of_turn>",
    "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
    "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|eot_id|>",
    "<|start_header_id|>", "<|end_header_id|>",
    "<|user|>", "<|assistant|>", "<|system|>", "<|end|>", "<|start|>",
    "<|channel|>", "<|message|>", "<|constrain|>", "<|python_tag|>",
    "<|file_separator|>",
)
_BOUNDARY_MARKERS = (
    # 内容边界标记
    "<|endofprompt|>", "<sep>", "<cls>",
    "<|begin_of_text|>", "<|end_of_text|>",
)
_SPECIAL_MARKERS = (
    _PLACEHOLDER_MARKERS + _PROTOCOL_MARKERS + _BOUNDARY_MARKERS
)
# Generic pipe-delimited special tokens — ASCII <|...|> and the full-width
# <｜...｜> spelling used by DeepSeek-style templates.
_SPECIAL_PATTERNS = (
    re.compile(r"<\|[^|<>\s]{1,40}\|>"),
    re.compile(r"<｜[^｜<>\s]{1,40}｜>"),
)


@dataclass
class Finding:
    """One detected defect in one text."""

    category: str                 # garbled | repetition | weird
    detail: str                   # human-readable Chinese description
    evidence: str = ""            # short snippet illustrating the defect

    def as_dict(self) -> dict:
        return {"category": self.category, "detail": self.detail,
                "evidence": self.evidence}


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def _is_noncharacter(cp: int) -> bool:
    """Unicode noncharacters (U+FDD0..FDEF + every U+xxFFFE/xxFFFF)."""
    return (0xFDD0 <= cp <= 0xFDEF) or (cp & 0xFFFE) == 0xFFFE


def _is_private_use(cp: int) -> bool:
    return ((0xE000 <= cp <= 0xF8FF)
            or (0xF0000 <= cp <= 0xFFFFD)
            or (0x100000 <= cp <= 0x10FFFD))


def _is_variation_selector(cp: int) -> bool:
    return (0xFE00 <= cp <= 0xFE0F) or (0xE0100 <= cp <= 0xE01EF)


def _rare_block_label(cp: int) -> Optional[str]:
    for start, end, label in _RARE_BLOCKS:
        if start <= cp <= end:
            return label
    return None


def _snippet_around(text: str, needle: str, width: int = 20) -> str:
    """A short ``…context…`` window around the first ``needle`` occurrence."""
    i = text.find(needle)
    if i < 0:
        return ""
    a, b = max(0, i - width), min(len(text), i + len(needle) + width)
    return text[a:b].replace("\n", "\\n").replace("\r", "\\r")


def _escape_odd(s: str) -> str:
    """Render invisible/odd characters as ``\\uXXXX`` so they survive in
    a report (Private-Use chars print as blank boxes otherwise)."""
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if cat in ("Cc", "Cf", "Co", "Cs", "Cn") or cat.startswith("M"):
            out.append(f"\\u{ord(ch):04x}")
        else:
            out.append(ch)
    return "".join(out)


def _max_char_run(text: str) -> tuple[str, int]:
    """Longest run of one identical (non-space) character: ``("哈", 340)``."""
    best_ch, best_len = "", 0
    cur_ch, cur_len = "", 0
    for ch in text:
        if ch == cur_ch and not ch.isspace():
            cur_len += 1
        else:
            cur_ch, cur_len = ch, 1
        if cur_len > best_len and not ch.isspace():
            best_ch, best_len = ch, cur_len
    return best_ch, best_len


def _periodic(text: str) -> Optional[tuple[int, int, float]]:
    """Smallest ``(period, repeats, ratio)`` for a looping text, else None.

    A text is *periodic with period p* when ``text[i] == text[i+p]`` holds
    for almost every position (ratio >= PERIOD_RATIO) and the unit repeats
    at least PERIOD_MIN times. Catches both ``abcabcabc…`` (p=3) and
    ``你好你好你好…`` (p=2); a single repeated char is p=1.
    """
    n = len(text)
    max_p = min(PERIOD_MAX, n // PERIOD_MIN)
    for p in range(1, max_p + 1):
        denom = n - p
        if denom <= 0:
            continue
        budget = int(denom * (1.0 - PERIOD_RATIO))
        # Cheap prefix reject first: a genuine loop is in-period from the
        # very start, so if the first ~64 positions already break the
        # period, skip this p without the full scan (normal text is
        # rejected here, which is the dominant cost on large evals).
        probe = min(denom, 64)
        probe_budget = int(probe * (1.0 - PERIOD_RATIO)) + 2
        mismatches = 0
        for i in range(denom):
            if text[i] != text[i + p]:
                mismatches += 1
                if mismatches > budget or (i < probe
                                           and mismatches > probe_budget):
                    break
        else:
            return p, n // p, 1.0 - mismatches / denom
    return None


def _repeated_tail_block(text: str) -> Optional[tuple[int, int]]:
    """``(block_size, occurrences)`` of a long tail block repeated >=
    REPEAT_BLOCK_MIN_REPS times, else None.

    A period longer than PERIOD_MAX (a repeated long sentence / a whole
    question the model echoes) is invisible to :func:`_periodic`; this
    catches it by asking whether the trailing ``w`` chars recur. Only a
    few candidate sizes are tried, each one ``str.count`` (C-level), so it
    stays cheap even on megabyte outputs.
    """
    for w in REPEAT_BLOCK_SIZES:
        if len(text) < w * REPEAT_BLOCK_MIN_REPS:
            continue
        tail = text[-w:]
        if not tail.strip():
            continue
        count = text.count(tail)
        if count >= REPEAT_BLOCK_MIN_REPS:
            return w, count
    return None


# --------------------------------------------------------------------------- #
# Per-category detectors
# --------------------------------------------------------------------------- #
def _detect_garbled(text: str) -> Optional[Finding]:
    reasons: list[str] = []
    evidence: list[str] = []

    repl = text.count(REPLACEMENT_CHAR)
    if repl:
        reasons.append(f"含 {repl} 个替换字符(U+FFFD ‘�’)")
        evidence.append(_snippet_around(text, REPLACEMENT_CHAR))

    ctrl = [ch for ch in text
            if (ord(ch) < 0x20 and ch not in _CTRL_ALLOWED)
            or 0x7F <= ord(ch) <= 0x9F]
    if ctrl:
        reasons.append(f"含 {len(ctrl)} 个不可打印控制字符")
        evidence.append(" ".join(repr(c) for c in ctrl[:8]))

    for marker in _MOJIBAKE_MARKERS:
        cnt = text.count(marker)
        if cnt:
            reasons.append(f"含典型乱码片段 “{marker}” ×{cnt}")
            evidence.append(_snippet_around(text, marker))

    nonchars = [ch for ch in text if _is_noncharacter(ord(ch))]
    if nonchars:
        reasons.append(f"含 {len(nonchars)} 个非法/保留码位(Unicode 非字符)")

    if not reasons:
        return None
    return Finding(GARBLED, "；".join(reasons),
                   " | ".join(e for e in evidence if e)[:300])


def _detect_weird(text: str) -> Optional[Finding]:
    rare_hits: dict[str, int] = defaultdict(int)
    combining = 0
    vs = 0
    for ch in text:
        cp = ord(ch)
        if _is_private_use(cp) or _is_noncharacter(cp):
            rare_hits["私用区/非字符"] += 1
            continue
        label = _rare_block_label(cp)
        if label:
            rare_hits[label] += 1
            continue
        if _is_variation_selector(cp):
            vs += 1
            continue
        if unicodedata.category(ch).startswith("M"):   # Mn / Mc / Me
            combining += 1

    n = len(text)
    reasons: list[str] = []
    rare_total = sum(rare_hits.values())
    if rare_total >= WEIRD_MIN or (n >= WEIRD_RATIO_MIN_LEN
                                   and rare_total / n > WEIRD_RATIO):
        top = "、".join(f"{k}×{v}" for k, v in
                        sorted(rare_hits.items(), key=lambda kv: -kv[1])[:4])
        reasons.append(f"含 {rare_total} 个生僻/异常字符（{top}）")
    if combining >= COMBINING_MIN and (n == 0 or combining / n > COMBINING_RATIO):
        reasons.append(f"含 {combining} 个叠加组合字符(Zalgo)")
    if vs >= VS_MIN:
        reasons.append(f"含 {vs} 个变体选择符(异常)")

    if not reasons:
        return None
    # evidence: the first handful of offending characters
    offenders = "".join(ch for ch in text
                        if _is_private_use(ord(ch))
                        or _rare_block_label(ord(ch))
                        or _is_variation_selector(ord(ch)))[:12]
    return Finding(WEIRD, "；".join(reasons), _escape_odd(offenders)[:300])


def _detect_special(text: str) -> Optional[Finding]:
    """Special / protocol token leakage (协议/特殊标记)."""
    hits: dict = {}
    for marker in _SPECIAL_MARKERS:
        count = text.count(marker)
        if count:
            hits[marker] = count
    for pat in _SPECIAL_PATTERNS:
        for m in pat.finditer(text):
            token = m.group(0)
            if token in _SPECIAL_MARKERS:      # already counted
                continue
            hits[token] = hits.get(token, 0) + 1
    if not hits:
        return None
    ranked = sorted(hits.items(), key=lambda kv: -kv[1])
    total = sum(hits.values())
    top = "、".join(f"“{tok}” ×{n}" for tok, n in ranked[:5])
    evidence = " | ".join(tok for tok, _ in ranked[:8])
    return Finding(SPECIAL, f"含协议/特殊标记 {total} 处（{top}）",
                   evidence[:300])


def _detect_repetition(text: str) -> Optional[Finding]:
    if len(text) < CHAR_RUN_MIN:
        return None
    reasons: list[str] = []
    evidence: list[str] = []

    ch, run_len = _max_char_run(text)
    if run_len >= CHAR_RUN_MIN:
        reasons.append(f"单字符连续重复 {run_len} 次（“{ch}”）")
        evidence.append(repr(ch * min(run_len, 15)) + f" ×{run_len}")

    scan = text if len(text) <= PERIOD_SCAN_CHARS else text[-PERIOD_SCAN_CHARS:]
    per = _periodic(scan)
    if per is not None:
        period, repeats, ratio = per
        unit = scan[:period]
        reasons.append(f"片段循环重复：周期 {period} 的单元重复约 {repeats} 次")
        evidence.append(repr(unit) + f" ×{repeats}")

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= LINE_MIN:
        uniq = len(set(lines))
        if uniq <= max(1, int(len(lines) * LINE_UNIQUE_RATIO)):
            reasons.append(f"重复行：{len(lines)} 行中仅 {uniq} 行不同")
            evidence.append(repr(lines[0])[:80] + " …")

    # long-block echo (a repeated sentence / whole question) — only when the
    # short-period checks above saw nothing, to avoid double-reporting
    if not reasons:
        block = _repeated_tail_block(scan)
        if block is not None:
            w, count = block
            reasons.append(f"长文本块复读：末尾 {w} 字符的片段重复出现约 {count} 次")
            evidence.append(repr(scan[-w:])[:80] + f" ×{count}")

    if not reasons:
        return None
    return Finding(REPETITION, "；".join(reasons), " | ".join(evidence)[:300])


def detect_text(text: str) -> list[Finding]:
    """All quality findings for one text (empty list = clean).

    Pure function; tolerates any string (non-str / empty -> ``[]``).
    """
    if not isinstance(text, str) or not text.strip():
        return []
    findings = []
    for detector in (_detect_garbled, _detect_weird, _detect_repetition,
                     _detect_special):
        try:
            f = detector(text)
        except Exception:                       # never let a check break a run
            logger.warning("text_quality: detector %s failed on a %d-char text",
                           detector.__name__, len(text), exc_info=True)
            continue
        if f:
            findings.append(f)
    return findings


# --------------------------------------------------------------------------- #
# Aggregation over one evaluation case
# --------------------------------------------------------------------------- #
@dataclass
class TextQualityCollector:
    """Accumulate per-text findings across one case's samples and sources.

    ``add`` is called once per text (an input, an output, a reasoning
    block); ``note_sample`` once per evaluated sample so the summary can
    report how many samples were inspected.
    """

    max_examples: int = 5
    samples_checked: int = 0
    _checked: dict = field(default_factory=lambda: defaultdict(int))
    _flagged: dict = field(default_factory=lambda: defaultdict(int))
    _categories: dict = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int)))
    _flagged_samples: set = field(default_factory=set)
    _examples: list = field(default_factory=list)

    def note_sample(self) -> int:
        """Mark the start of one evaluated sample; returns its ordinal."""
        self.samples_checked += 1
        return self.samples_checked

    def add(self, source: str, text, index=None, sample=None) -> None:
        """Inspect one text from ``source`` (input/output/reasoning).

        ``index`` is the sample's reported id (for the example rows);
        ``sample`` is the dedupe key that decides whether *this sample*
        already counts as flagged — it defaults to ``index`` but the
        caller passes the ordinal from :meth:`note_sample` when the
        sample has no index of its own.
        """
        if not isinstance(text, str) or not text.strip():
            return
        self._checked[source] += 1
        findings = detect_text(text)
        if not findings:
            return
        self._flagged[source] += 1
        key = sample if sample is not None else index
        if key is not None:
            self._flagged_samples.add(key)
        for f in findings:
            self._categories[source][f.category] += 1
            if len(self._examples) < self.max_examples:
                self._examples.append({
                    "source": source,
                    "index": index,
                    "category": f.category,
                    "detail": f.detail,
                    "evidence": f.evidence,
                })

    def summary(self) -> dict:
        sources = sorted(set(self._checked) | set(self._flagged))
        flagged_texts = sum(self._flagged.values())
        return {
            "samples_checked": self.samples_checked,
            "sources": {
                src: {
                    "checked": self._checked.get(src, 0),
                    "flagged": self._flagged.get(src, 0),
                    "categories": dict(self._categories.get(src, {})),
                }
                for src in sources
            },
            "flagged_texts": flagged_texts,
            "flagged_samples": len(self._flagged_samples),
            "clean": flagged_texts == 0,
            "examples": self._examples,
        }


_SOURCE_LABELS = {"input": "输入", "output": "输出", "reasoning": "思维链"}

# Public alias (report/runner label maps).
SOURCE_LABELS = _SOURCE_LABELS


def format_summary_zh(summary: Optional[dict]) -> str:
    """One-line Chinese description of a collector summary, for reports."""
    if not summary:
        return "-"
    if summary.get("clean", True):
        return "正常：未发现乱码/重复/火星文"
    parts = []
    for src, label in _SOURCE_LABELS.items():
        s = (summary.get("sources") or {}).get(src) or {}
        cats = s.get("categories") or {}
        if not cats:
            continue
        bits = "、".join(
            f"{CATEGORY_LABELS.get(c, c)} {n} 条"
            for c, n in sorted(cats.items(), key=lambda kv: -kv[1]))
        parts.append(f"{label}: {bits}")
    flagged = summary.get("flagged_samples")
    head = f"发现异常样本 {flagged} 条；" if flagged else "发现异常；"
    return head + "；".join(parts)
