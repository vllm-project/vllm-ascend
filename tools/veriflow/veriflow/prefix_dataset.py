"""Prefix-repeat dataset generation (ported from the benchmarks project).

Implements the tool-agnostic half of the "特定重复率 prefix 性能测试"
mechanism (see ``/mnt/d/work/prefix_repeat_rate.md``): each request's input
is ``共享前缀 + 3 个唯一 token 断点 + 私有后缀``, so the token share that
is cache-hit across requests is exactly ``repeat_rate``.

Produces TWO jsonl files (vllm bench ``custom`` handler format — one
``{"prompt": text}`` per line):

- **warmup** — ``dp × prefix_num`` rows, each row one of the shared
  prefixes. Sending this file first fills the server's prefix cache at
  minimal cost (``--max-tokens 1``), so the main phase measures a warm
  cache (warmup hit rate should be ≈ 100%).
- **main** — ``number`` rows, ``prefix_data[i % prefix_num] +
  unique_tokens[i] + suffix[i]``. Its measured prefix-cache hit rate
  should be ≈ ``repeat_rate``.

The 3 unique tokens sit directly after the shared prefix so every request
forks away from the cached blocks at exactly ``prefix_len`` — the suffix
can never accidentally extend the cache hit. This is what makes the
measured hit ratio track ``repeat_rate``.

Both fixed-length (``input_len``) and variable-length
(``length_mean/std`` gaussian or ``length_min/max`` uniform) modes are
supported, mirroring ``create_multi_prefix_dataset`` /
``_create_prefix_dataset_variable`` in the source project.

Generated files are cached under ``~/.cache/veriflow/prefix_repeat/``
(overridable via ``$VERIFLOW_CACHE_DIR``); the filename encodes every
knob (corpus, lengths, number, tokenizer, repeat_rate, seed, prefix_num,
dp), and generation is fully seeded/deterministic, so an existing pair is
reused as-is.

The cross-process ``picked_ids.txt`` / fcntl bookkeeping of the source
project is deliberately NOT ported: veriflow generates datasets in a
single process, so a seeded ``random.Random`` gives the same determinism
without leaving state files behind.
"""
from __future__ import annotations

import json
import logging
import os
import random
from typing import Optional

from veriflow.dataset_store import veriflow_cache_dir

logger = logging.getLogger(__name__)

# ── knobs (module-level variables, easy to hand-edit) ──────────────────────
DEFAULT_REPEAT_RATE = 0.9   # token share of the shared prefix in each input
DEFAULT_PREFIX_NUM = 1      # number of distinct shared prefixes
DEFAULT_PREFIX_DP = 1       # DP-domain count: each prefix repeated dp times
DEFAULT_PREFIX_SEED = 1024  # seed for unique tokens + length sampling
UNIQUE_TOKENS_PER_ROW = 3   # fork guard right after the shared prefix


def parse_prefix_ratio(r) -> float:
    """``"90%"`` -> 0.9, ``0.9`` -> 0.9; must land in [0, 1]."""
    s = str(r).strip()
    v = float(s[:-1]) / 100.0 if s.endswith("%") else float(s)
    if not (0.0 <= v <= 1.0):
        raise ValueError(
            f"repeat_rate must be in [0,1] (or a '0%'..'100%' percent), got {r!r}")
    return v


# --------------------------------------------------------------------------- #
# corpus loading
# --------------------------------------------------------------------------- #
def load_corpus(corpus_path: str, question_key: str = "question") -> list[str]:
    """Load prompt texts from a corpus file.

    - ``.jsonl/.json`` — one object per line; the ``question_key`` field
      holds the text, falling back to ``prompt``/``question``/``text``
      (corpora written for different tools use different keys). Non-dict
      lines fall back to plain text.
    - anything else (``.txt``, ...) — one text per line.
    """
    texts: list[str] = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if corpus_path.lower().endswith((".jsonl", ".json")):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    texts.append(line)
                    continue
                if isinstance(obj, dict):
                    for key in (question_key, "prompt", "question", "text"):
                        if obj.get(key):
                            texts.append(str(obj[key]))
                            break
                elif obj is not None:
                    texts.append(str(obj))
            else:
                texts.append(line)
    if not texts:
        raise ValueError(f"corpus file has no usable texts: {corpus_path}")
    return texts


# --------------------------------------------------------------------------- #
# tokenizer length helpers (port of create_dataset's adjust logic)
# --------------------------------------------------------------------------- #
def _get_tokenizer(tokenizer_path: str):
    from transformers import AutoTokenizer  # lazy: heavy import
    return AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)


def adjust_text_len(tokenizer, text: str, target_len: int) -> str:
    """Re-shape ``text`` to exactly ``target_len`` tokens.

    Truncate when longer; repeat the whole sequence when shorter; then a
    correction pass fixes the encode→decode round-trip drift (the port of
    ``create_dataset``'s adjust + correct steps).
    """
    if target_len <= 0:
        return ""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        return ""
    if len(tokens) >= target_len:
        adjusted = tokens[:target_len]
    else:
        adjusted = (tokens * ((target_len + len(tokens) - 1) // len(tokens)))[:target_len]
    adjusted_text = tokenizer.decode(adjusted, skip_special_tokens=True)

    # correction pass: decode/encode is not always length-preserving
    final_len = len(tokenizer.encode(adjusted_text, add_special_tokens=False))
    if final_len != target_len:
        corrected = tokenizer.encode(adjusted_text, add_special_tokens=False)
        if len(corrected) >= target_len:
            corrected = corrected[:target_len]
        else:
            corrected = (corrected * ((target_len // len(corrected)) + 1))[:target_len]
        adjusted_text = tokenizer.decode(corrected, skip_special_tokens=True)
    return adjusted_text


def generate_unique_tokens(tokenizer, seed: int, n: int, number: int) -> list[str]:
    """``number`` rows of ``n`` mutually-unique random tokens each.

    Row ``i`` is seeded with ``seed + i`` so rows never repeat across runs
    and datasets (port of the source project's ``generate_unique_tokens``,
    minus the unused torch seeding).
    """
    vocab_size = len(tokenizer)
    if n > vocab_size:
        raise ValueError(f"{n} unique tokens requested exceeds vocab size {vocab_size}")
    rows: list[str] = []
    for line_idx in range(number):
        rng = random.Random(seed + line_idx)
        seen: set[int] = set()
        parts: list[str] = []
        attempts = 0
        while len(parts) < n and attempts < n * 10:
            attempts += 1
            token_id = rng.randint(0, vocab_size - 1)
            if token_id in seen:
                continue
            seen.add(token_id)
            parts.append(tokenizer.decode([token_id]))
        if len(parts) < n:
            logger.warning("unique-token row %d produced only %d/%d tokens",
                           line_idx, len(parts), n)
        rows.append("".join(parts))
    return rows


# --------------------------------------------------------------------------- #
# length sampling (variable-length mode)
# --------------------------------------------------------------------------- #
def sample_target_length(rng: random.Random, fixed_length: int,
                          length_mean=None, length_std=None,
                          length_min=None, length_max=None) -> int:
    """Sample one row's actual token length: gaussian, uniform or fixed."""
    fixed_length = max(1, int(fixed_length))
    has_gauss = (length_mean is not None) and (length_std is not None)
    has_range = (length_min is not None) and (length_max is not None)

    lo = 1 if length_min is None else max(1, int(length_min))
    hi = None if length_max is None else max(1, int(length_max))
    if hi is not None and lo > hi:
        lo, hi = hi, lo

    if has_gauss:
        mu = max(1, int(length_mean))
        sigma = max(0.0, float(length_std))
        val = mu if sigma == 0 else int(round(rng.gauss(mu, sigma)))
        if hi is not None:
            val = min(val, hi)
        return max(lo, val)
    if has_range:
        return rng.randint(lo, hi)
    return fixed_length


def build_length_tag(input_len: int, length_mean=None, length_std=None,
                     length_min=None, length_max=None) -> str:
    """Filename tag for the length mode (Gaussian G / uniform U / fixed L)."""
    if (length_mean is not None) and (length_std is not None):
        tag = f"G{int(length_mean)}_{str(length_std).replace('.', 'd')}"
        if (length_min is not None) and (length_max is not None):
            tag += f"_C{int(length_min)}_{int(length_max)}"
        return tag
    if (length_min is not None) and (length_max is not None):
        return f"U{int(length_min)}_{int(length_max)}"
    return f"L{int(input_len)}"


# --------------------------------------------------------------------------- #
# dataset generation
# --------------------------------------------------------------------------- #
def _pick_unique_texts(corpus: list[str], n: int, rng: random.Random) -> list[str]:
    """``n`` distinct corpus texts (seeded; single-process, no lock needed)."""
    if n > len(corpus):
        raise ValueError(
            f"corpus has only {len(corpus)} texts — cannot pick {n} "
            f"distinct prefixes; use a bigger corpus or a smaller prefix_num")
    available = list(range(len(corpus)))
    picked: list[int] = []
    for _ in range(n):
        idx = rng.choice(available)
        available.remove(idx)
        picked.append(idx)
    return [corpus[i] for i in picked]


def _write_jsonl_atomic(path: str, rows: list[str], num: Optional[int] = None) -> None:
    """Write ``{"prompt": text}`` rows; pad/truncate to ``num`` like the
    source project's ``write_data``. Atomic: .tmp then os.replace."""
    if num is not None:
        if len(rows) < num:
            repeats, rem = divmod(num, len(rows))
            rows = rows * repeats + rows[:rem]
        else:
            rows = rows[:num]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps({"prompt": item}, ensure_ascii=False))
            f.write("\n")
    os.replace(tmp, path)


def prefix_dataset_filenames(corpus_path: str, tokenizer_path: str,
                             input_len: int, number: int, repeat_rate: float,
                             seed: int, prefix_num: int, dp: int,
                             length_mean=None, length_std=None,
                             length_min=None, length_max=None,
                             prefix_len: Optional[int] = None) -> tuple[str, str]:
    """The (main, warmup) filenames — every generation knob is encoded, so
    different knobs never collide and identical knobs reuse the cache."""
    src = os.path.splitext(os.path.basename(os.path.normpath(corpus_path)))[0]
    tok = os.path.basename(os.path.normpath(tokenizer_path))
    use_variable = ((length_mean is not None and length_std is not None)
                    or (length_min is not None and length_max is not None))
    if prefix_len is None:
        prefix_len = int(input_len * repeat_rate)
    if use_variable or repeat_rate < 1:
        len_part = (build_length_tag(input_len, length_mean, length_std,
                                     length_min, length_max) if use_variable
                    else f"in{int(input_len)}")
    else:  # repeat_rate >= 1 fixed-length: main dataset IS the prefix
        len_part = f"in{int(prefix_len)}"
    suffix = (f"-repeatRate{repeat_rate}-seed{seed}-pn{prefix_num}-dp{dp}")
    main = f"{src}-{len_part}-num{number}-{tok}{suffix}.jsonl"
    warmup = (f"prefix-{src}-in{int(prefix_len)}-num{number}-{tok}{suffix}.jsonl")
    return main, warmup


def create_prefix_rows(tokenizer, corpus: list[str], input_len: int,
                       number: int, repeat_rate: float, prefix_num: int,
                       dp: int, seed: int,
                       length_mean=None, length_std=None,
                       length_min=None, length_max=None
                       ) -> tuple[list[str], list[str], dict]:
    """Generate (warmup_rows, main_rows, meta) — pure, no file I/O.

    Fixed-length mode: ``prefix_len = int(input_len * repeat_rate)``; every
    main row = ``prefix[i % prefix_num] + 3 unique tokens + suffix``.
    Variable-length mode: per-row lengths sampled first (gaussian/uniform),
    each prefix truncated to ``round(real_len * repeat_rate)``.
    """
    rng = random.Random(seed)
    use_variable = ((length_mean is not None and length_std is not None)
                    or (length_min is not None and length_max is not None))

    if not use_variable:
        real_lens = [input_len] * number
        common_lens = [int(input_len * repeat_rate)] * number
    else:
        real_lens = [max(1, sample_target_length(
            rng, input_len, length_mean, length_std, length_min, length_max))
            for _ in range(number)]
        common_lens = [max(0, min(rl, int(round(rl * repeat_rate))))
                       for rl in real_lens]
    max_common = max(common_lens) if common_lens else 0

    # ① prefix pool: prefix_num distinct corpus texts at the max common len
    if max_common > 0:
        picked = _pick_unique_texts(corpus, prefix_num, rng)
        prefix_data = [adjust_text_len(tokenizer, t, max_common) for t in picked]
    else:
        prefix_data = [""] * prefix_num

    # ② warmup rows: each prefix repeated dp times (dp × prefix_num rows)
    warmup_rows = [prefix_data[i] for i in range(prefix_num) for _ in range(dp)]

    if repeat_rate >= 1:
        # the whole input is the shared prefix: main dataset = the prefixes
        # themselves (padded to `number` at write time), like the source
        # project's rr>=1 branch
        meta = {
            "repeat_rate": repeat_rate, "prefix_num": prefix_num, "dp": dp,
            "seed": seed, "input_len": input_len, "number": number,
            "warmup_rows": len(warmup_rows), "main_rows": number,
            "max_prefix_len": max_common, "avg_expected_hit_ratio": 1.0,
        }
        return warmup_rows, list(warmup_rows), meta

    # ③ main rows: prefix + 3 unique tokens + private suffix
    uniq_rows = generate_unique_tokens(tokenizer, seed, UNIQUE_TOKENS_PER_ROW, number)
    main_rows: list[str] = []
    for i in range(number):
        cl = common_lens[i]
        prefix_text = prefix_data[i % prefix_num]
        if cl > 0 and prefix_text:
            prefix_text = adjust_text_len(tokenizer, prefix_text, cl)
        else:
            prefix_text = ""
        suffix_len_needed = max(0, real_lens[i] - cl - UNIQUE_TOKENS_PER_ROW)
        if suffix_len_needed > 0:
            suffix_text = adjust_text_len(
                tokenizer, corpus[rng.randint(0, len(corpus) - 1)],
                suffix_len_needed)
        else:
            suffix_text = ""
        main_rows.append(prefix_text + uniq_rows[i] + suffix_text)

    meta = {
        "repeat_rate": repeat_rate,
        "prefix_num": prefix_num,
        "dp": dp,
        "seed": seed,
        "input_len": input_len,
        "number": number,
        "warmup_rows": len(warmup_rows),
        "main_rows": len(main_rows),
        "max_prefix_len": max_common,
        "avg_expected_hit_ratio": (
            sum(c / r for c, r in zip(common_lens, real_lens) if r > 0)
            / max(1, sum(1 for r in real_lens if r > 0))),
    }
    return warmup_rows, main_rows, meta


def derived_prefix_len(input_len: int, number: int, repeat_rate: float,
                       seed: int, length_mean=None, length_std=None,
                       length_min=None, length_max=None) -> Optional[int]:
    """Variable-length mode: the largest common prefix the seeded per-row
    sampling will produce (it sizes the warmup pool and is encoded in the
    warmup filename). ``None`` in fixed mode — the caller then uses
    ``int(input_len * repeat_rate)``.

    A pure ``random.Random(seed)`` replay of the length sampling
    ``create_prefix_rows`` performs (same seed, same call order), so the
    generator and the ``--dry-run`` preview compute the same filename
    without ever touching a tokenizer.
    """
    if not ((length_mean is not None and length_std is not None)
            or (length_min is not None and length_max is not None)):
        return None
    rng = random.Random(seed)
    lens = [max(1, sample_target_length(rng, input_len, length_mean,
                                        length_std, length_min, length_max))
            for _ in range(number)]
    return max((max(0, min(rl, int(round(rl * repeat_rate))))
                for rl in lens), default=0)


def ensure_prefix_datasets(corpus_path: str, tokenizer_path: str,
                           input_len: int, number: int, repeat_rate: float,
                           prefix_num: int = DEFAULT_PREFIX_NUM,
                           dp: int = DEFAULT_PREFIX_DP,
                           seed: int = DEFAULT_PREFIX_SEED,
                           length_mean=None, length_std=None,
                           length_min=None, length_max=None,
                           cache_dir: Optional[str] = None,
                           force: bool = False) -> tuple[str, str, dict]:
    """Generate (or reuse) the cached (warmup, main) jsonl pair.

    Returns ``(warmup_path, main_path, meta)``. Files live under
    ``<cache>/prefix_repeat/``; the filename encodes every knob and
    generation is deterministic, so an existing pair is reused as-is.
    """
    cache_root = cache_dir or os.path.join(veriflow_cache_dir(), "prefix_repeat")
    os.makedirs(cache_root, exist_ok=True)
    # variable-length mode: prefix_len depends on the seeded samples
    prefix_len = derived_prefix_len(input_len, number, repeat_rate, seed,
                                    length_mean, length_std, length_min,
                                    length_max)
    main_name, warmup_name = prefix_dataset_filenames(
        corpus_path, tokenizer_path, input_len, number, repeat_rate,
        seed, prefix_num, dp, length_mean, length_std, length_min,
        length_max, prefix_len=prefix_len)
    main_path = os.path.join(cache_root, main_name)
    warmup_path = os.path.join(cache_root, warmup_name)

    if (not force and os.path.exists(main_path) and os.path.exists(warmup_path)):
        meta = {"reused": True, "main": main_path, "warmup": warmup_path,
                "repeat_rate": repeat_rate, "prefix_num": prefix_num,
                "dp": dp, "seed": seed, "number": number}
        logger.info("[prefix_dataset] reusing cached pair: %s", main_name)
        return warmup_path, main_path, meta

    logger.info("[prefix_dataset] generating prefix-repeat datasets: "
                "corpus=%s input_len=%s number=%d repeat_rate=%s pn=%d dp=%d "
                "seed=%d", corpus_path, input_len, number, repeat_rate,
                prefix_num, dp, seed)
    corpus = load_corpus(corpus_path)
    tokenizer = _get_tokenizer(tokenizer_path)
    warmup_rows, main_rows, meta = create_prefix_rows(
        tokenizer, corpus, input_len, number, repeat_rate, prefix_num, dp,
        seed, length_mean, length_std, length_min, length_max)

    if repeat_rate >= 1:
        # main dataset = the prefixes themselves, padded to `number` rows
        _write_jsonl_atomic(main_path, warmup_rows, number)
    else:
        _write_jsonl_atomic(main_path, main_rows, number)
    _write_jsonl_atomic(warmup_path, warmup_rows, dp * prefix_num)
    meta.update({"reused": False, "main": main_path, "warmup": warmup_path})
    logger.info("[prefix_dataset] wrote %s (%d rows) + %s (%d rows); "
                "expected avg hit ratio %.1f%%",
                main_path, number, warmup_path, dp * prefix_num,
                meta["avg_expected_hit_ratio"] * 100)
    return warmup_path, main_path, meta
