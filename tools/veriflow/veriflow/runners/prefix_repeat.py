"""Prefix-repeat performance runner (vllm bench, two-phase).

Ports the "特定重复率 prefix 性能测试" execution protocol from the
benchmarks project onto ``vllm bench serve`` (see
``/mnt/d/work/prefix_repeat_rate.md``). The data-construction half lives
in ``veriflow/prefix_dataset.py`` (shared-prefix + 3-unique-token-fork +
suffix corpora); this runner is the client-adapter half:

Phase ① — warmup: run ``vllm bench serve`` over the *warmup* file
(``dp × prefix_num`` rows, one shared prefix each) with ``--output-len 1``
and concurrency ``dp`` — minimal cost, fills the server's prefix cache.
Measured hit rate should be ≈ 100%.

Phase ② — main: run ``vllm bench serve`` over the *main* file
(``number`` rows, ``prefix + 3 unique tokens + suffix``) at the case's
bench args' ``max_concurrency`` / output length. Measured prefix-cache
hit rate should be ≈ ``repeat_rate``.

Both phases talk to the SAME server with the SAME request construction
(``--dataset-name custom --skip-chat-template`` → raw prompt text on the
completions endpoint), so the token sequences share prefixes exactly and
the hit rate tracks ``repeat_rate``. Hit rates are derived from the
server's ``/metrics`` counters (``vllm:prefix_cache_{queries,hits}_total``)
as before/after deltas around each phase — tool-agnostic, works for any
vLLM server (locally served, external, PD proxy).

The resulting ``CaseResult.raw`` is the main phase's vllm bench JSON plus
``warmup_result`` (the warmup bench JSON) and flat ``prefix_cache_*`` /
``repeat_rate`` keys, so criteria can assert e.g.
``prefix_cache_hit_rate >= 0.85`` (≈ repeat_rate 0.9 within a few points).
"""
from __future__ import annotations

import dataclasses
import logging
import os
import time
from typing import Optional

from veriflow.config import (DatasetConfig, ModelConfig, SpecMethod, TestCase)
from veriflow.dataset_store import resolve_perf_corpus
from veriflow.metrics import (PrometheusCollector, prefix_cache_hit_info)
from veriflow.prefix_dataset import (DEFAULT_PREFIX_DP, DEFAULT_PREFIX_NUM,
                                     DEFAULT_PREFIX_SEED, DEFAULT_REPEAT_RATE,
                                     derived_prefix_len,
                                     ensure_prefix_datasets,
                                     prefix_dataset_filenames)
from veriflow.runners.base import (CaseResult, TestRunner, bench_arg)
from veriflow.runners.vllm_bench import VLLMBenchRunner

logger = logging.getLogger(__name__)

# Bench flags forced by the perf-test protocol (aisbench_test.py parity:
# temperature=0 + ignore_eos=True). Case-level vllm_bench_args CANNOT
# override these — the two phases must be comparable runs.
_PROTOCOL_ARGS = {"temperature": 0, "ignore_eos": True}

# vllm bench serve's own --num-prompts default (DEFAULT_NUM_PROMPTS in
# vllm/benchmarks/datasets.py) — MIRRORED here, keep in sync. When nothing
# pins a count the main phase OMITS the flag (vllm bench then sends this
# many requests), so the generated main file must carry exactly this many
# rows: vllm bench's CustomDataset OVERSAMPLES a shorter file by deep-copying
# random rows, and a duplicate row re-sends an identical request whose whole
# input is already in the prefix cache — the measured hit rate would explode
# far above repeat_rate. Sizing the file to exactly the mirror consumes every
# row with no duplicates.
VLLM_BENCH_DEFAULT_NUM_PROMPTS = 1000


def main_prompt_count(case: TestCase, base_args: dict) -> Optional[int]:
    """How many requests the MAIN phase sends, when something pins a count.

    An explicit ``num_prompts`` in the merged bench args (the project's
    ``vllm_bench:`` block or case-level ``vllm_bench_args``) wins over the
    case's ``limit`` (the CLI ``--limit`` fallback). ``None`` when nothing
    pins a count: the main phase then OMITS ``--num-prompts`` entirely and
    vllm bench's own default applies (see ``VLLM_BENCH_DEFAULT_NUM_PROMPTS``).
    Falsy explicit values (0/None) fall through, matching ``bench_arg``
    truthiness elsewhere.
    """
    explicit = bench_arg(base_args, "num_prompts")
    if explicit:
        return int(explicit)
    if case.limit:
        return int(case.limit)
    return None


def effective_main_count(case: TestCase, base_args: dict) -> int:
    """The main file's row count — the pinned count when there is one, else
    the mirrored vllm bench default. The generated corpus must be sized for
    the bench's real request count (omitted flag → the tool default), never
    below it (oversampled duplicate rows would inflate the hit rate)."""
    return main_prompt_count(case, base_args) or VLLM_BENCH_DEFAULT_NUM_PROMPTS


def _set_main_concurrency(main_args: dict, dp: int = 1) -> None:
    """Cap the main phase at ``dp`` (the warmup's per-prefix repeat count —
    with dp=1 the phases share one request stream) — unless the merged
    args already carry an explicit ``max_concurrency`` (explicit flags
    win) or a ``request_rate`` (open loop: a cap would clamp the rate)."""
    if (bench_arg(main_args, "request_rate") is None
            and bench_arg(main_args, "max_concurrency") is None):
        main_args["max_concurrency"] = dp


def _drop_request_rate(args: dict) -> None:
    """Remove any ``request_rate`` bench arg (both spellings) — for the
    warmup phase, which is a cache-filling protocol: pacing is meaningless,
    the phase stays closed-loop at ``max_concurrency dp``."""
    for k in list(args):
        if str(k).lstrip("-").replace("-", "_") == "request_rate":
            args.pop(k)


def _resolve_prefix_knobs(dataset_config: DatasetConfig) -> tuple:
    """The dataset's ``prefix_*`` knobs with defaults applied.

    Returns ``(repeat_rate, prefix_num, dp, seed, input_len, length_kw,
    length_range)``. ``length_range`` is the ``(lo, hi)`` uniform band
    derived from ``random_range_ratio`` — None in every other mode. It
    cannot be re-derived downstream from ``length_kw`` alone (that cannot
    tell a ratio-derived band from an explicit ``prefix_length_min/max``),
    so run() records it for the report.

    ``random_range_ratio`` (vllm bench ``--random-range-ratio`` parity)
    expands ``prefix_input_len`` into a uniform per-request length band
    ``[len - int(len*ratio), len + int(len*ratio)]``: an explicit
    ``prefix_length_*`` knob wins over it with a warning, and without a
    base length it raises. Raises ``ValueError`` on other unusable
    combinations (no length mode given, prefix_num/dp < 1) — callers route
    that into their error channel.
    """
    if dataset_config is None:
        raise ValueError("prefix_repeat needs a dataset (with prefix_* fields)")
    rr = (dataset_config.repeat_rate
          if dataset_config.repeat_rate is not None else DEFAULT_REPEAT_RATE)
    prefix_num = dataset_config.prefix_num or DEFAULT_PREFIX_NUM
    dp = dataset_config.prefix_dp or DEFAULT_PREFIX_DP
    seed = dataset_config.prefix_seed or DEFAULT_PREFIX_SEED
    input_len = dataset_config.prefix_input_len
    length_kw = dict(
        length_mean=dataset_config.prefix_length_mean,
        length_std=dataset_config.prefix_length_std,
        length_min=dataset_config.prefix_length_min,
        length_max=dataset_config.prefix_length_max,
    )
    length_range: Optional[tuple] = None
    ratio = dataset_config.random_range_ratio
    if ratio is not None and ratio > 0:
        if any(v is not None for v in length_kw.values()):
            logger.warning(
                "prefix_repeat: random_range_ratio=%s ignored — an explicit "
                "prefix_length_* knob wins; null-clear the prefix_length_* "
                "keys to use the ratio", ratio)
        elif input_len <= 0:
            raise ValueError(
                "prefix_repeat: random_range_ratio needs prefix_input_len as "
                "the base length (set prefix_input_len, or use "
                "prefix_length_min/max directly)")
        else:
            band = int(input_len * ratio)  # vllm bench random-dataset parity
            lo = max(1, input_len - band)
            hi = max(lo, input_len + band)
            length_kw = dict(length_mean=None, length_std=None,
                             length_min=lo, length_max=hi)
            length_range = (lo, hi)
    variable = ((length_kw["length_mean"] is not None
                 and length_kw["length_std"] is not None)
                or (length_kw["length_min"] is not None
                    and length_kw["length_max"] is not None))
    if not variable and input_len <= 0:
        raise ValueError(
            "prefix_repeat: dataset needs prefix_input_len (fixed-length "
            "mode) or prefix_length_mean/std or prefix_length_min/max "
            "(variable-length mode)")
    if input_len <= 0:
        input_len = int(length_kw["length_mean"] or length_kw["length_min"]
                        or 0)  # tag-only stand-in for variable mode
    if prefix_num < 1 or dp < 1:
        raise ValueError(f"prefix_repeat: prefix_num/dp must be >= 1 "
                         f"(got {prefix_num}/{dp})")
    return rr, prefix_num, dp, seed, input_len, length_kw, length_range


def prepare_rate_tune_setup(case: TestCase, model_config: ModelConfig,
                            dataset_config: DatasetConfig,
                            spec_method: SpecMethod, node, base_url: str,
                            port: int, output_dir: str,
                            api_base_url: Optional[str] = None,
                            api_key: Optional[str] = None):
    """Build the (case, dataset) pair the request-rate tuner probes a
    ``prefix_repeat`` case with, and warm the server's prefix cache first.

    A tuner probe is a plain ``vllm bench serve`` run over the case's
    DATASET — for prefix_repeat that would be the raw corpus (short
    prompts), while the real test sends ``prefix_input_len``-token inputs
    against a warm prefix cache: a rate tuned on the wrong workload is
    simply wrong. This setup closes the gap:

    1. generates (or reuses the cached) prefix corpora for the case's
       exact knobs, with the row count raised to at least
       ``max(PROBE_NUM_PROMPTS, the case's real count)`` so neither a
       probe-scale nor a full-scale-confirm probe ever oversamples the
       file;
    2. runs the warmup phase ONCE — the real main phase starts with a
       warm cache, so probes must too (a cold first probe would fail the
       bracket's start rate and cap the whole search below it);
    3. returns ``(probe_case, probe_dataset)``: the case's bench args +
       the phase protocol (output_len, temperature 0, ignore_eos,
       skip_chat_template) and a ``custom`` dataset over the probe main
       file. The tuner adds ``request_rate``/``num_prompts`` and drops
       ``max_concurrency`` per probe as usual.

    Raises ``ValueError`` when the case's prefix knobs are unusable (the
    same checks ``PrefixRepeatRunner.run`` makes). A failed warmup bench
    is only a warning — probes then run on a cold cache and the tuned
    rate comes out conservative (lower), never too high.
    """
    rr, prefix_num, dp, seed, input_len, length_kw, _length_range = \
        _resolve_prefix_knobs(dataset_config)
    base_args = dict(case.vllm_bench_args or {})
    number = effective_main_count(case, base_args)
    output_len = (bench_arg(base_args, "output_len")
                  or dataset_config.prefix_output_len or 16)

    corpus_path, corpus_note = PrefixRepeatRunner._corpus_path(dataset_config)
    if not corpus_path:
        raise ValueError(
            f"prefix_repeat corpus resolution failed: {corpus_note}")
    tokenizer_path = model_config.path or model_config.served_model_name or ""
    if not tokenizer_path:
        raise ValueError("prefix_repeat needs the model's local path for "
                         "tokenization (ModelConfig.path)")
    # Deferred import: request_rate_tuner imports bench_arg from this
    # package's base module, so a top-level import would be circular.
    from veriflow.request_rate_tuner import PROBE_NUM_PROMPTS
    probe_number = max(number, PROBE_NUM_PROMPTS)
    warmup_path, main_path, _meta = ensure_prefix_datasets(
        corpus_path, tokenizer_path, input_len, probe_number, rr,
        prefix_num, dp, seed, **length_kw)
    logger.info("[rate-tune] prefix_repeat '%s': probe corpus ready "
                "(%d rows, input_len=%s, output_len=%s, rr=%s): %s",
                case.name, probe_number, input_len, output_len, rr, main_path)

    # ----- 2. warm the prefix cache once (same shape as run()'s phase ①) -- #
    # raw prompts → the measured hit rate tracks repeat_rate exactly (same
    # reasoning as run()'s phases; opt back in via prefix_apply_chat_template).
    warm_ds = dataclasses.replace(dataset_config, dataset_name="custom",
                                  dataset_path=warmup_path)
    warm_args = {**base_args, **_PROTOCOL_ARGS, "output_len": 1,
                 "max_concurrency": dp, "num_prompts": dp * prefix_num}
    _drop_request_rate(warm_args)
    warm_args.setdefault("skip_chat_template",
                         not dataset_config.prefix_apply_chat_template)
    warm_case = dataclasses.replace(case, vllm_bench_args=warm_args)
    inner = VLLMBenchRunner(node, base_url, port, api_base_url, api_key)
    warm_res = inner.run(warm_case, model_config, warm_ds, spec_method,
                         os.path.join(output_dir, "warmup"))
    if warm_res.error:
        logger.warning("[rate-tune] prefix_repeat '%s': warmup failed — "
                       "probes will run against a cold prefix cache (tuned "
                       "rate will be conservative): %s", case.name,
                       warm_res.error.splitlines()[0])

    # ----- 3. the probe case/dataset: the real workload + protocol -------- #
    # The tuner pins request_rate / num_prompts per probe itself.
    probe_args = {**base_args, **_PROTOCOL_ARGS, "output_len": output_len}
    probe_args.setdefault("skip_chat_template",
                          not dataset_config.prefix_apply_chat_template)
    probe_case = dataclasses.replace(case, vllm_bench_args=probe_args)
    probe_ds = dataclasses.replace(dataset_config, dataset_name="custom",
                                   dataset_path=main_path)
    return probe_case, probe_ds


class PrefixRepeatRunner(TestRunner):
    """Two-phase prefix-cache performance test via ``vllm bench serve``."""

    name = "prefix_repeat"

    def __init__(self, node, base_url: str, port: int,
                 api_base_url: Optional[str] = None,
                 api_key: Optional[str] = None):
        super().__init__(node, base_url, port, api_base_url, api_key)
        self.vllm_bin = node.vllm_bin or "vllm"

    # ------------------------------------------------------------------ #
    @staticmethod
    def _corpus_path(dataset_config: DatasetConfig, *, derive: bool = True,
                     download: bool = True):
        """Resolve the prompt corpus the prefixes/suffixes are drawn from.

        ``derive/download=False`` keeps ``--dry-run`` side-effect free (the
        deterministic cache paths are still returned).
        """
        path = dataset_config.dataset_path
        if not path:
            return None, ("prefix_repeat needs a prompt corpus: set the "
                          "dataset's dataset_path (a jsonl/txt file, or a "
                          "raw-store dir like datasets/gsm8k with "
                          "dataset_subset + dataset_split)")
        return resolve_perf_corpus(path, dataset_config.dataset_subset,
                                   dataset_config.dataset_split,
                                   derive=derive, download=download)

    def run(self, case: TestCase, model_config: ModelConfig,
            dataset_config: DatasetConfig, spec_method: SpecMethod,
            output_dir: str) -> CaseResult:
        self._ensure_dir(output_dir)
        result = CaseResult(case_name=case.name, tool=self.name)
        start = time.time()

        # ----- 0. resolve knobs ------------------------------------------ #
        try:
            rr, prefix_num, dp, seed, input_len, length_kw, length_range = \
                _resolve_prefix_knobs(dataset_config)
        except ValueError as exc:
            result.error = str(exc)
            return result

        base_args = dict(case.vllm_bench_args or {})
        pinned = main_prompt_count(case, base_args)
        number = pinned or VLLM_BENCH_DEFAULT_NUM_PROMPTS
        output_len = (bench_arg(base_args, "output_len")
                      or dataset_config.prefix_output_len or 16)

        corpus_path, corpus_note = self._corpus_path(dataset_config)
        if not corpus_path:
            result.error = f"prefix_repeat corpus resolution failed: {corpus_note}"
            return result
        logger.info("[prefix_repeat] corpus: %s", corpus_note)

        # ----- 1. generate / reuse the two dataset files ------------------ #
        tokenizer_path = model_config.path or (
            model_config.served_model_name or "")
        if not tokenizer_path:
            result.error = ("prefix_repeat needs the model's local path for "
                            "tokenization (ModelConfig.path)")
            return result
        try:
            warmup_path, main_path, gen_meta = ensure_prefix_datasets(
                corpus_path, tokenizer_path, input_len, number, rr,
                prefix_num, dp, seed, **length_kw)
        except Exception as exc:
            result.error = f"prefix-repeat dataset generation failed: {exc}"
            logger.error("[prefix_repeat] %s", result.error, exc_info=True)
            return result

        # ----- 2. phase cases (dataset + protocol args) ------------------- #
        collector = PrometheusCollector(self.base_url)
        warmup_ds = dataclasses.replace(
            dataset_config, dataset_name="custom", dataset_path=warmup_path)
        main_ds = dataclasses.replace(
            dataset_config, dataset_name="custom", dataset_path=main_path)

        warmup_args = {**base_args, **_PROTOCOL_ARGS,
                       "output_len": 1, "max_concurrency": dp,
                       "num_prompts": dp * prefix_num}
        _drop_request_rate(warmup_args)
        main_args = {**base_args, **_PROTOCOL_ARGS, "output_len": output_len}
        if pinned is not None:
            # Nothing pinned the count → omit --num-prompts entirely; vllm
            # bench's own default applies (the corpus was sized for it).
            main_args["num_prompts"] = pinned
        _set_main_concurrency(main_args, dp)
        for args in (warmup_args, main_args):
            # raw prompts → the measured hit rate tracks repeat_rate exactly
            # (a chat template would add template tokens to every shared
            # prefix and inflate the ratio); opt back in via
            # apply_chat_template: true.
            args.setdefault("skip_chat_template",
                            not dataset_config.prefix_apply_chat_template)

        warmup_case = dataclasses.replace(case, vllm_bench_args=warmup_args)
        main_case = dataclasses.replace(case, vllm_bench_args=main_args)

        inner = VLLMBenchRunner(self.node, self.base_url, self.port,
                                self.api_base_url, self.api_key)
        prefix_info = {
            "repeat_rate": rr, "prefix_num": prefix_num, "dp": dp,
            "seed": seed, "input_len": input_len, "number": number,
            "output_len": output_len, "corpus": corpus_path,
            "warmup_file": warmup_path, "main_file": main_path,
            "generation": gen_meta,
        }
        if length_range:
            # random_range_ratio mode: input_len above is the BASE — record
            # the uniform band the lengths were actually sampled from
            prefix_info["input_len_range"] = length_range

        # ----- 3. phase ①: warmup (fill the prefix cache) ----------------- #
        warmup_dir = os.path.join(output_dir, "warmup")
        before = collector.collect_prefix_cache()
        warmup_res = inner.run(warmup_case, model_config, warmup_ds,
                               spec_method, warmup_dir)
        if warmup_res.commands:
            # label the inner bench command with its phase (report's
            # 测试命令 section shows one command per phase)
            result.commands.append(("warmup", warmup_res.commands[0][1]))
        after = collector.collect_prefix_cache()
        warmup_hit = prefix_cache_hit_info(before, after)
        prefix_info["warmup_hit"] = warmup_hit
        result.duration_s += warmup_res.duration_s
        if warmup_res.error:
            result.error = (f"prefix warmup phase failed: {warmup_res.error}")
            result.raw = {"_prefix": prefix_info,
                          "_tool_log": warmup_res.raw.get("_tool_log", "")
                          if isinstance(warmup_res.raw, dict) else ""}
            return result
        logger.info("[prefix_repeat] warmup hit rate: %s",
                    warmup_hit["hit_rate"])

        # ----- 4. phase ②: main bench ------------------------------------ #
        main_dir = os.path.join(output_dir, "main")
        before = collector.collect_prefix_cache()
        main_res = inner.run(main_case, model_config, main_ds, spec_method,
                             main_dir)
        if main_res.commands:
            result.commands.append(("main", main_res.commands[0][1]))
        after = collector.collect_prefix_cache()
        main_hit = prefix_cache_hit_info(before, after)
        prefix_info["main_hit"] = main_hit
        result.duration_s += main_res.duration_s
        if main_res.error:
            result.error = f"prefix main phase failed: {main_res.error}"
            result.raw = {"_prefix": prefix_info}
            if isinstance(main_res.raw, dict) and main_res.raw.get("_tool_log"):
                result.raw["_tool_log"] = main_res.raw["_tool_log"]
            return result
        logger.info("[prefix_repeat] main hit rate: %s (repeat_rate=%s)",
                    main_hit["hit_rate"], rr)

        # ----- 5. assemble raw + flat metrics ------------------------------ #
        raw = dict(main_res.raw) if isinstance(main_res.raw, dict) else {}
        raw["warmup_result"] = warmup_res.raw
        raw["_prefix"] = prefix_info
        raw["repeat_rate"] = rr
        raw["prefix_cache_hit_rate"] = main_hit["hit_rate"]
        raw["warmup_prefix_cache_hit_rate"] = warmup_hit["hit_rate"]
        raw["prefix_cache_hit_tokens"] = main_hit["hits"]
        raw["prefix_cache_queries_tokens"] = main_hit["queries"]
        if main_hit["external_queries"] > 0:
            raw["external_prefix_cache_hit_rate"] = main_hit["external_hit_rate"]
        if warmup_hit["queries"] <= 0 and main_hit["queries"] <= 0:
            raw["_prefix"]["metrics_note"] = (
                "no prefix_cache counters found on /metrics — is prefix "
                "caching enabled on the server (enable_prefix_caching)?")
            logger.warning("[prefix_repeat] %s",
                           raw["_prefix"]["metrics_note"])
        result.raw = raw
        result.duration_s = time.time() - start
        logger.info("[prefix_repeat] done: warmup hit=%s main hit=%s "
                    "expected≈%s", warmup_hit["hit_rate"],
                    main_hit["hit_rate"], rr)
        return result

    # ------------------------------------------------------------------ #
    # --dry-run previews -------------------------------------------------- #
    def _phase_command(self, case: TestCase, model_config: ModelConfig,
                       dataset_config: DatasetConfig, spec_method: SpecMethod,
                       *, warmup: bool, save: bool, output_dir: str):
        """Build one phase's bench command (dataset file paths as they will
        be — the deterministic cache names; dry-run never generates them)."""
        rr, prefix_num, dp, seed, input_len, length_kw, _length_range = \
            _resolve_prefix_knobs(dataset_config)
        base_args = dict(case.vllm_bench_args or {})
        pinned = main_prompt_count(case, base_args)
        number = pinned or VLLM_BENCH_DEFAULT_NUM_PROMPTS
        corpus, note = self._corpus_path(dataset_config, derive=False,
                                         download=False)
        corpus = corpus or f"(corpus: {note.splitlines()[0]})"
        tokenizer_path = model_config.path or model_config.served_model_name or ""
        # length kwargs + the seeded variable-mode prefix_len make the
        # previewed names identical to the ones ensure_prefix_datasets
        # will generate (U/G tags included; fixed mode stays L-tagged)
        main_name, warmup_name = prefix_dataset_filenames(
            corpus, tokenizer_path or "tokenizer", input_len,
            number, rr, seed, prefix_num, dp, **length_kw,
            prefix_len=derived_prefix_len(input_len, number, rr, seed,
                                          **length_kw))
        from veriflow.dataset_store import veriflow_cache_dir
        cache = os.path.join(veriflow_cache_dir(), "prefix_repeat")
        output_len = (bench_arg(base_args, "output_len")
                      or dataset_config.prefix_output_len or 16)
        if warmup:
            ds = dataclasses.replace(dataset_config, dataset_name="custom",
                                     dataset_path=os.path.join(cache, warmup_name))
            args = {**base_args, **_PROTOCOL_ARGS, "output_len": 1,
                    "max_concurrency": dp, "num_prompts": dp * prefix_num}
            _drop_request_rate(args)
            phase = dataclasses.replace(case, vllm_bench_args=args)
        else:
            ds = dataclasses.replace(dataset_config, dataset_name="custom",
                                     dataset_path=os.path.join(cache, main_name))
            args = {**base_args, **_PROTOCOL_ARGS, "output_len": output_len}
            if pinned is not None:
                # nothing pinned → omit the flag, vllm bench default applies
                args["num_prompts"] = pinned
            _set_main_concurrency(args, dp)
            phase = dataclasses.replace(case, vllm_bench_args=args)
        args.setdefault("skip_chat_template",
                        not dataset_config.prefix_apply_chat_template)
        inner = VLLMBenchRunner(self.node, self.base_url, self.port,
                                self.api_base_url, self.api_key)
        return inner.build_command(phase, model_config, ds, spec_method,
                                   output_dir=output_dir, save=save)

    def build_command_preview(self, case: TestCase, model_config: ModelConfig,
                              dataset_config: DatasetConfig,
                              spec_method: SpecMethod) -> list[str]:
        """Main-phase command for ``--dry-run`` (no generation, no save)."""
        return self._phase_command(case, model_config, dataset_config,
                                   spec_method, warmup=False, save=False,
                                   output_dir="(dry-run)")

    def build_warmup_command_preview(self, case: TestCase,
                                     model_config: ModelConfig,
                                     dataset_config: DatasetConfig,
                                     spec_method: SpecMethod) -> list[str]:
        """Warmup-phase command for ``--dry-run``."""
        return self._phase_command(case, model_config, dataset_config,
                                   spec_method, warmup=True, save=False,
                                   output_dir="(dry-run)")
