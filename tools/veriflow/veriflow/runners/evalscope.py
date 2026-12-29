"""evalscope runner (accuracy).

evalscope (modelscope/evalscope, 1.x) is an accuracy evaluation toolkit.
We drive it through its CLI ``evalscope eval --eval-type openai_api``
against a running OpenAI-compatible vLLM server (the same way the
``benchmarks`` project does), then parse the report JSON evalscope writes
under ``<work_dir>/reports/**/<task>.json`` (schema v2) into a
``task_results`` dict so the criteria evaluator can address each metric
as ``<task>.<metric>`` (e.g. ``gsm8k.AverageAccuracy >= 0.5``).

Dataset loading is **raw-first and local-first** (goal: 优先从本地路径查找
数据集，如果没有则从线上下载；数据集与测试工具无关)：the ORIGINAL repo
files live once, tool-agnostic, under ``datasets/<task>/`` (e.g.
``datasets/gsm8k/main/test-*.parquet``) and are passed to evalscope as a
local ``dataset_id`` — HF ``datasets`` maps the hub layout
(``<subset>/<split>-*.parquet``) to subset/split, and evalscope never
re-caches local paths. Resolution order (``veriflow/dataset_store.py``):

1. ``modelscope_dataset_id`` pointing at an existing path -> that path;
2. ``modelscope_dataset_id`` as a remote repo id -> raw snapshot downloaded
   into ``datasets/<task>/``;
3. pre-seeded ``datasets/<task>/`` -> used as-is;
4. the benchmark registry's default repo id -> raw snapshot auto-downloaded
   into ``datasets/<task>/`` (first use only);
5. fallback: evalscope's built-in remote dataset id (arrow/image caches go
   OUTSIDE the repo, under ``~/.cache/veriflow/evalscope`` — override with
   the ``dataset_dir`` block key or ``$VERIFLOW_CACHE_DIR``).

The task name (``--datasets`` value) is the tool-agnostic ``dataset_name``
(or the dataset key itself, so datasets named after their task need no
extra field). All other evalscope parameters
live in ONE ``evalscope_args:`` block with CLI-mirror semantics — every key
is a parameter of the ``evalscope eval`` command — deep-merged per key
across levels, later winning: the project's top-level ``evalscope:`` common
block < the dataset's ``evalscope_args:`` block (common already merged in
at load time) < the test case's ``evalscope_args:`` block. Two keys take a
dict or a string:
``generation_config`` and ``dataset_args``. As a dict they are structured
and deep-merged across levels — and ``dataset_args`` is the INNER payload,
which veriflow wraps with the task key and injects the resolved
``dataset_id`` into (keeping the raw store authoritative); as a string they
are passed verbatim to the CLI flag (whole-key replace, no merge, no
injection — the string is responsible for its own data source).
``dataset_dir`` defaults to the veriflow cache; every other key is a plain
CLI flag.

Report JSON (v2) per task contains ``metrics[]`` (each with
``identity.name`` e.g. ``average_accuracy``, optional ``legacy_name``
e.g. ``AverageAccuracy``, ``num``, ``score``, ``macro_score``,
``categories[].subsets[]``), an embedded ``perf_metrics`` summary
(latency / throughput / token usage; TTFT/TPOT for streaming runs), and
``num``. We expose:

- ``<task>.score``                overall score (primary metric, 0-1)
- ``<task>.num``                  total evaluated samples
- ``<task>.<MetricName>``         per-metric score (legacy and snake_case)
- ``<task>.<MetricName>.<subset>`` per-subset score
- ``<task>.latency_mean`` etc.    flattened perf_metrics summary

The stdout result table (older evalscope versions) is parsed as a
fallback when no report JSON is found.

After parsing, the runner also scans the per-sample ``reviews`` (or
``predictions``) jsonl under ``<output_dir>`` with
:mod:`veriflow.text_quality` and stores an aggregate under
``raw["text_quality"]`` — a report-only check for 乱码 / 重复 / 火星文
over each sample's MODEL OUTPUT text. It never affects the verdict.
"""
from __future__ import annotations

import glob
import json
import logging
import os
import re
import shlex
import shutil
import time
from typing import Optional

from veriflow.config import (EVALSCOPE_MANAGED_FLAGS, DatasetConfig,
                             ModelConfig, SpecMethod, TestCase,
                             merge_evalscope_config)
from veriflow.dataset_store import ensure_raw_dataset, veriflow_cache_dir
from veriflow.runners.base import (CaseResult, TestRunner, _timeout,
                                   append_flags)
from veriflow.text_quality import TextQualityCollector

logger = logging.getLogger(__name__)

# perf_metrics percentile keys -> compact suffixes ('25%' -> 'p25').
_PERCENTILE_KEY_MAP = {"25%": "p25", "50%": "p50", "75%": "p75",
                       "90%": "p90", "99%": "p99"}

# Cap on the input text fed to the quality scan (dataset passages can be
# huge; the detectors only need a bounded slice and this keeps the scan
# cheap on databases like ceval with tens of thousands of samples).
_TEXT_QUALITY_MAX_INPUT = 20000


def _is_separator(line: str) -> bool:
    """A evalscope table separator line: only '+', '-', '=' and spaces."""
    body = line.strip().strip("|").strip()
    return bool(body) and all(ch in "+-= " for ch in body)


def _split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_evalscope_table(stdout: str) -> dict:
    """Parse evalscope's printed result table into ``{dataset: {metric: score}}``.

    The table looks like::

      | Model | Dataset | Metric | Subset | Num | Score | Cat.0 |
      | Qwen2.5-7B-Instruct | gsm8k | AverageAccuracy | main | 10 | 0.8 | default |

    We locate the header row (contains ``Metric`` and ``Score``), then read
    data rows until the next separator. Robust to column reordering as long
    as ``Dataset`` / ``Metric`` / ``Score`` headers are present.
    """
    task_results: dict = {}
    lines = stdout.splitlines()
    header_idx = None
    col_idx: dict[str, int] = {}
    for i, ln in enumerate(lines):
        if ln.strip().startswith("|") and "Metric" in ln and "Score" in ln:
            cells = _split_row(ln)
            col_idx = {c.lower(): idx for idx, c in enumerate(cells) if c}
            header_idx = i
            break
    if header_idx is None:
        return task_results

    d_idx = col_idx.get("dataset")
    m_idx = col_idx.get("metric")
    s_idx = col_idx.get("score")
    sub_idx = col_idx.get("subset")
    if d_idx is None or m_idx is None or s_idx is None:
        return task_results

    for ln in lines[header_idx + 1:]:
        s = ln.strip()
        if not s:
            continue
        # separator lines (+---+ or +===+) start with '+': skip them.
        if s.startswith("+"):
            continue
        if not s.startswith("|"):
            # a non-empty, non-table line ends the table
            break
        if _is_separator(s):
            continue
        cells = _split_row(s)
        if len(cells) <= max(d_idx, m_idx, s_idx):
            continue
        dataset = cells[d_idx]
        metric = cells[m_idx]
        score_s = cells[s_idx]
        subset = cells[sub_idx] if sub_idx is not None and sub_idx < len(cells) else "main"
        try:
            score = float(score_s)
        except ValueError:
            continue
        if not dataset or not metric:
            continue
        task_results.setdefault(dataset, {})[metric] = score
        # expose subset-specific too when not the default 'main'
        if subset and subset != "main":
            task_results[dataset][f"{metric}.{subset}"] = score
    return task_results


def _flatten_perf(perf: dict, prefix: str = "") -> dict:
    """Flatten the embedded ``perf_metrics`` dict.

    ``{'summary': {'n_samples': 10, 'latency': {'mean': 1.2, '25%': 1.0}}}``
    becomes ``{'n_samples': 10, 'latency_mean': 1.2, 'latency_p25': 1.0}``.
    ``None`` values (metrics absent for non-streaming runs) are skipped.
    """
    out: dict = {}
    for key, value in perf.items():
        if value is None:
            continue
        k = _PERCENTILE_KEY_MAP.get(key, key)
        name = f"{prefix}_{k}" if prefix else k
        if isinstance(value, dict):
            out.update(_flatten_perf(value, name))
        elif isinstance(value, (int, float)):
            out[name] = value
    return out


def _identity_matches(metric: dict, identity: Optional[dict]) -> bool:
    """True when ``metric['identity']`` equals the report's primary identity."""
    if not identity:
        return False
    ident = metric.get("identity") or {}
    return (ident.get("name") == identity.get("name")
            and ident.get("aggregation") == identity.get("aggregation")
            and ident.get("dimensions") == (identity.get("dimensions") or {}))


def parse_evalscope_report(report: dict) -> dict:
    """Parse one report JSON (schema v2) into a flat ``{metric: value}`` dict.

    v2 reports carry no top-level ``score`` (it is a computed property);
    we derive it from the primary metric (or the first metric).
    """
    entry: dict = {}
    metrics = report.get("metrics") or []
    primary_identity = report.get("primary_metric_identity")
    primary_metric = None
    for metric in metrics:
        ident = metric.get("identity") or {}
        canonical = ident.get("name") or ""
        legacy = metric.get("legacy_name") or canonical
        score = metric.get("score")
        num = metric.get("num")
        if legacy:
            entry[legacy] = score
        if canonical and canonical != legacy:
            entry[canonical] = score
        if canonical:
            entry[f"{canonical}_num"] = num
        # per-subset scores: <metric>.<subset>
        for category in metric.get("categories") or []:
            for subset in category.get("subsets") or []:
                sub_name = subset.get("name")
                if sub_name and legacy:
                    entry[f"{legacy}.{sub_name}"] = subset.get("score")
        if _identity_matches(metric, primary_identity):
            primary_metric = metric
    chosen = primary_metric or (metrics[0] if metrics else None)
    entry["score"] = chosen.get("score") if chosen else None
    entry["num"] = report.get("num")

    perf = report.get("perf_metrics") or {}
    if isinstance(perf, dict):
        # v2 nests the summary under 'summary'
        base = perf.get("summary", perf)
        entry.update(_flatten_perf(base))
    return entry


def find_report_files(work_dir: str) -> list[str]:
    """All report JSONs evalscope wrote under ``<work_dir>/reports``."""
    pattern = os.path.join(work_dir, "reports", "**", "*.json")
    return sorted(glob.glob(pattern, recursive=True))


def find_review_files(work_dir: str) -> tuple[list[str], Optional[str]]:
    """The per-sample jsonl files evalscope wrote for the run.

    Prefers ``<work_dir>/reviews/`` (the richest records: input + output +
    reasoning + gold/pred), falling back to ``<work_dir>/predictions/``.
    Returns ``(files, kind)`` with ``kind`` in ``{"reviews",
    "predictions"}`` (or ``None`` when neither exists).
    """
    for kind in ("reviews", "predictions"):
        pattern = os.path.join(work_dir, kind, "**", "*.jsonl")
        files = sorted(glob.glob(pattern, recursive=True))
        if files:
            return files, kind
    return [], None


def _iter_jsonl(path: str):
    """Yield each JSON object from a JSONL file; skip blank/broken lines."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except OSError as exc:
        logger.warning("[evalscope] cannot read sample file %s: %s", path, exc)


def _collect_strings(obj, _depth: int = 0) -> str:
    """Concatenate every string nested in ``obj`` (dict/list/str), bounded."""
    if _depth > 6:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return "\n".join(_collect_strings(v, _depth + 1)
                         for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return "\n".join(_collect_strings(v, _depth + 1) for v in obj)
    return ""


def _content_parts(content):
    """Yield ``(kind, text)`` from a message content field.

    evalscope message content is either a plain string, or a list of
    structured parts (``{"type": "reasoning", "reasoning": "…"}`` /
    ``{"text": "…"}`` / ``{"content": …}``) — the collections evaluator
    emits the latter. ``kind`` is ``"reasoning"`` for a reasoning part,
    ``"text"`` otherwise.
    """
    if isinstance(content, str):
        yield "text", content
    elif isinstance(content, list):
        for part in content:
            yield from _content_parts(part)
    elif isinstance(content, dict):
        if content.get("reasoning"):
            yield "reasoning", content["reasoning"]
        elif content.get("text"):
            yield "text", content["text"]
        elif "content" in content:
            yield from _content_parts(content["content"])
        else:
            text = _collect_strings(content)
            if text:
                yield "text", text


def extract_sample_texts(entry: dict) -> tuple[list, list, list]:
    """Split one evaluated sample into ``(inputs, outputs, reasonings)``.

    Handles BOTH evalscope review schemas:

    * the collections evaluator: ``messages`` (``role`` + a string or a
      list of structured parts) plus ``sample_score.score`` (the parsed
      ``prediction`` / ``extracted_prediction`` fallback);
    * the classic evaluator: ``choices[].message.content`` /
      ``reasoning_content`` plus ``origin_prompt`` / ``raw_input``.

    Non-assistant messages are inputs; an assistant's reasoning parts are
    reasonings, its text parts outputs.
    """
    inputs: list = []
    outputs: list = []
    reasonings: list = []

    messages = entry.get("messages")
    if isinstance(messages, list) and messages:
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            for kind, text in _content_parts(m.get("content")):
                if not isinstance(text, str) or not text.strip():
                    continue
                if role == "assistant":
                    (reasonings if kind == "reasoning" else outputs).append(text)
                else:
                    inputs.append(text)

    # parsed-answer fallback when no assistant message text was captured
    if not outputs:
        score = entry.get("sample_score")
        score = score.get("score") if isinstance(score, dict) else None
        if isinstance(score, dict):
            for key in ("prediction", "extracted_prediction"):
                v = score.get(key)
                if isinstance(v, str) and v.strip():
                    outputs.append(v)

    # classic schema: choices + origin_prompt / raw_input
    if not inputs:
        for key in ("origin_prompt", "raw_input"):
            if key in entry:
                text = _collect_strings(entry[key]).strip()
                if text:
                    inputs.append(text[:_TEXT_QUALITY_MAX_INPUT])
                    break
    for choice in entry.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            outputs.append(content)
        reasoning = msg.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning.strip():
            reasonings.append(reasoning)
    return inputs, outputs, reasonings


def extract_input_text(entry: dict) -> str:
    """The sample's joined input text (thin wrapper over
    :func:`extract_sample_texts`) — kept for callers/tests that only want
    the input side."""
    inputs, _outputs, _reasonings = extract_sample_texts(entry)
    return "\n".join(inputs)[:_TEXT_QUALITY_MAX_INPUT]


class EvalScopeRunner(TestRunner):
    """Run evalscope (accuracy) against a running OpenAI-compatible server."""

    name = "evalscope"
    tool_label = "evalscope"

    # ------------------------------------------------------------------ #
    # dataset / arg resolution
    # ------------------------------------------------------------------ #
    @staticmethod
    def _task(ds: DatasetConfig) -> str:
        """The evalscope task name (``--datasets`` value): the tool-agnostic
        ``dataset_name`` or the dataset key itself (so a dataset named
        after its task needs no extra field)."""
        return ds.dataset_name or ds.name

    @staticmethod
    def _effective(ds: DatasetConfig, case: Optional[TestCase]) -> dict:
        """Effective evalscope params for one case (``evalscope_args``
        block schema, CLI-mirror semantics).

        Base = the dataset's ``evalscope_args:`` block (the top-level
        ``evalscope:`` common block is already deep-merged into it at load
        time), then the case's ``evalscope_args:`` block — a deep merge,
        per key.
        """
        return merge_evalscope_config(
            getattr(ds, "evalscope_args", None) or {},
            getattr(case, "evalscope_args", None) or {})

    @staticmethod
    def _dataset_dir(cfg: dict) -> str:
        """evalscope --dataset-dir (processed-file cache) — OUTSIDE the repo."""
        return (cfg.get("dataset_dir")
                or os.path.join(veriflow_cache_dir(), "evalscope"))

    @staticmethod
    def _resolve_dataset_id(task: str, ds: DatasetConfig,
                            download: bool = True) -> tuple[Optional[str], str]:
        """Raw-first, local-first dataset_id resolution (see module docstring).

        The data source is the dataset-level ``modelscope_dataset_id`` FIELD
        (not a block key — the loader rejects it there); ``download=False``
        only *reports* the plan (keeps ``--dry-run`` side-effect free),
        ``download=True`` installs the raw snapshot on first use.
        """
        raw = (ds.modelscope_dataset_id or "").strip()
        if raw and os.path.exists(raw):
            return raw, f"local path (explicit modelscope_dataset_id): {raw}"
        return ensure_raw_dataset(task, repo_id=raw or None, download=download)

    def _build_dataset_args(self, task: str, ds: DatasetConfig,
                            payload: Optional[dict],
                            download: bool = True) -> tuple[dict, str]:
        """Wrap the dict-form ``dataset_args`` payload for ``--dataset-args``.

        The block's ``dataset_args`` dict is the INNER payload (e.g.
        ``{subset_list: [high]}``); this wraps it as ``{task: payload}`` and
        injects the resolved ``dataset_id`` — veriflow's raw store stays the
        authoritative data source (a payload-borne dataset_id is overwritten
        with a warning).
        """
        args: dict = dict(payload or {})
        dataset_id, note = self._resolve_dataset_id(task, ds, download=download)
        if dataset_id:
            if "dataset_id" in args:
                logger.warning("[evalscope] dataset_args payload carries its "
                               "own dataset_id %r — overwritten with the "
                               "resolved %r (the data source is managed by "
                               "veriflow's dataset store)",
                               args["dataset_id"], dataset_id)
            args["dataset_id"] = dataset_id
        return {task: args}, note

    # ------------------------------------------------------------------ #
    def build_command(self, case: TestCase, model_config: ModelConfig,
                      dataset_config: Optional[DatasetConfig],
                      spec_method: SpecMethod, output_dir: str,
                      download: bool = True) -> list[str]:
        """Build the ``evalscope eval ...`` command list.

        ``download=False`` keeps the command build side-effect free
        (``--dry-run``): a missing raw store is only *reported*, not fetched.
        """
        ds = dataset_config or DatasetConfig(name="default")
        task = self._task(ds)
        # evalscope sends `--model` as the `model` field in API requests, so
        # it must match the vLLM served_model_name (defaults to the model path).
        model_name = model_config.served_model_name or model_config.path
        # `--model-id` names the report directory under <work_dir>/reports/;
        # sanitize it so a model *path* never escapes the work dir.
        model_id = re.sub(r"[^\w.-]+", "_", str(model_name)) or "model"
        api_url = self.api_url

        # merged evalscope params: top-level common block < dataset block
        # (both merged at load) < case `evalscope_args:` block
        cfg = self._effective(ds, case)
        # plain flag with a runner default — setdefault so the generic tail
        # loop below emits it (same value the fixed head flag used to carry)
        cfg.setdefault("dataset_dir",
                       os.path.join(veriflow_cache_dir(), "evalscope"))

        cmd = [
            "evalscope", "eval",
            "--model", model_name,
            "--model-id", model_id,
            "--api-url", api_url,
            "--api-key", self.api_key or "EMPTY",
            "--eval-type", "openai_api",
            "--datasets", task,
            "--work-dir", output_dir,
            "--no-timestamp",
        ]
        # --dataset-args / --generation-config carry JSON. dict form =
        # structured (dataset_args: the INNER payload, wrapped with the task
        # key + injected dataset_id); string form = verbatim CLI value (no
        # wrapping, no injection — bypasses the raw store unless it carries
        # its own dataset_id).
        dataset_args_cfg = cfg.get("dataset_args")
        if isinstance(dataset_args_cfg, str):
            cmd += ["--dataset-args", dataset_args_cfg]
            dataset_note = "dataset-args passed verbatim (string form)"
        else:
            dataset_args, dataset_note = self._build_dataset_args(
                task, ds, dataset_args_cfg, download=download)
            cmd += ["--dataset-args", json.dumps(dataset_args)]
        if "generation_config" in cfg:
            gen = cfg["generation_config"]
            cmd += ["--generation-config",
                    gen if isinstance(gen, str) else json.dumps(gen)]
        # `limit`: when any block level carries one, the generic tail below
        # emits it — suppress the case/dataset `limit` FIELDS so the flag is
        # never emitted twice (a double `--limit` silently evaluates only
        # the last one, the pitfall this schema unifies away).
        use_limit = case.limit if case.limit is not None else ds.limit
        if "limit" in cfg:
            if use_limit is not None:
                logger.warning("[evalscope] case/dataset limit field (%s) "
                               "ignored: the merged evalscope_args already "
                               "carry 'limit: %s'",
                               use_limit, cfg["limit"])
        elif use_limit is not None:
            cmd += ["--limit", str(use_limit)]
        # every other key is a plain evalscope CLI flag — the evalscope CLI
        # spells flags with dashes, so underscores in keys are converted
        # (`eval_batch_size` -> `--eval-batch-size`). Veriflow-managed flags
        # (model/api-url/...) are dropped at load time by the block guards;
        # this runner-side check is the same guard again (a second --model
        # would silently win in argparse).
        skip = {"dataset_args", "generation_config"}  # JSON flags, above
        for key in cfg:
            if key in EVALSCOPE_MANAGED_FLAGS:
                logger.warning("[evalscope] key '%s' is managed by veriflow "
                               "(the runner builds it) — dropped from the "
                               "merged evalscope params", key)
                skip.add(key)
        append_flags(cmd, cfg, skip=skip)
        logger.info("[evalscope] dataset resolution: %s", dataset_note)
        return cmd

    def build_command_preview(self, case: TestCase, model_config: ModelConfig,
                              dataset_config: Optional[DatasetConfig],
                              spec_method: SpecMethod) -> list[str]:
        """Preview for ``--dry-run`` (no downloads, no side effects)."""
        return self.build_command(case, model_config, dataset_config,
                                  spec_method, output_dir=".", download=False)

    # ------------------------------------------------------------------ #
    # text-quality scan (乱码 / 重复 / 火星文) — report-only
    # ------------------------------------------------------------------ #
    def analyze_text_quality(self, output_dir: str,
                             max_examples: int = 5) -> Optional[dict]:
        """Scan every evaluated sample's MODEL OUTPUT text.

        Reads the per-sample ``reviews`` (preferred) or ``predictions``
        jsonl evalscope wrote under ``output_dir`` and runs the
        :mod:`veriflow.text_quality` detectors on each sample's final
        output, returning an aggregated summary (counts per category plus
        example snippets). Dataset inputs and reasoning chains are NOT
        scanned (inputs are corpus content; reasoning is not the delivered
        answer). ``None`` when no sample files exist. Purely informational
        — the caller stores it, the verdict never reads it.
        """
        files, kind = find_review_files(output_dir)
        if not files:
            logger.info("[evalscope] no reviews/predictions jsonl under %s — "
                        "skipping text-quality scan", output_dir)
            return None

        collector = TextQualityCollector(max_examples=max_examples)
        for fpath in files:
            for entry in _iter_jsonl(fpath):
                if not isinstance(entry, dict):
                    continue
                sid = collector.note_sample()
                index = entry.get("index")
                # Only the model's final output is scanned: dataset inputs
                # legitimately contain control chars / long runs in some
                # corpora (e.g. longbench documents), and reasoning chains
                # are not part of the delivered answer.
                _inputs, outputs, _reasonings = extract_sample_texts(entry)
                for text in outputs:
                    collector.add("output", text, index=index, sample=sid)

        summary = collector.summary()
        summary["source_dir"] = kind
        summary["files"] = [os.path.basename(f) for f in files]
        logger.info("[evalscope] text-quality scan: %d sample(s) in %d file(s), "
                    "%d flagged sample(s) [%s]",
                    summary["samples_checked"], len(files),
                    summary["flagged_samples"], summary["source_dir"])
        return summary

    # ------------------------------------------------------------------ #
    def run(self, case: TestCase, model_config: ModelConfig,
            dataset_config: DatasetConfig, spec_method: SpecMethod,
            output_dir: str) -> CaseResult:
        self._ensure_dir(output_dir)
        result = CaseResult(case_name=case.name, tool=self.name)

        ds = dataset_config or DatasetConfig(name="default")
        task = self._task(ds)
        logger.info("[evalscope] task=%s model=%s output_dir=%s timeout=%s",
                    task, model_config.name, output_dir,
                    case.tool_timeout if case.tool_timeout else "unbounded (default)")

        if shutil.which("evalscope") is None:
            result.error = ("evalscope binary not found on PATH. Install "
                            "evalscope (pip install evalscope) or extend PATH.")
            logger.error("[evalscope] %s", result.error)
            return result

        # ensure the out-of-repo cache dir exists (evalscope writes its
        # arrow/image caches there on the remote-fallback path)
        cfg = self._effective(ds, case)
        os.makedirs(self._dataset_dir(cfg), exist_ok=True)

        cmd = self.build_command(case, model_config, dataset_config,
                                 spec_method, output_dir)
        # recorded copy masks the --api-key value (online services): the
        # real command runs, the report/log never shows the token.
        result.commands = [("", self.redact(cmd))]

        logger.info("Running evalscope: %s",
                    " ".join(shlex.quote(c) for c in result.commands[0][1]))
        start = time.time()
        # per-invocation timeout; 0/null (default) => unbounded. All
        # stdout+stderr is teed to <output_dir>/evalscope.log — kept even
        # when the run times out, so failures can be diagnosed afterwards.
        timeout = _timeout(case)
        tool = self._run_tool(cmd, output_dir, timeout=timeout, tail_bytes=65536)
        result.duration_s = time.time() - start
        fail = self._tool_failed_result(result, tool, timeout)
        if fail:
            return fail

        result.raw = {"raw_stdout_tail": tool.output[-4000:],
                      "_tool_log": tool.log_path}
        if tool.output:
            logger.info("evalscope stdout (tail):\n%s", tool.output[-2000:])

        # Parse report JSON(s) written under <output_dir>/reports — primary.
        report_files = find_report_files(output_dir)
        task_results: dict = {}
        for fpath in report_files:
            try:
                with open(fpath) as f:
                    report = json.load(f)
            except Exception as e:
                logger.warning("Failed to read evalscope report %s: %s", fpath, e)
                continue
            name = report.get("dataset_name") or os.path.splitext(
                os.path.basename(fpath))[0]
            task_results[name] = parse_evalscope_report(report)
            # keep the full report in the result for the veriflow report page
            result.raw.setdefault("reports", []).append(report)
            logger.info("evalscope report file: %s (score=%s)", fpath,
                        task_results[name].get("score"))

        # Fallback: parse the printed stdout table (older evalscope).
        if not task_results and tool.output:
            task_results = parse_evalscope_table(tool.output)
            if task_results:
                logger.info("evalscope: no report JSON found; used stdout table")

        if task_results:
            result.raw["task_results"] = task_results
            logger.info("evalscope parsed results: %s", task_results)
        else:
            result.error = ("evalscope produced no parsable results "
                            "(no report JSON under reports/, no stdout table). "
                            f"Full log: {tool.log_path}")
            logger.error("[evalscope] %s", result.error)

        # Per-sample text-quality scan (乱码/重复/火星文/协议标记).
        # Report-only (stored on raw → case_result.json + the report, never
        # consulted by the criteria evaluator, so it cannot flip a verdict),
        # and OPT-IN: it runs only when the project config sets
        # `text_quality: true` (baked into the case at load time).
        if getattr(case, "text_quality_enabled", False):
            tq = self.analyze_text_quality(output_dir)
            if tq:
                result.raw["text_quality"] = tq
        else:
            logger.info("[evalscope] text-quality scan disabled — set "
                        "`text_quality: true` in the config to enable")
        return result
