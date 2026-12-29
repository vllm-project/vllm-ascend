"""evalscope perf runner (performance).

Drives ``evalscope perf`` (modelscope/evalscope 1.x) against a running
OpenAI-compatible vLLM server — same CLI family as the accuracy runner
(``veriflow/runners/evalscope.py``), but for load/latency testing:
concurrent chat-completion requests driven from a dataset file, with
TTFT/TPOT/ITL/throughput statistics.

Command shape::

    evalscope perf --model <served_model_name> --api openai \\
        --url http://<host>:<port>/v1 --api-key EMPTY \\
        --dataset openqa --dataset-path <jsonl> \\
        --number <N> --parallel <C> \\
        --tokenizer-path <model_path> \\
        --outputs-dir <output_dir> --no-timestamp [--stream|--no-stream]

``--dataset`` selects the prompt-source plugin (``openqa`` reads
``item['question']`` from each JSONL line — matches the GSM8K.jsonl
perf corpus; ``custom`` reads raw text lines; see ``evalscope perf
--help`` for the rest). The URL gets ``/chat/completions`` auto-appended
by evalscope.

``dataset_path`` is tool-agnostic (``veriflow/dataset_store.py``): a
plain ``.jsonl/.json/.txt/.csv`` corpus file is used as-is; a ``.parquet``
file or a raw-store directory (e.g. ``datasets/gsm8k`` — pair it with
``dataset_subset``/``dataset_split``) is derived into a JSONL in the
out-of-repo cache (``~/.cache/veriflow/perf``), all columns preserved.

Results: each (number, parallel) combination writes
``<outputs_dir>/<name>/parallel_<c>_number_<n>/benchmark_summary.json``
whose keys are the human-named constants from
``evalscope.perf.utils.perf_constants.Metrics`` ('Avg TTFT (ms)', ...).
We normalize them into veriflow's canonical metric names and expose them
as ``task_results[<dataset>][...]`` plus a flat ``metrics``-style dict
(see ``veriflow/metrics.py`` METRIC_ALIASES), so criteria can use e.g.
``request_throughput >= 1`` or ``mean_ttft_ms < 5000``.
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

from veriflow.config import ModelConfig, SpecMethod, TestCase, DatasetConfig
from veriflow.dataset_store import resolve_perf_corpus
from veriflow.runners.base import (CaseResult, TestRunner, _timeout,
                                   append_flags, bench_arg)

logger = logging.getLogger(__name__)

# benchmark_summary.json key (evalscope perf_constants.Metrics) -> veriflow
# canonical metric name (kept aligned with veriflow/metrics.py aliases).
PERF_KEY_MAP = {
    "Test Duration (s)": "duration_s",
    "Concurrency": "concurrency",
    "Request Rate (req/s)": "request_rate",
    "Total Requests": "total_requests",
    "Success Requests": "completed",
    "Failed Requests": "failed_requests",
    "Req Throughput (req/s)": "request_throughput",
    "Avg Latency (s)": "avg_latency_s",
    "Avg Input Tokens": "avg_input_tokens",
    "Output Throughput (tok/s)": "output_throughput",
    "Total Throughput (tok/s)": "total_token_throughput",
    "Avg TTFT (ms)": "mean_ttft_ms",
    "Avg TPOT (ms)": "mean_tpot_ms",
    "Avg ITL (ms)": "mean_itl_ms",
    "Avg Output Tokens": "avg_output_tokens",
    "Spec. Accept Rate": "spec_accept_rate",
}


def find_perf_summaries(outputs_dir: str) -> list[str]:
    """All ``benchmark_summary.json`` files under a perf outputs dir."""
    pattern = os.path.join(outputs_dir, "**", "benchmark_summary.json")
    return sorted(glob.glob(pattern, recursive=True))


def parse_perf_summary(summary: dict) -> dict:
    """Normalize one benchmark_summary.json into canonical metric names.

    Unknown keys are kept as-is (snake_cased) so new evalscope metrics
    still surface in the report.
    """
    metrics: dict = {}
    for key, value in summary.items():
        if not isinstance(value, (int, float, bool)):
            continue
        name = PERF_KEY_MAP.get(key)
        if name is None:
            name = re.sub(r"[^\w]+", "_", key).strip("_").lower()
        metrics[name] = value
    return metrics


def _snake(text: str) -> str:
    return re.sub(r"[^\w]+", "_", text).strip("_").lower() or "perf"


class EvalScopePerfRunner(TestRunner):
    """Run ``evalscope perf`` against a running OpenAI-compatible server."""

    name = "evalscope_perf"
    tool_label = "evalscope perf"

    # ------------------------------------------------------------------ #
    @staticmethod
    def _resolve_corpus(ds: DatasetConfig,
                        download: bool = True) -> tuple[Optional[str], str]:
        """Resolve the perf prompt corpus (see ``dataset_store``).

        ``download=False`` only reports the plan — keeps ``--dry-run``
        side-effect free (no raw-store fetch, no JSONL derivation).
        """
        raw_path = ds.dataset_path or ds.local_path
        if not raw_path:
            return None, "no dataset_path (perf plugin default source)"
        return resolve_perf_corpus(raw_path, ds.dataset_subset,
                                    ds.dataset_split, derive=download,
                                    download=download)

    def build_command(self, case: TestCase, model_config: ModelConfig,
                      dataset_config: Optional[DatasetConfig],
                      spec_method: SpecMethod, output_dir: str,
                      derive: bool = True) -> list[str]:
        """Build the ``evalscope perf ...`` command list."""
        ds = dataset_config or DatasetConfig(name="default")
        # evalscope sends `--model` as the `model` field in API requests, so
        # it must match the vLLM served_model_name (defaults to the model path).
        model_name = model_config.served_model_name or model_config.path
        url = self.api_url

        # prompt source: dataset plugin + corpus (jsonl as-is, or derived
        # from raw parquet — openqa reads item['question'] per line).
        plugin = ds.evalscope_perf_dataset or "openqa"
        dataset_path, corpus_note = self._resolve_corpus(ds, download=derive)
        logger.info("[evalscope_perf] corpus resolution: %s", corpus_note)

        # The tool's arguments live in the `evalscope_perf_args:` blocks
        # (dataset level, case level on top — case wins per key). The load
        # knobs `number`/`parallel` are emitted as head flags below and
        # skipped by the generic tail, so they appear exactly once even when
        # both levels set them; the case's `limit` (the CLI --limit
        # fallback) feeds `number` when the blocks don't.
        merged = {**(ds.evalscope_perf_args or {}),
                  **(case.evalscope_perf_args or {})}
        number = bench_arg(merged, "number") or case.limit or 8
        parallel = bench_arg(merged, "parallel") or 1

        cmd = [
            "evalscope", "perf",
            "--model", model_name,
            "--api", "openai",
            "--url", url,
            "--api-key", self.api_key or "EMPTY",
            "--dataset", plugin,
            "--number", str(number),
            "--parallel", str(parallel),
            "--outputs-dir", output_dir,
            "--no-timestamp",
        ]
        # tokenizer for local token counting; omitted when the model entry
        # carries no path (external-server setups may have no local copy —
        # evalscope then falls back to its own default).
        if model_config.path:
            cmd += ["--tokenizer-path", model_config.path]
        if dataset_path:
            cmd += ["--dataset-path", dataset_path]
        # remaining passthrough flags (max_tokens, stream, seed, ...) — the
        # evalscope CLI spells flags with dashes, so underscores in keys are
        # converted (`max_tokens` -> `--max-tokens`).
        append_flags(cmd, merged, skip={"number", "parallel"})
        return cmd

    def build_command_preview(self, case: TestCase, model_config: ModelConfig,
                              dataset_config: Optional[DatasetConfig],
                              spec_method: SpecMethod) -> list[str]:
        """Preview for ``--dry-run`` (no derivation, no side effects)."""
        return self.build_command(case, model_config, dataset_config,
                                  spec_method, output_dir=".", derive=False)

    # ------------------------------------------------------------------ #
    def run(self, case: TestCase, model_config: ModelConfig,
            dataset_config: DatasetConfig, spec_method: SpecMethod,
            output_dir: str) -> CaseResult:
        self._ensure_dir(output_dir)
        result = CaseResult(case_name=case.name, tool=self.name)

        ds = dataset_config or DatasetConfig(name="default")
        plugin = ds.evalscope_perf_dataset or "openqa"
        logger.info("[evalscope_perf] model=%s dataset=%s(%s) output_dir=%s timeout=%s",
                    model_config.name, plugin,
                    ds.dataset_path or ds.local_path or "<default>", output_dir,
                    case.tool_timeout if case.tool_timeout else "unbounded (default)")

        if shutil.which("evalscope") is None:
            result.error = ("evalscope binary not found on PATH. Install "
                            "evalscope (pip install evalscope) or extend PATH.")
            logger.error("[evalscope_perf] %s", result.error)
            return result

        # resolve the prompt corpus up front so an unresolvable dataset_path
        # fails loudly instead of silently falling back to the plugin default
        dataset_path, corpus_note = self._resolve_corpus(ds, download=True)
        logger.info("[evalscope_perf] corpus resolution: %s", corpus_note)
        if (ds.dataset_path or ds.local_path) and not dataset_path:
            result.error = f"cannot resolve perf dataset_path: {corpus_note}"
            logger.error("[evalscope_perf] %s", result.error)
            return result

        cmd = self.build_command(case, model_config, dataset_config,
                                 spec_method, output_dir)
        # recorded copy masks the --api-key value (online services): the
        # real command runs, the report/log never shows the token.
        result.commands = [("", self.redact(cmd))]

        logger.info("Running evalscope perf: %s",
                    " ".join(shlex.quote(c) for c in result.commands[0][1]))
        start = time.time()
        # per-invocation timeout; 0/null (default) => unbounded. All
        # stdout+stderr is teed to <output_dir>/evalscope_perf.log.
        timeout = _timeout(case)
        tool = self._run_tool(cmd, output_dir, timeout=timeout)
        result.duration_s = time.time() - start
        fail = self._tool_failed_result(result, tool, timeout)
        if fail:
            return fail

        result.raw = {"raw_stdout_tail": tool.output[-4000:],
                      "_tool_log": tool.log_path}
        if tool.output:
            logger.info("evalscope perf stdout (tail):\n%s", tool.output[-2000:])

        # Parse every benchmark_summary.json written under output_dir
        # (one per parallel_N_number_M combination when sweeping).
        summaries = find_perf_summaries(output_dir)
        perf_metrics: dict = {}
        for fpath in summaries:
            try:
                with open(fpath) as f:
                    summary = json.load(f)
            except Exception as e:
                logger.warning("Failed to read perf summary %s: %s", fpath, e)
                continue
            parsed = parse_perf_summary(summary)
            result.raw.setdefault("perf_summaries", []).append(
                {"file": fpath, "metrics": parsed})
            # single-combination runs are the norm: expose metrics flat;
            # with several combinations the last (highest parallel) wins for
            # flat access, and each is addressable by its run name.
            perf_metrics.update(parsed)
            run_name = os.path.basename(os.path.dirname(fpath))
            perf_metrics.setdefault("runs", {})[run_name] = parsed
            logger.info("evalscope perf summary: %s -> %s", fpath, parsed)

        if perf_metrics:
            # flat top-level metrics (vllm-bench style) so criteria can use
            # canonical names (output_throughput, mean_ttft_ms, ...) via
            # METRIC_ALIASES; plus <task>.<metric> addressing via task_results.
            runs = perf_metrics.pop("runs", {})
            result.raw.update(perf_metrics)
            result.raw["task_results"] = {_snake(ds.name or "perf"): dict(perf_metrics)}
            if runs:
                result.raw["perf_runs"] = runs
            logger.info("evalscope perf parsed metrics: %s", perf_metrics)
        else:
            result.error = ("evalscope perf produced no benchmark_summary.json "
                            f"under {output_dir}. Full log: {tool.log_path}")
            logger.error("[evalscope_perf] %s", result.error)
        return result
