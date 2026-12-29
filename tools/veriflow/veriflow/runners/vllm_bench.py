"""vLLM bench serve runner (performance / throughput)."""
from __future__ import annotations

import glob
import json
import logging
import os
import shlex
import time
from typing import Optional

from veriflow.config import ModelConfig, SpecMethod, TestCase, DatasetConfig
from veriflow.runners.base import (CaseResult, TestRunner, _timeout,
                                   append_flags)

logger = logging.getLogger(__name__)


class VLLMBenchRunner(TestRunner):
    """Run ``vllm bench serve`` against a running server."""

    name = "vllm_bench"
    tool_label = "vllm bench serve"

    def __init__(self, node, base_url: str, port: int,
                 api_base_url: Optional[str] = None,
                 api_key: Optional[str] = None):
        super().__init__(node, base_url, port, api_base_url, api_key)
        self.vllm_bin = node.vllm_bin or "vllm"

    def run(self, case: TestCase, model_config: ModelConfig,
            dataset_config: DatasetConfig, spec_method: SpecMethod,
            output_dir: str) -> CaseResult:
        self._ensure_dir(output_dir)
        result = CaseResult(case_name=case.name, tool=self.name)

        logger.info("[vllm_bench] model=%s dataset=%s output_dir=%s timeout=%s",
                    model_config.name, dataset_config.name if dataset_config else "(none)",
                    output_dir,
                    case.tool_timeout if case.tool_timeout else "unbounded (default)")
        cmd = self.build_command(case, model_config, dataset_config, spec_method,
                                  output_dir, save=True)
        result.commands = [("", self.redact(cmd))]
        logger.info("Running vllm bench serve: %s",
                    " ".join(shlex.quote(c) for c in result.commands[0][1]))
        start = time.time()
        # per-invocation timeout; 0/null (default) => unbounded (long
        # runs / huge evals). long_stability caps each iteration, not its
        # loop. All stdout+stderr is teed to <output_dir>/vllm_bench.log.
        timeout = _timeout(case)
        tool = self._run_tool(cmd, output_dir, timeout=timeout)
        result.duration_s = time.time() - start

        if tool.output:
            logger.info("vllm bench stdout (tail):\n%s", tool.output[-3000:])
        fail = self._tool_failed_result(result, tool, timeout)
        if fail:
            return fail
        result.raw = {"_tool_log": tool.log_path}

        result_file = os.path.join(output_dir, "vllm_bench_result.json")
        if not os.path.exists(result_file):
            jsons = sorted(glob.glob(os.path.join(output_dir, "*.json")))
            if jsons:
                result_file = jsons[-1]
            else:
                result.error = (
                    "vllm bench serve completed but no result JSON was produced.\n"
                    f"output (tail):\n{tool.output[-2000:]}\n"
                    f"Full log: {tool.log_path}"
                )
                return result

        try:
            with open(result_file) as f:
                result.raw = json.load(f)
            result.raw["_result_file"] = result_file
            result.raw["_tool_log"] = tool.log_path
            logger.info("vllm bench result file: %s", result_file)
            logger.info("vllm bench result: completed=%s, mean_ttft_ms=%s, "
                        "mean_tpot_ms=%s, output_throughput=%s, "
                        "total_token_throughput=%s",
                        result.raw.get("completed"),
                        result.raw.get("mean_ttft_ms"),
                        result.raw.get("mean_tpot_ms"),
                        result.raw.get("output_throughput"),
                        result.raw.get("total_token_throughput"))
        except Exception as exc:
            result.error = f"Failed to parse vllm bench result JSON: {exc}"
        return result

    # ------------------------------------------------------------------ #
    def build_command(self, case: TestCase, model_config: ModelConfig,
                      dataset_config: DatasetConfig, spec_method: SpecMethod,
                      output_dir: str, *, save: bool = True) -> list[str]:
        """Build the ``vllm bench serve`` command for this case.

        ``save=False`` omits the ``--save-result`` / result-dir flags so
        the command can be previewed (``--dry-run``) without an output dir.
        """
        # The model name the server exposes: prefer a served-model-name if
        # set (the server registers the model under this name), else the path.
        model_for_bench = model_config.served_model_name or model_config.path

        dataset_name = dataset_config.dataset_name or "spec_bench" \
            if dataset_config else "spec_bench"
        dataset_path = dataset_config.dataset_path if dataset_config else None
        if dataset_path and not os.path.isabs(dataset_path) and dataset_name != "hf":
            dataset_path = os.path.abspath(dataset_path)

        # Explicit bench args (per-case `vllm_bench_args` + the project's
        # common `vllm_bench:` block, merged at load) are the tool's real
        # argument channel; the only mapped field left is `limit` (the CLI
        # --limit fallback): when the args already carry `num_prompts`, the
        # fallback is not also emitted (it would duplicate the flag).
        arg_keys = {str(k).lstrip("-").replace("-", "_")
                    for k in (case.vllm_bench_args or {})}
        cmd = [self.vllm_bin, "bench", "serve"]
        # --model omitted when unknown (an external server with no
        # served_model_name/path): vllm bench then picks the first model
        # from the server's /v1/models endpoint.
        if model_for_bench:
            cmd += ["--model", model_for_bench]
        cmd += ["--dataset-name", dataset_name]
        if not self.api_base_url:
            cmd += ["--port", str(self.port)]
        if save:
            cmd += ["--save-result",
                    "--result-dir", output_dir,
                    "--result-filename", "vllm_bench_result.json"]
        # bench serve talks to localhost:<port> for a local server; for a
        # remote server point it at the remote host. An explicit API root
        # (online service) replaces both: bench appends its --endpoint
        # (/v1/completions) itself, so strip ONE trailing /v1 from the
        # OpenAI-SDK-convention root. https is detected from the scheme.
        if self.api_base_url:
            root = self.api_base_url.rstrip("/")
            if root.lower().endswith("/v1"):
                root = root[:-len("/v1")]
            cmd += ["--base-url", root]
        elif not self.node.is_local:
            cmd += ["--host", self.node.host]

        if dataset_path:
            cmd += ["--dataset-path", dataset_path]
        if model_config.trust_remote_code:
            cmd.append("--trust-remote-code")

        if case.limit and "num_prompts" not in arg_keys:
            cmd += ["--num-prompts", str(case.limit)]

        if dataset_name == "spec_bench":
            if dataset_config and dataset_config.dataset_category:
                cmd += ["--spec-bench-category", dataset_config.dataset_category]
            if dataset_config and dataset_config.spec_bench_output_len:
                cmd += ["--spec-bench-output-len",
                        str(dataset_config.spec_bench_output_len)]

        # per-case bench args (keys -> CLI flags), passed through verbatim
        # (vllm bench's FlexibleArgumentParser accepts underscore and dash
        # spellings alike, so keys keep their YAML spelling).
        append_flags(cmd, case.vllm_bench_args, underscore_to_dash=False)
        return cmd

    def build_command_preview(self, case: TestCase, model_config: ModelConfig,
                              dataset_config: DatasetConfig,
                              spec_method: SpecMethod) -> list[str]:
        """Command for --dry-run (no output dir / no save flags)."""
        return self.build_command(case, model_config, dataset_config,
                                   spec_method, output_dir="(dry-run)",
                                   save=False)
