"""lm-evaluation-harness runner (accuracy)."""

from __future__ import annotations

import json
import logging
import os
import shlex
import time
from typing import Optional

from veriflow.config import ModelConfig, SpecMethod, TestCase, DatasetConfig
from veriflow.runners.base import CaseResult, TestRunner, _timeout

logger = logging.getLogger(__name__)


class LMEvalRunner(TestRunner):
    """Run lm-evaluation-harness against a running server (OpenAI compat).

    The server is driven through lm_eval's ``local-completions`` model type,
    which posts completion requests to ``{base_url}/v1/completions``.
    """

    name = "lm_eval"
    tool_label = "lm_eval"

    # ------------------------------------------------------------------ #
    def _completions_url(self) -> str:
        return f"{self.api_url}/completions"

    def build_command(
        self,
        case: TestCase,
        model_config: ModelConfig,
        dataset_config: Optional[DatasetConfig],
        spec_method: SpecMethod,
        output_dir: str,
        *,
        log_samples: bool = True,
    ) -> list[str]:
        """Build the ``lm_eval run ...`` command list.

        ``log_samples`` controls ``--log_samples`` (keep it on for real runs;
        dry-run previews pass False so the preview stays a pure preview).
        """
        ds = dataset_config or DatasetConfig(name="default")
        base_url = self._completions_url()
        if ds.lm_eval_model_args:
            # Verbatim override — substitute the running server's URL.
            model_args = ds.lm_eval_model_args.replace("{base_url}", base_url)
        else:
            # the model name requests ask for: the served name (what the
            # server registers — incl. an external_server.model override),
            # else the local path; tokenizer only when a local copy exists.
            model_name = model_config.served_model_name or model_config.path
            model_args = (
                f"model={model_name},base_url={base_url},tokenizer_backend=huggingface"
            )
            if model_config.path:
                model_args += f",tokenizer={model_config.path}"
        cmd = [
            "lm_eval",
            "run",
            "--model",
            "local-completions",
            "--model_args",
            model_args,
            "--tasks",
            ds.lm_eval_task,
            "--output_path",
            output_dir,
        ]
        if log_samples:
            cmd.append("--log_samples")
        if ds.num_fewshot > 0:
            cmd += ["--num_fewshot", str(ds.num_fewshot)]
        use_limit = case.limit if case.limit is not None else ds.limit
        if use_limit is not None:
            cmd += ["--limit", str(use_limit)]
        if ds.gen_kwargs:
            cmd += ["--gen_kwargs", ds.gen_kwargs]
        return cmd

    def build_command_preview(
        self,
        case: TestCase,
        model_config: ModelConfig,
        dataset_config: Optional[DatasetConfig],
        spec_method: SpecMethod,
    ) -> list[str]:
        """Preview (no ``--log_samples``) for ``--dry-run``."""
        return self.build_command(
            case,
            model_config,
            dataset_config,
            spec_method,
            output_dir=".",
            log_samples=False,
        )

    # ------------------------------------------------------------------ #
    def run(
        self,
        case: TestCase,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        spec_method: SpecMethod,
        output_dir: str,
    ) -> CaseResult:
        self._ensure_dir(output_dir)
        result = CaseResult(case_name=case.name, tool=self.name)

        logger.info(
            "[lm_eval] task=%s model=%s output_dir=%s timeout=%s",
            dataset_config.lm_eval_task if dataset_config else "(none)",
            model_config.name,
            output_dir,
            case.tool_timeout if case.tool_timeout else "unbounded (default)",
        )
        cmd = self.build_command(
            case,
            model_config,
            dataset_config,
            spec_method,
            output_dir,
            log_samples=True,
        )
        result.commands = [("", self.redact(cmd))]

        logger.info(
            "Running lm_eval: %s",
            " ".join(shlex.quote(c) for c in result.commands[0][1]),
        )
        start = time.time()
        # per-invocation timeout; 0/null (default) => unbounded. All
        # stdout+stderr is teed to <output_dir>/lm_eval.log.
        timeout = _timeout(case)
        tool = self._run_tool(cmd, output_dir, timeout=timeout)
        result.duration_s = time.time() - start
        fail = self._tool_failed_result(result, tool, timeout)
        if fail:
            return fail

        result.raw = {
            "raw_stdout_tail": tool.output[-4000:],
            "_tool_log": tool.log_path,
        }
        if tool.output:
            logger.info("lm_eval stdout (tail):\n%s", tool.output[-2000:])
        # Find the results json
        for root, _dirs, files in os.walk(output_dir):
            for fname in files:
                if fname.startswith("results") and fname.endswith(".json"):
                    try:
                        with open(os.path.join(root, fname)) as f:
                            data = json.load(f)
                        result.raw["results_json"] = data
                        result.raw["task_results"] = data.get("results", {})
                        logger.info(
                            "lm_eval result file: %s", os.path.join(root, fname)
                        )
                        # print a concise task summary
                        for task_name, task_metrics in data.get("results", {}).items():
                            logger.info(
                                "lm_eval result task=%s: %s", task_name, task_metrics
                            )
                    except Exception as exc:
                        logger.warning("Failed to parse %s: %s", fname, exc)
        return result
