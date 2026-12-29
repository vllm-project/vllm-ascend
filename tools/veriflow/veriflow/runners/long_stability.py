"""Long-stability runner.

Repeatedly runs a performance bench (default: vllm_bench) for a configured
duration (``duration_hours``). Each iteration's raw metrics are collected;
the case passes only if every iteration both succeeded (no error) and met
the acceptance criteria. The aggregate result carries the worst (min)
value of each metric across iterations — stability means the worst case
must still satisfy the criteria.

Each iteration runs with a different ``--seed`` (base + iteration - 1,
base = the case's explicit ``seed`` bench arg, 0 when unset): vllm bench
seeds its dataset sampling from ``--seed`` (fixed default 0), so identical
args would send byte-identical requests every round. The seeds are
deterministic per iteration index, so runs stay reproducible while the
load varies across rounds.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time

from veriflow.config import ModelConfig, SpecMethod, TestCase, DatasetConfig
from veriflow.runners.base import CaseResult, TestRunner
from veriflow.runners.vllm_bench import VLLMBenchRunner

logger = logging.getLogger(__name__)


def _bench_seed(args: dict) -> int | None:
    """The explicit ``seed`` value in bench args (dash/underscore spellings
    both count), else ``None``."""
    for k, v in (args or {}).items():
        if str(k).lstrip("-").replace("-", "_") == "seed":
            try:
                return int(v)
            except (TypeError, ValueError):
                return None
    return None


class LongStabilityRunner(TestRunner):
    """Loop a perf bench for ``case.duration_hours`` hours."""

    name = "long_stability"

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
            "[long_stability] duration_hours=%s model=%s dataset=%s",
            case.duration_hours,
            model_config.name,
            dataset_config.name if dataset_config else "(none)",
        )
        inner = VLLMBenchRunner(
            self.node, self.base_url, self.port, self.api_base_url, self.api_key
        )
        # Vary the load each round: iteration i runs with --seed base+i-1.
        base_seed = _bench_seed(case.vllm_bench_args)
        if base_seed is None:
            base_seed = 0
        deadline = time.time() + case.duration_hours * 3600.0
        iteration = 0
        iterations_raw = []
        errors = []

        logger.info(
            "[long_stability] starting loop until %s (per-iteration seed: %d + i-1)",
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(deadline)),
            base_seed,
        )
        while time.time() < deadline:
            iteration += 1
            it_dir = os.path.join(output_dir, f"iter_{iteration:03d}")
            # strip any explicit seed spelling, then set this round's seed
            it_args = {
                k: v
                for k, v in (case.vllm_bench_args or {}).items()
                if str(k).lstrip("-").replace("-", "_") != "seed"
            }
            it_args["seed"] = base_seed + iteration - 1
            it_case = dataclasses.replace(case, vllm_bench_args=it_args)
            logger.info(
                "[long_stability] iteration %d starts (seed=%d)",
                iteration,
                it_args["seed"],
            )
            it_res = inner.run(
                it_case, model_config, dataset_config, spec_method, it_dir
            )
            if iteration == 1 and it_res.commands:
                # record round 1's command; later rounds only vary --seed
                # (each round's full command is in its own log header)
                result.commands = [
                    (
                        f"iteration 1 (seed {it_args['seed']}; 后续各轮仅 --seed 递增)",
                        it_res.commands[0][1],
                    )
                ]
            if it_res.error:
                errors.append(f"iter {iteration}: {it_res.error}")
                logger.warning(
                    "[long_stability] iteration %d failed: %s",
                    iteration,
                    it_res.error[:200],
                )
                # continue: a transient failure shouldn't end the run
            else:
                iterations_raw.append(it_res.raw)
                logger.info(
                    "[long_stability] iteration %d completed in %.1fs",
                    iteration,
                    it_res.duration_s,
                )
            result.duration_s += it_res.duration_s

        result.raw = {
            "iterations": iterations_raw,
            "num_iterations": iteration,
            "errors": errors,
        }
        logger.info(
            "[long_stability] loop finished: %d iterations, %d errors, "
            "total duration=%.1fs",
            iteration,
            len(errors),
            result.duration_s,
        )
        if errors:
            result.error = (
                f"long_stability had {len(errors)} failed iteration(s) "
                f"out of {iteration}.\n" + "\n".join(errors[:5])
            )
        return result
