"""Test tool runners.

Each runner executes one kind of test against an already-running vLLM
server and returns a structured ``CaseResult`` (raw output dict + parsed
metrics). Runners are transport-agnostic — they target a ``base_url``,
so the same runner works whether the server is local or on a remote
node.
"""
from veriflow.runners.base import TestRunner, CaseResult  # noqa: F401
from veriflow.runners.vllm_bench import VLLMBenchRunner
from veriflow.runners.lm_eval import LMEvalRunner
from veriflow.runners.evalscope import EvalScopeRunner
from veriflow.runners.evalscope_perf import EvalScopePerfRunner
from veriflow.runners.long_stability import LongStabilityRunner
from veriflow.runners.prefix_repeat import PrefixRepeatRunner
from veriflow.runners.badcase import BadCaseRunner

__all__ = [
    "TestRunner",
    "CaseResult",
    "VLLMBenchRunner",
    "LMEvalRunner",
    "EvalScopeRunner",
    "EvalScopePerfRunner",
    "LongStabilityRunner",
    "PrefixRepeatRunner",
    "BadCaseRunner",
]
