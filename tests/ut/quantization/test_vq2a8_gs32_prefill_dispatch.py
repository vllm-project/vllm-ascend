# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise decode dispatch and startup prefill warmup with CPU scaffolding."""

import ast
import sys
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest


class Mode(Enum):
    NONE = 0
    FULL = 1

    def valid_runtime_modes(self):
        return True


def _load_methods(filename, class_name, names, scope):
    path = Path(__file__).resolve().parents[3] / filename
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    cls.bases = []
    cls.decorator_list = []
    source = "from __future__ import annotations\n" + ast.unparse(cls)
    exec(compile(source, str(path), "exec"), scope)
    return scope[class_name]


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize(
    "target,max_len,budget,expected",
    [
        (True, 256, 128, 128),
        (True, 64, 128, 64),
        (False, 256, 128, None),
        (True, 263168, 4096, 4096),
        (True, 263168, 8192, 8192),
    ],
)
def test_startup_prefill_worker_runs_on_every_rank_before_capture(monkeypatch, rank, target, max_len, budget, expected):
    events = []
    module_name = "vllm_ascend.model_executor.warmup.kernel_warmup"
    module = ModuleType(module_name)
    module.kernel_warmup = lambda _: events.append("kernel_warmup")
    monkeypatch.setitem(sys.modules, module_name, module)
    cls = _load_methods(
        "vllm_ascend/worker/worker.py",
        "NPUWorker",
        {"compile_or_warm_up_model"},
        {
            "logger": Mock(),
            "CUDAGraphMode": Mode,
            "get_current_hardware_profile": lambda: NS(supports=lambda _: False),
            "HardwareCapability": NS(ATB_WARMUP=0),
            "get_ascend_config": lambda: NS(enable_cpu_binding=False),
            "set_random_seed": lambda _: events.append("reset_seed"),
            "CompilationTimes": lambda **kwargs: kwargs,
        },
    )
    worker = cls()
    worker.local_rank = rank
    worker.model_config = NS(
        quantization="vq2a8" if target else "fp8",
        hf_text_config=NS(model_type="deepseek_v4"),
        enforce_eager=False,
        seed=123,
        max_model_len=max_len,
    )
    worker.vllm_config = NS(
        quant_config=NS(is_gs32=True),
        compilation_config=NS(
            compile_sizes=[],
            cudagraph_mode=Mode.FULL,
            cudagraph_capture_sizes=[1],
            get_compile_ranges=lambda: [],
            compilation_time=0,
        ),
    )
    worker.scheduler_config = NS(max_num_batched_tokens=budget)
    worker.cache_config = NS(kv_cache_memory_bytes=1024)

    @contextmanager
    def scope(tokens):
        assert tokens == expected
        events.append("prefill_enter")
        yield tokens
        events.append("prefill_restore")

    worker.model_runner = NS(
        _gs32_prefill_warmup=scope,
        warmup_gs32_prefill=Mock(side_effect=lambda tokens: events.append("prefill")),
        capture_model=lambda: events.append("capture"),
    )
    worker.compile_or_warm_up_model()
    prefill = ["prefill_enter", "prefill", "prefill_restore"] if target else []
    assert events == [*prefill, "kernel_warmup", "capture", "reset_seed"]
    if target:
        worker.model_runner.warmup_gs32_prefill.assert_called_once_with(expected)
    else:
        worker.model_runner.warmup_gs32_prefill.assert_not_called()
