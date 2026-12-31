# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import os
import subprocess
import sysconfig
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pybind11
import pytest
import torch
import torch_npu  # noqa: F401
from vllm import SamplingParams, TokensPrompt
from vllm.config import CompilationConfig, CUDAGraphMode
from vllm.config.compilation import PassConfig

from tests.e2e.conftest import VllmRunner
from vllm_ascend.compilation import fia_graph_replay
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager

MODEL = "Qwen/Qwen3-0.6B"
BLOCK_SIZE = 128
NEW_TOKENS = 24


def _build_replay_extension(tmp_path: Path) -> ModuleType:
    cann_home = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
    source = Path(__file__).resolve().parents[5] / "experiments/fia_graph_replay/rebind.cpp"
    extension = tmp_path / "_experimental_fia_replay.so"
    subprocess.run(
        [
            "c++",
            "-O2",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{sysconfig.get_path('include')}",
            f"-I{pybind11.get_include()}",
            f"-I{cann_home / 'include'}",
            f"-L{cann_home / 'lib64'}",
            str(source),
            "-lascendcl",
            "-o",
            str(extension),
        ],
        check=True,
        timeout=120,
    )
    spec = importlib.util.spec_from_file_location("vllm_ascend._experimental_fia_replay", extension)
    assert spec is not None and spec.loader is not None
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def _generate(
    monkeypatch: pytest.MonkeyPatch,
    native: ModuleType | None,
    prompt_batches: list[tuple[int, list[TokensPrompt]]],
) -> list[list[int]]:
    replays: list[tuple[int, bool, int]] = []
    run_fullgraph = ModelAclGraphManager.run_fullgraph
    begin_update = Mock(wraps=torch.npu.graph_task_update_begin)

    def record_replay(manager, desc):
        before = begin_update.call_count
        result = run_fullgraph(manager, desc)
        graph = manager.graphs[desc]
        replays.append((desc.num_tokens, graph.fia_replay is not None, begin_update.call_count - before))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(fia_graph_replay, "_native", native)
        patch.setattr(torch.npu, "graph_task_update_begin", begin_update)
        patch.setattr(ModelAclGraphManager, "run_fullgraph", record_replay)
        with VllmRunner(
            MODEL,
            dtype="bfloat16",
            block_size=BLOCK_SIZE,
            skip_tokenizer_init=True,
            max_model_len=4096,
            max_num_seqs=32,
            max_num_batched_tokens=4096,
            kv_cache_memory_bytes=1024 * 1024**2,
            gpu_memory_utilization=0.12,
            enable_prefix_caching=False,
            additional_config={"enable_cpu_binding": False, "ascend_compilation_config": {"fuse_norm_quant": False}},
            compilation_config=CompilationConfig(
                cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
                cudagraph_capture_sizes=[1, 2, 4, 32],
                pass_config=PassConfig(fuse_act_quant=False, fuse_norm_quant=False),
            ),
        ) as runner:
            sampling = SamplingParams(max_tokens=NEW_TOKENS, temperature=0, ignore_eos=True, detokenize=False)
            tokens: list[list[int]] = []
            for capture_size, prompts in prompt_batches:
                replays.clear()
                outputs = runner.model.generate(prompts, sampling, use_tqdm=False)
                # Both workloads replay a graph with one padded row.
                assert any(size == capture_size for size, _, _ in replays), replays
                expected_rebound = native is not None
                expected_updates = 0 if expected_rebound else 28  # One FIA task per Qwen3-0.6B layer.
                assert all(
                    rebound == expected_rebound and updates == expected_updates for _, rebound, updates in replays
                ), replays
                token_batch = [list(output.outputs[0].token_ids) for output in outputs]
                assert [len(ids) for ids in token_batch] == [NEW_TOKENS] * len(prompts)
                tokens.extend(token_batch)
    return tokens


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="aclgraph,mixed_lengths",
    parallel="TP",
    deploy="pd_mix",
    hardware="A2",
    quantization="BF16",
    graph_mode="full_decode_only",
)
def test_shared_fia_replay_matches_standard_decode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    # Observe the real graph replays and task updates in the test process.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    native = _build_replay_extension(tmp_path)
    seed_tokens = [785, 6722, 315, 9625, 374]

    # The long prompt exceeds the old context limit. The larger batch exercises
    # the batched FIA kernel, including a padded row.
    prompt_batches = [
        (
            size,
            [
                TokensPrompt(
                    prompt_token_ids=(seed_tokens * ((length + len(seed_tokens) - 1) // len(seed_tokens)))[:length]
                )
                for length in lengths
            ],
        )
        for size, lengths in ((4, [125, 252, 2150]), (32, [125, 252, 2150] + [7] * 28))
    ]
    baseline_tokens = _generate(monkeypatch, None, prompt_batches)
    assert _generate(monkeypatch, native, prompt_batches) == baseline_tokens
