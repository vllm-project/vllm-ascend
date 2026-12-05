#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""Tests for the weight-transfer E2E oracle's two server configurations.

The oracle only means something while the reference server and the live-update
lane differ in *nothing but* the load path: same dtype, graph mode, NZ layout,
memory budget, max length, executor backend, sleep-mode allocation pool and
config overrides. A future edit that touches one builder and not the other would
silently turn the comparison into apples-to-oranges, so the parity and the
caching contract are pinned here.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.e2e.common.rlhf.weight_transfer import reference_check as utils
from tests.e2e.common.rlhf.weight_transfer import weight_source
from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_VISION_CASE, MODEL_CASES, QWEN3_EAGLE3_CASE
from tests.e2e.common.rlhf.weight_transfer.draft import assert_graph_execution_reused
from tests.e2e.common.rlhf.weight_transfer.reference_check import (
    draft_serve_args,
    live_update_serve_args,
    reference_serve_args,
    reference_signature,
)

CASE = MODEL_CASES[0]
PORT = 8123
GPU_MEMORY_UTILIZATION = 0.75


def _flag_map(args: list[str]) -> dict[str, str | bool]:
    """Split ``--flag value`` pairs; a bare ``--flag`` maps to ``True``."""
    flags: dict[str, str | bool] = {}
    index = 0
    while index < len(args):
        flag = args[index]
        assert flag.startswith("--"), f"expected a flag, got {flag!r}"
        if index + 1 < len(args) and not args[index + 1].startswith("--"):
            flags[flag] = args[index + 1]
            index += 2
        else:
            flags[flag] = True
            index += 1
    return flags


def test_reference_and_lane_differ_only_in_the_load_path():
    lane = _flag_map(
        live_update_serve_args(
            CASE,
            backend="hccl",
            port=PORT,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        )
    )
    reference = _flag_map(
        reference_serve_args(
            CASE,
            port=PORT,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        )
    )

    # The lane starts dummy and transfers live; the reference loads W at startup
    # under the case's own model name and tokenizer.
    assert lane.pop("--load-format") == "dummy"
    assert lane.pop("--weight-transfer-config") == '{"backend": "hccl"}'
    assert reference.pop("--tokenizer") == CASE.model
    assert reference.pop("--served-model-name") == CASE.model
    assert "--load-format" not in reference

    assert lane == reference


def test_reference_and_lane_share_the_measurement_conditions():
    reference = _flag_map(reference_serve_args(CASE, port=PORT, gpu_memory_utilization=0.45))
    lane = _flag_map(live_update_serve_args(CASE, backend="npu_ipc", port=PORT, gpu_memory_utilization=0.45))

    # Everything that could move a logprob has to match, including the graph
    # mode and the NZ layout, or the comparison proves nothing.
    for flag in (
        "--dtype",
        "--compilation-config",
        "--max-model-len",
        "--gpu-memory-utilization",
        "--tensor-parallel-size",
        "--additional-config",
        "--hf-overrides",
        "--distributed-executor-backend",
    ):
        assert lane[flag] == reference[flag], flag
    compilation_config = lane["--compilation-config"]
    assert isinstance(compilation_config, str)
    assert compilation_config.startswith('{"cudagraph_mode": "FULL_DECODE_ONLY"')
    # The one-card lane sleeps level 2 before every transfer, which only hands
    # HBM back while the engine's weights and KV cache live in the CaMem pool.
    # Both builders enable it so the reference is a startup load under the very
    # same allocation pool instead of a differently-allocated one; the reference
    # itself never sleeps.
    assert lane["--enable-sleep-mode"] is reference["--enable-sleep-mode"] is True


def test_draft_serve_args_preserve_default_hccl_and_single_worker(tmp_path):
    flags = _flag_map(draft_serve_args(tmp_path, QWEN3_EAGLE3_CASE, PORT, enforce_eager=True, live=True))

    assert flags["--weight-transfer-config"] == '{"backend": "hccl"}'
    assert flags["--tensor-parallel-size"] == "1"
    assert flags["--enforce-eager"] is True
    assert "--enable-sleep-mode" not in flags


def test_draft_ipc_cold_and_live_servers_share_tp2_graph_configuration(tmp_path):
    cold = _flag_map(
        draft_serve_args(
            tmp_path,
            QWEN3_EAGLE3_CASE,
            PORT,
            live=False,
            enforce_eager=False,
            backend="npu_ipc",
            tensor_parallel_size=2,
        )
    )
    live = _flag_map(
        draft_serve_args(
            tmp_path,
            QWEN3_EAGLE3_CASE,
            PORT,
            live=True,
            enforce_eager=False,
            backend="npu_ipc",
            tensor_parallel_size=2,
        )
    )

    assert live.pop("--weight-transfer-config") == '{"backend": "npu_ipc"}'
    assert live == cold
    assert live["--tensor-parallel-size"] == "2"
    compilation_config = live["--compilation-config"]
    assert isinstance(compilation_config, str)
    assert compilation_config.startswith('{"cudagraph_mode": "FULL_DECODE_ONLY"')


@pytest.mark.parametrize("failure", ["second-rank-no-replay", "missing-rank"])
def test_draft_graph_reuse_requires_both_tp2_workers(failure):
    tensor_parallel_size = 2
    managers = ("target.full_cudagraph_manager", "draft.full_cudagraph_manager")
    before: list[dict[str, Any]] = [
        {
            "graphs": {name: {"manager_id": rank, "graph_ids": {"batch=1": rank}} for name in managers},
            "captures": dict.fromkeys(managers, 0),
            "replays": dict.fromkeys(managers, 1),
        }
        for rank in range(tensor_parallel_size)
    ]
    after = [
        {**previous, "replays": {name: count + 1 for name, count in previous["replays"].items()}} for previous in before
    ]
    assert_graph_execution_reused(before, after, tensor_parallel_size=tensor_parallel_size)

    if failure == "second-rank-no-replay":
        # Rank 0 and rank 1's target still replay; rank 1's draft must also advance.
        draft_manager = managers[1]
        after[1]["replays"][draft_manager] = before[1]["replays"][draft_manager]
        message = "Worker 1: draft executed no full graph replay"
    else:
        # Equal snapshot lengths are insufficient if both omit the second worker.
        before, after = before[:1], after[:1]
        message = "Missing worker graph execution records"

    with pytest.raises(AssertionError, match=message):
        assert_graph_execution_reused(before, after, tensor_parallel_size=tensor_parallel_size)


@pytest.fixture
def reference_cache():
    """Give every test a private copy of the reference cache."""
    with patch.object(utils, "_REFERENCE_SIGNATURES", {}):
        yield utils._REFERENCE_SIGNATURES


class _FakeServer:
    instances: list["_FakeServer"] = []

    def __init__(self, model, *, vllm_serve_args, **kwargs) -> None:
        self.model = model
        self.vllm_serve_args = vllm_serve_args
        self.__class__.instances.append(self)

    def __enter__(self) -> "_FakeServer":
        return self

    def __exit__(self, *exc) -> None:
        # Never swallow an exception raised inside the ``with`` block.
        return None

    def get_client(self):
        return MagicMock()


def test_reference_signature_starts_one_server_per_measurement_conditions(reference_cache):
    """Lanes that share model + memory budget + TP must reuse one startup.

    The reference never depends on the transport or on the packed flag, so paying
    for a fresh startup-load server per lane would double the suite's cost for no
    extra coverage.
    """
    _FakeServer.instances.clear()
    signature = [("text", (0.5,))]

    with (
        patch("tests.e2e.conftest.RemoteOpenAIServer", _FakeServer),
        patch.object(utils, "fixed_startup_checkpoint", MagicMock()),
        patch.object(utils, "wait_for_free_device_memory") as mock_wait,
        patch.object(utils, "generation_signature", return_value=signature) as mock_generate,
    ):
        first = reference_signature(
            MagicMock(case_id=CASE.id),
            CASE,
            port=PORT,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            tensor_parallel_size=1,
            device_index=0,
        )
        second = reference_signature(
            MagicMock(case_id=CASE.id),
            CASE,
            port=PORT + 1,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            tensor_parallel_size=1,
            device_index=0,
        )
        # A different memory budget is a different measurement condition.
        third = reference_signature(
            MagicMock(case_id=CASE.id),
            CASE,
            port=PORT + 2,
            gpu_memory_utilization=0.45,
            tensor_parallel_size=1,
            device_index=0,
        )

    assert first == second == signature
    assert third == signature
    assert len(_FakeServer.instances) == 2
    assert mock_generate.call_count == 2
    # One gate per startup, not per call: a cache hit must not stop the world.
    assert mock_wait.call_count == 2


@pytest.mark.parametrize("prompts", [CASE.prompts, ((1000, 1001, 1002),)])
@pytest.mark.parametrize("image_prompt", [False, True])
def test_generation_signature_preserves_case_prompts_and_optional_image(prompts, image_prompt):
    client = MagicMock()
    text_choice = client.completions.create.return_value.choices[0]
    text_choice.text = "text"
    text_choice.logprobs.token_logprobs = [-0.5]
    image_choice = client.chat.completions.create.return_value.choices[0]
    image_choice.message.content = "image"
    image_choice.logprobs.content = [MagicMock(logprob=-0.25)]

    signature = utils.generation_signature(client, CASE.model, prompts=prompts, image_prompt=image_prompt)

    expected = [("text", (-0.5,))] * len(prompts)
    if image_prompt:
        expected.append(("image", (-0.25,)))
    assert signature == expected
    assert [call.kwargs["prompt"] for call in client.completions.create.call_args_list] == [
        list(prompt) if isinstance(prompt, tuple) else prompt for prompt in prompts
    ]
    if image_prompt:
        client.chat.completions.create.assert_called_once()
        request = client.chat.completions.create.call_args.kwargs
        assert request["model"] == CASE.model
        assert request["messages"][0]["content"] == [
            {"type": "text", "text": utils.IMAGE_PROMPT},
            {"type": "image_url", "image_url": {"url": utils.IMAGE_DATA_URL}},
        ]
    else:
        client.chat.completions.create.assert_not_called()


def test_vision_weight_source_keeps_text_router_buffer_without_duplicate(monkeypatch):
    config = SimpleNamespace(
        hidden_size=8,
        vision_dim=8,
        vision_inter_dim=16,
        vision_patch_size=2,
        vision_downsample_ratio=2,
        mlp_layer_types=["hash_moe", "hash_moe", "hash_moe", "moe"],
    )
    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(4)])
    model.model.layers[3].mlp = torch.nn.Module()
    gate = torch.nn.Module()
    gate.register_buffer("e_score_correction_bias", torch.zeros(8))
    model.model.layers[3].mlp.gate = gate
    monkeypatch.setattr(weight_source.AutoConfig, "from_pretrained", lambda *args, **kwargs: config)
    monkeypatch.setattr(weight_source.AutoModelForCausalLM, "from_config", lambda *args, **kwargs: model)

    source = weight_source.FixedRandomWeightSource(DEEPSEEK_V4_VISION_CASE, torch.device("cpu"))

    assert "model.layers.3.mlp.gate.e_score_correction_bias" in [meta.name for meta in source.metadata]
