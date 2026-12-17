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

from dataclasses import replace
from fnmatch import fnmatch
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from tests.e2e.common.rlhf.weight_transfer import reference_check as utils
from tests.e2e.common.rlhf.weight_transfer import weight_source
from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_VISION_CASE, MODEL_CASES, STEP5_CASE
from tests.e2e.common.rlhf.weight_transfer.reference_check import (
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
    assert lane.pop("--tokenizer") == reference.pop("--tokenizer") == CASE.model
    assert lane.pop("--served-model-name") == reference.pop("--served-model-name") == CASE.model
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
        # TP1 with two prefill ranks must start a new reference and wait for both devices.
        pcp = reference_signature(
            MagicMock(case_id=CASE.id),
            replace(CASE, prefill_context_parallel_size=2),
            port=PORT + 3,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            tensor_parallel_size=1,
            device_index=0,
        )

    assert first == second == signature
    assert third == pcp == signature
    assert len(_FakeServer.instances) == 3
    assert _flag_map(_FakeServer.instances[-1].vllm_serve_args)["--prefill-context-parallel-size"] == "2"
    assert mock_generate.call_count == 3
    # One gate per startup, not per call: a cache hit must not stop the world.
    assert mock_wait.call_args_list == [
        call(0, GPU_MEMORY_UTILIZATION),
        call(0, 0.45),
        call(0, GPU_MEMORY_UTILIZATION),
        call(1, GPU_MEMORY_UTILIZATION),
    ]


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


def test_mxfp8_engram_keeps_scale_bytes_across_ipc_and_cold_load(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    name = "layers.1.engram.embed.weight"
    scale_name = "layers.1.engram.embed.scale"
    table = torch.ones(2, 64, dtype=torch.bfloat16)
    scales = torch.tensor([[126, 127], [128, 129]], dtype=torch.uint8)
    base = SimpleNamespace(
        metadata=[weight_source.ParamMeta(name, table.dtype, tuple(table.shape))],
        iter_full=lambda: iter([(name, table)]),
    )
    monkeypatch.setattr(weight_source, "make_weight_source", lambda case, device: base)
    scheme = replace(
        weight_source.MXFP8_SCHEME,
        quantize=lambda tensor: (tensor.to(torch.float8_e4m3fn), scales.view(2, 1, 2)),
    )
    (tmp_path / "config.json").write_text("{}")
    case = replace(CASE, model=str(tmp_path), checkpoint_shard_size_bytes=1024)
    source = weight_source.MXFPWeightSource(case, torch.device("cpu"), scheme=scheme, base_case=CASE)
    assert [(p.name, p.dtype) for p in source.metadata] == [(name, torch.float8_e4m3fn), (scale_name, torch.uint8)]
    ipc = dict(source)
    assert torch.equal(ipc[scale_name], scales)
    source.write_checkpoint(tmp_path / "startup")
    cold = load_file(next((tmp_path / "startup").glob("*.safetensors")))
    assert cold[scale_name].dtype == torch.float8_e8m0fnu
    assert torch.equal(cold[scale_name].view(torch.uint8), ipc[scale_name])
    assert torch.equal(cold[name].view(torch.uint8), ipc[name].view(torch.uint8))


@pytest.mark.parametrize("config_cached", [False, True])
def test_step5_downloads_tokenizer_and_backbone(tmp_path, monkeypatch, config_cached):
    if config_cached:
        (tmp_path / "config.json").write_text("{}")

    def download(model, *, allow_file_pattern):
        # ModelScope 1.37 scopes a mixed request to inference/ and omits root files.
        files = ["config.json", "tokenizer.json", "tokenizer_config.json"]
        if any(pattern.startswith("inference/") for pattern in allow_file_pattern):
            files = ["inference/model.py", "inference/kernel.py", "inference/vision_encoder.py"]
        for name in files:
            if any(fnmatch(name, pattern) for pattern in allow_file_pattern):
                (tmp_path / name).parent.mkdir(exist_ok=True)
                (tmp_path / name).write_text("{}")
        return str(tmp_path)

    monkeypatch.setattr("modelscope.snapshot_download", download)
    with patch.object(weight_source, "ProcessPoolExecutor"):
        source = weight_source.Step5WeightSource(STEP5_CASE, torch.device("cpu"))

    assert (source.asset_dir / "tokenizer.json").is_file()
    assert (source.asset_dir / "tokenizer_config.json").is_file()
    assert (source.asset_dir / "inference/model.py").is_file()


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
