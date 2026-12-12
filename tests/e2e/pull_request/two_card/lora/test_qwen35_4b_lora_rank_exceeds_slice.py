# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Regression for the Ascend fused expand kernels' rank <= slice-width
# assertion ("hidden in should be smaller than hidden out", #10562).
# Qwen3.5-4B has linear_num_value_heads=32, so the GDN in_proj_ba merged
# projection ([num_v_heads] * 2) shards to 16-wide slices at TP=2. A rank-32
# adapter on in_proj_ba therefore exceeds the slice width and used to crash
# engine startup during dummy LoRA warmup. Two named rank-32 adapters also
# exercise the multi-adapter path, where the single-adapter matmul fallback
# is unavailable. Without the expand-slice fallback this test fails at
# server startup; with it, both adapters load and serve.
#
# Adapters are synthesized (CI runs offline); override with MIX_LORA_A /
# MIX_LORA_B to use local checkpoints.

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import requests
import torch
from safetensors.torch import save_file
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

HUB_MODEL = "Qwen/Qwen3.5-4B"
MODEL_PATH = os.environ.get("QWEN35_4B", HUB_MODEL)
# Qwen3.5-4B text_config: hidden=2560, linear_num_value_heads=32, 32 layers.
HIDDEN_SIZE = 2560
NUM_V_HEADS = 32
NUM_LAYERS = 32
# TP=2 shards each in_proj_ba block to NUM_V_HEADS // 2 = 16 < LORA_RANK.
LORA_RANK = 32
PROMPT = "你是谁？"


def _resolve_adapter_dir(root: str) -> str:
    path = Path(root)
    matches = sorted(path.rglob("adapter_config.json"), key=lambda p: len(p.parts))
    if not matches:
        raise FileNotFoundError(f"No adapter_config.json under {root}")
    return str(matches[0].parent)


def _write_dummy_lora(root: Path, seed: int) -> str:
    """Write a rank-32 PEFT adapter targeting the narrow GDN in_proj_ba.

    ``in_proj_b`` / ``in_proj_a`` map to the merged ``in_proj_ba`` slices via
    the model's packed_modules_mapping; each block is NUM_V_HEADS wide, so
    one lora_B per block is [NUM_V_HEADS, LORA_RANK].
    """
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": LORA_RANK,
        "lora_alpha": 64,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["in_proj_b", "in_proj_a"],
        "base_model_name_or_path": HUB_MODEL,
        "inference_mode": True,
    }
    (root / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {}
    generator = torch.Generator().manual_seed(seed)
    for layer_idx in range(NUM_LAYERS):
        for proj in ("in_proj_b", "in_proj_a"):
            prefix = f"base_model.model.model.language_model.layers.{layer_idx}.linear_attn.{proj}"
            if seed == 0:
                lora_a = torch.zeros(LORA_RANK, HIDDEN_SIZE)
                lora_b = torch.zeros(NUM_V_HEADS, LORA_RANK)
            else:
                lora_a = torch.randn(LORA_RANK, HIDDEN_SIZE, generator=generator) * 0.02
                lora_b = torch.randn(NUM_V_HEADS, LORA_RANK, generator=generator) * 0.02
            tensors[f"{prefix}.lora_A.weight"] = lora_a
            tensors[f"{prefix}.lora_B.weight"] = lora_b
    save_file(tensors, str(root / "adapter_model.safetensors"))
    return str(root)


def _lora_dir(env_key: str, tmp_root: Path, seed: int) -> str:
    local = os.environ.get(env_key)
    if local:
        return _resolve_adapter_dir(local)
    return _write_dummy_lora(tmp_root, seed)


@pytest.fixture(scope="session")
def qwen35_4b_rank32_lora_a_files(tmp_path_factory) -> str:
    return _lora_dir("MIX_LORA_A", tmp_path_factory.mktemp("rank32-lora-a"), seed=0)


@pytest.fixture(scope="session")
def qwen35_4b_rank32_lora_b_files(tmp_path_factory) -> str:
    return _lora_dir("MIX_LORA_B", tmp_path_factory.mktemp("rank32-lora-b"), seed=1)


def _chat(server: RemoteOpenAIServer, model_name: str) -> str:
    resp = requests.post(
        server.url_for("v1", "chat", "completions"),
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=600,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    assert content, f"empty response for model={model_name}"
    return content.strip()


@pytest.mark.e2e_model("Qwen/Qwen3.5-4B")
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="lora,multi_lora",
    parallel="TP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_qwen35_4b_lora_rank_exceeds_slice(
    qwen35_4b_rank32_lora_a_files,
    qwen35_4b_rank32_lora_b_files,
):
    """rank 32 > 16-wide TP2 in_proj_ba slices must not crash the kernels."""
    port = get_open_port()
    server_args = [
        "--trust-remote-code",
        "--enable-lora",
        "--max-loras",
        "2",
        "--max-lora-rank",
        str(LORA_RANK),
        "--max-model-len",
        "4096",
        "--max-num-batched-tokens",
        "2048",
        "--max-num-seqs",
        "4",
        "--gpu-memory-utilization",
        "0.85",
        "--tensor-parallel-size",
        "2",
        "--distributed-executor-backend",
        "mp",
        "--enforce-eager",
        "--port",
        str(port),
        "--lora-modules",
        json.dumps(
            {
                "name": "rank32-lora-a",
                "path": qwen35_4b_rank32_lora_a_files,
                "base_model_name": HUB_MODEL,
            }
        ),
        json.dumps(
            {
                "name": "rank32-lora-b",
                "path": qwen35_4b_rank32_lora_b_files,
                "base_model_name": HUB_MODEL,
            }
        ),
    ]

    with RemoteOpenAIServer(
        MODEL_PATH,
        server_args,
        server_port=port,
        auto_port=False,
        env_dict={"HCCL_BUFFSIZE": "1024"},
    ) as server:
        models = requests.get(server.url_for("v1", "models"), timeout=60)
        models.raise_for_status()
        served = {item["id"] for item in models.json()["data"]}
        assert "rank32-lora-a" in served and "rank32-lora-b" in served, served
        text_a = _chat(server, "rank32-lora-a")
        text_b = _chat(server, "rank32-lora-b")
        print(f"rank32-lora-a: {text_a!r}")
        print(f"rank32-lora-b: {text_b!r}")
