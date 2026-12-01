# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Four-layer DSV4 reload case and its worker-side checks."""

import hashlib
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from vllm.distributed import get_tensor_model_parallel_rank

from tests.e2e.common.rlhf.common import post_control
from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_CASE
from tests.e2e.common.rlhf.weight_transfer.reference_check import ServerSignature
from tests.e2e.common.rlhf.weight_transfer.weight_source import FixedRandomWeightSource


class DeepSeekSignature(ServerSignature):
    def same_generation(self, other):
        for (tokens, scores), (expected_tokens, expected_scores) in zip(self.generation, other.generation, strict=True):
            if tokens != expected_tokens or any(
                step != pytest.approx(expected, abs=1e-4, rel=0)
                for step, expected in zip(scores, expected_scores, strict=True)
            ):
                return False
        return True


def observe_reload(server, case, tp_size):
    result = []
    for prompt in case.prompts:
        choice = post_control(
            server,
            "v1/completions",
            json={
                "model": case.model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": 8,
                "ignore_eos": True,
                "logprobs": 5,
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
            },
        ).json()["choices"][0]
        tokens, scores = choice["token_ids"], choice["logprobs"]["top_logprobs"]
        assert len(tokens) == len(scores) == 8 and all(len(step) >= 5 for step in scores)
        result.append((tokens, scores))
    ranks = post_control(server, "collective_rpc", json={"method": "dsv4_weight_signature"}).json()["results"]
    assert [entry["rank"] for entry in ranks] == list(range(tp_size))
    return DeepSeekSignature(result, ranks)


def _dsv4_direct_weight_source(case, device):
    source = FixedRandomWeightSource(case, device)
    names = {param.name for param in source.metadata}
    required = set()
    for layer in range(case.hf_overrides["num_hidden_layers"]):
        required.add(f"model.layers.{layer}.self_attn.wo_a.weight")
        required.add(f"layers.{layer}.attn.attn_sink")
        for expert in range(case.hf_overrides["n_routed_experts"]):
            required.update(f"model.layers.{layer}.mlp.experts.{expert}.{shard}.weight" for shard in ("w1", "w2", "w3"))
    assert required <= names, f"Reduced DSV4 payload is missing {sorted(required - names)}"
    return source


def direct_case(monkeypatch, *, eager=False):
    # The vllm CLI and spawned workers import the probe from this checkout.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[5]), prepend=os.pathsep)
    base = DEEPSEEK_V4_CASE
    args = (
        *base.extra_server_args,
        "--no-enable-prefix-caching",
        "--worker-extension-cls",
        f"{__name__}.DeepSeekV4ReloadProbe",
    )
    return replace(
        base,
        id="deepseek-v4-direct-eager" if eager else "deepseek-v4-direct-graph",
        skip_reason=None,
        hf_overrides={**base.hf_overrides, "quantization_config": None},
        extra_server_args=(*args, "--enforce-eager") if eager else args,
        observe_reload=observe_reload,
        weight_source_factory=_dsv4_direct_weight_source,
    )


def _digest(tensor):
    raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


class DeepSeekV4ReloadProbe:
    def dsv4_weight_signature(self):
        weights = {}
        sinks = {}
        experts = {}
        for name, param in self.model_runner.model.named_parameters():
            if name.endswith(".self_attn.wo_a.weight"):
                weights[name] = (_digest(param), list(param.shape), list(param.stride()))
            elif name.endswith(".attn_sink"):
                sinks[name] = _digest(param)
            elif name.endswith(".w2_weight"):
                # Probe one routed expert per layer without copying all expert weights to the host.
                experts[name] = _digest(param[0])
        assert len(weights) == len(sinks) == len(experts) == 4, (weights.keys(), sinks.keys(), experts.keys())
        return {"rank": get_tensor_model_parallel_rank(), "wo_a": weights, "sinks": sinks, "experts": experts}

    def dsv4_watch_graph(self):
        manager = self.model_runner.cudagraph_manager
        assert manager.graphs, "no captured decode graph"
        manager.run_fullgraph = Mock(wraps=manager.run_fullgraph)
        manager.capture = Mock(wraps=manager.capture)

    def dsv4_graph_state(self):
        manager = self.model_runner.cudagraph_manager
        return {
            "pid": os.getpid(),
            "graphs": {str(key): id(graph) for key, graph in manager.graphs.items()},
            "pointers": {
                name: param.data_ptr()
                for name, param in self.model_runner.model.named_parameters()
                if name.endswith(".self_attn.wo_a.weight")
            },
            "replays": manager.run_fullgraph.call_count,
            "captures": manager.capture.call_count,
        }
