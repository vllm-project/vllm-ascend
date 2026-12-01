# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4.1 direct-reload case, worker probe and result signature.

The generation signature alone cannot see a projection the captured decode
graph reads through a frozen address, nor the host-resident Engram tables, so
this module measures both: the probe digests ``wo_a``, every attention sink,
one routed expert per layer and a row window of each Engram table on every
rank, and the signature compares those digests alongside the sampled tokens.
"""

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from vllm.distributed import get_tensor_model_parallel_rank

from tests.e2e.common.rlhf.common import post_control
from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V41_ENGRAM_CASE
from tests.e2e.common.rlhf.weight_transfer.reference_check import ServerSignature

# Rows digested per Engram table: enough to detect a wholesale rewrite without
# copying a multi-GiB table to the host.
ENGRAM_DIGEST_ROWS = 8
GENERATE_TOKENS = 8
TOP_LOGPROBS = 5


def _digest(tensor: torch.Tensor) -> str:
    raw = tensor.detach().to("cpu").contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(raw).hexdigest()


def _layer_index(name: str) -> int | None:
    parts = name.split(".")
    if len(parts) > 2 and parts[0] == "model" and parts[1] == "layers":
        try:
            return int(parts[2])
        except ValueError:
            return None
    return None


class DeepSeekV41Signature(ServerSignature):
    """Generation plus per-rank weight digests, compared as one measurement.

    ``same_generation`` ignores the weights: a dummy-loaded server and a loaded
    one must still differ in tokens. ``matches`` requires both, so a reload that
    reproduces the tokens from stale weights fails.
    """

    def same_generation(self, other):
        for (tokens, scores), (expected_tokens, expected_scores) in zip(
            self.generation, other.generation, strict=True
        ):
            if tokens != expected_tokens or any(
                step != pytest.approx(expected, abs=1e-4, rel=0)
                for step, expected in zip(scores, expected_scores, strict=True)
            ):
                return False
        return True


def observe_reload(server, case, tp_size):
    """Sample tokens plus the worker-side weight digests of one running server."""
    result = []
    for prompt in case.prompts:
        choice = post_control(
            server,
            "v1/completions",
            json={
                "model": case.model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": GENERATE_TOKENS,
                "ignore_eos": True,
                "logprobs": TOP_LOGPROBS,
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
            },
        ).json()["choices"][0]
        tokens, scores = choice["token_ids"], choice["logprobs"]["top_logprobs"]
        assert len(tokens) == len(scores) == GENERATE_TOKENS and all(len(step) >= TOP_LOGPROBS for step in scores)
        result.append((tokens, scores))
    ranks = post_control(server, "collective_rpc", json={"method": "dsv41_weight_signature"}).json()["results"]
    assert [entry["rank"] for entry in ranks] == list(range(tp_size))
    return DeepSeekV41Signature(result, ranks)


class DeepSeekV41ReloadProbe:
    """Worker extension used by the direct-reload lanes.

    Attached with ``--worker-extension-cls`` so both the reference and the live
    server answer the same RPC. Every key is optional in the model: ``engram``
    is empty when the lane runs without an Engram table.
    """

    def dsv41_weight_signature(self):
        model = self.model_runner.model
        num_layers = int(model.config.num_hidden_layers)
        engram_layers = set(getattr(model.config, "engram_layer_ids", ()) or ())
        wo_a, sinks, experts, engram, scales = {}, {}, {}, {}, {}
        for name, param in model.named_parameters():
            layer = _layer_index(name)
            if layer is None:
                continue
            if name.endswith(".self_attn.wo_a.weight"):
                wo_a[layer] = {
                    "digest": _digest(param),
                    "shape": list(param.shape),
                    "stride": list(param.stride()),
                }
            elif name.endswith(".attn_sink"):
                sinks[layer] = _digest(param)
            elif ".mlp.experts." in name and name.endswith(".w2_weight"):
                # One routed expert per layer, without copying every expert.
                experts[layer] = _digest(param[0])
            elif name.endswith(".engram.embed_tokens.weight"):
                if param.device.type != "meta":
                    engram[layer] = _digest(param[:ENGRAM_DIGEST_ROWS])
            elif name.endswith(".engram.embed_tokens.weight_scale_inv"):
                if param.device.type != "meta":
                    scales[layer] = _digest(param[:ENGRAM_DIGEST_ROWS])

        expected = set(range(num_layers))
        assert set(wo_a) == expected, (sorted(wo_a), num_layers)
        assert set(sinks) == expected, (sorted(sinks), num_layers)
        assert set(experts) == expected, (sorted(experts), num_layers)
        # An Engram lane must measure its tables; a rename would otherwise pass.
        assert set(engram) == engram_layers, (sorted(engram), sorted(engram_layers))
        return {
            "rank": get_tensor_model_parallel_rank(),
            "wo_a": wo_a,
            "sinks": sinks,
            "experts": experts,
            "engram": engram,
            "engram_scales": scales,
        }

    def dsv41_watch_graph(self):
        manager = self.model_runner.cudagraph_manager
        assert manager.graphs, "no captured decode graph"
        from unittest.mock import Mock

        manager.run_fullgraph = Mock(wraps=manager.run_fullgraph)
        manager.capture = Mock(wraps=manager.capture)

    def dsv41_graph_state(self):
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


def require_model_dir(case):
    """Skip a V4.1 lane whose model directory is not configured."""
    if case.skip_reason:
        pytest.skip(case.skip_reason)


def direct_case(monkeypatch, *, eager: bool = False):
    """The Engram case retargeted at direct reload, with its worker probe.

    ``VLLM_RELOAD_MODE=direct`` itself is passed by each lane's server
    environment, so the reference and the live server reload the same way.
    """
    # The vllm CLI and the spawned workers import the probe from this checkout.
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[5]), prepend=os.pathsep)
    base = DEEPSEEK_V41_ENGRAM_CASE
    args = (
        *base.extra_server_args,
        "--no-enable-prefix-caching",
        "--worker-extension-cls",
        f"{__name__}.DeepSeekV41ReloadProbe",
    )
    return replace(
        base,
        id="deepseek-v4.1-direct-eager" if eager else "deepseek-v4.1-direct-graph",
        extra_server_args=(*args, "--enforce-eager") if eager else args,
        observe_reload=observe_reload,
    )
