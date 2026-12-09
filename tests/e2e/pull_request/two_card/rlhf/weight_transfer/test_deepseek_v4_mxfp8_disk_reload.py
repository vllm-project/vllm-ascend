# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Set VLLM_TEST_MODEL to a local five-layer DeepSeek-V4 ModelSlim W8A8 MXFP8 checkpoint.

The case requires two Ascend 950DT devices and the MXFP8 MoE reload and worker
configuration context fixes.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest
import requests
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.rlhf.common import post_control, rlhf_server, server_visible_devices
from tests.e2e.common.rlhf.weight_transfer.reference_check import WeightUpdateTestWorkerExtension

PROJECTION = "layers.0.attn.wo_a"
WEIGHT = f"{PROJECTION}.weight"
SCALE = f"{PROJECTION}.weight_scale"


def _make_checkpoint_b(source: Path, target: Path):
    """Change only layer zero's wo_a. Unmodified shards can be shared read-only."""
    target.mkdir()
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    for path in source.iterdir():
        dest = target / path.name
        if path.name not in (index[WEIGHT], index[SCALE]):
            dest.symlink_to(path)
            continue
        with safe_open(path, framework="pt") as shard:
            tensors = {key: shard.get_tensor(key) for key in sorted(shard.keys())}
            if WEIGHT in tensors:
                weight = tensors[WEIGHT]
                assert weight.dtype == torch.float8_e4m3fn
                # Flip the E4M3 sign bit without rounding or requantizing.
                tensors[WEIGHT] = (weight.view(torch.uint8) ^ 0x80).view(weight.dtype)
            if SCALE in tensors:
                scale = tensors[SCALE]
                assert scale.dtype == torch.uint8
                # Raise finite E8M0 exponents by one, saturating before the NaN code.
                tensors[SCALE] = torch.where(scale < 254, scale + 1, scale)
            save_file(tensors, dest, metadata=shard.metadata())


class OutputProjectionReloadProbe(WeightUpdateTestWorkerExtension):
    def _weight_update_graph_managers(self):
        return {"target": self.model_runner.cudagraph_manager}

    def snapshot_output_projections(self):
        attention = self.get_model().get_submodule("model.layers.0.self_attn")
        assert attention.wo_a.weight.ndim == 3 and attention.wo_a.weight_scale.ndim == 4
        device = torch.device("npu", torch.npu.current_device())
        projections = {}
        for name, layer in (("wo_a", attention.wo_a), ("wo_b", attention.wo_b)):
            tensors = (layer.weight, layer.weight_scale)
            assert all(tensor.device == device for tensor in tensors), (name, device, [t.device for t in tensors])
            projections[name] = {
                "addresses": [tensor.data_ptr() for tensor in tensors],
                "digests": [
                    hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                    for tensor in tensors
                ],
            }
        return {"rank": get_tensor_model_parallel_rank(), "pid": os.getpid(), "projections": projections}


def _rpc(server, method, **kwargs):
    payload = {"method": method, "kwargs": kwargs, "timeout": 900}
    result = post_control(server, "collective_rpc", json=payload, timeout=900).json()["results"]
    assert len(result) == 2
    return result


def _snapshot(server):
    by_rank = {row["rank"]: row for row in _rpc(server, "snapshot_output_projections")}
    assert by_rank.keys() == {0, 1}
    return by_rank


def _serve(checkpoint):
    port = get_open_port()
    return rlhf_server(
        str(checkpoint),
        server_port=port,
        vllm_serve_args=[
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--served-model-name",
            "wo-a",
            "--tokenizer-mode",
            "deepseek_v4",
            "--quantization",
            "ascend",
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "2",
            "--enable-expert-parallel",
            "--distributed-executor-backend",
            "mp",
            "--max-model-len",
            "256",
            "--max-num-seqs",
            "1",
            "--max-num-batched-tokens",
            "256",
            "--kv-cache-memory-bytes",
            str(1 << 30),
            "--no-enable-prefix-caching",
            "--compilation-config",
            '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}',
            "--additional-config",
            '{"rl_config":{"enabled":true},"enable_prefill_mc2":true,"weight_nz_mode":0}',
            "--worker-extension-cls",
            f"{__name__}.OutputProjectionReloadProbe",
        ],
        env_dict={
            "ASCEND_RT_VISIBLE_DEVICES": server_visible_devices(0, 2),
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_RELOAD_MODE": "direct",
            "HCCL_BUFFSIZE": "1024",
            "HCCL_OP_EXPANSION_MODE": "CCU_SCHED",
        },
    )


def _generate(server):
    payload = {
        "model": "wo-a",
        "prompt": "The capital of France is",
        "temperature": 0,
        "seed": 0,
        "max_tokens": 8,
        "ignore_eos": True,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
        "logprobs": 5,
    }
    try:
        response = post_control(server, "v1/completions", json=payload)
    except requests.HTTPError as exc:
        raise AssertionError(f"completion failed: {exc.response.status_code} {exc.response.text}") from exc
    choice = response.json()["choices"][0]
    ids, scores = choice["token_ids"], choice["logprobs"]["top_logprobs"]
    assert len(ids) == len(scores) == 8 and all(scores)
    return ids, scores


def test_mxfp8_wo_a_disk_direct_reload(tmp_path):
    model_path = os.getenv("VLLM_TEST_MODEL", "")
    if not model_path or not (Path(model_path).expanduser() / "config.json").is_file():
        pytest.skip("VLLM_TEST_MODEL must point to a local five-layer DeepSeek-V4 ModelSlim MXFP8 checkpoint")
    a = Path(model_path).expanduser().resolve(strict=True)
    cfg = json.loads((a / "config.json").read_text())
    description = a / "quant_model_description.json"
    if cfg.get("model_type") != "deepseek_v4" or cfg.get("num_hidden_layers") != 5 or not description.is_file():
        pytest.skip("requires a five-layer DeepSeek-V4 ModelSlim checkpoint")
    quantization = json.loads(description.read_text())
    if any(quantization.get(f"layers.0.attn.{name}.weight") != "W8A8_MXFP8" for name in ("wo_a", "wo_b")):
        pytest.skip("requires ModelSlim W8A8 MXFP8 for wo_a and wo_b")
    b = tmp_path / "B"
    _make_checkpoint_b(a, b)

    with _serve(b) as server:
        cold_b, output_b = _snapshot(server), _generate(server)

    with _serve(a) as server:
        graphs = _rpc(server, "start_graph_execution_capture")
        cold_a, output_a = _snapshot(server), _generate(server)
        for rank in (0, 1):
            a_projections = cold_a[rank]["projections"]
            b_projections = cold_b[rank]["projections"]
            for name, first, second in zip(
                ("weight", "scale"), a_projections["wo_a"]["digests"], b_projections["wo_a"]["digests"], strict=True
            ):
                assert first != second, f"cold A/B rank {rank} wo_a {name} fingerprints match"
            assert a_projections["wo_b"]["digests"] == b_projections["wo_b"]["digests"], rank
        assert output_a != output_b, "the prompt did not distinguish the wo_a checkpoints"
        previous = _rpc(server, "snapshot_graph_execution")
        for checkpoint, reference, (ids, scores) in ((b, cold_b, output_b), (a, cold_a, output_a)):
            _rpc(server, "reload_weights", weights_path=str(checkpoint), is_checkpoint_format=True)
            live = _snapshot(server)
            for rank in (0, 1):
                assert live[rank]["pid"] == cold_a[rank]["pid"]
                for projection, snapshot in live[rank]["projections"].items():
                    assert snapshot["digests"] == reference[rank]["projections"][projection]["digests"], (
                        checkpoint,
                        rank,
                        projection,
                    )
                    assert snapshot["addresses"] == cold_a[rank]["projections"][projection]["addresses"], (
                        checkpoint,
                        rank,
                        projection,
                    )
            actual_ids, actual_scores = _generate(server)
            assert actual_ids == ids
            for got, want in zip(actual_scores, scores, strict=True):
                assert got == pytest.approx(want, abs=1e-4, rel=0)
            after = _rpc(server, "snapshot_graph_execution")
            for initial, old, new in zip(graphs, previous, after, strict=True):
                assert initial["graphs"]["target"]["graph_ids"]
                assert new["graphs"] == initial["graphs"]
                assert new["captures"]["target"] == 0
                assert new["replays"]["target"] > old["replays"]["target"]
            previous = after
