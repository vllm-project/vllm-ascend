# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the original decode graph after changing only DSV41 wo_a weights."""

import json
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.rlhf.common import (
    post_control,
    rlhf_server,
    server_visible_devices,
    wait_for_free_device_memory,
)
from tests.e2e.common.rlhf.weight_transfer.deepseek_v41 import direct_case, require_model_dir
from tests.e2e.common.rlhf.weight_transfer.reference_check import reference_serve_args, server_signature
from tests.e2e.common.rlhf.weight_transfer.weight_source import make_weight_source

GPU_MEMORY_UTILIZATION = 0.75


@contextmanager
def _checkpoint_server(checkpoint: Path, case):
    port = get_open_port()
    wait_for_free_device_memory(0, GPU_MEMORY_UTILIZATION)
    with rlhf_server(
        str(checkpoint),
        vllm_serve_args=reference_serve_args(case, port=port, gpu_memory_utilization=GPU_MEMORY_UTILIZATION),
        server_port=port,
        env_dict={
            "ASCEND_RT_VISIBLE_DEVICES": server_visible_devices(0, 1),
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_RELOAD_MODE": "direct",
        },
    ) as server:
        yield server


def _rpc(server, method, **kwargs):
    return post_control(server, "collective_rpc", json={"method": method, "kwargs": kwargs}, timeout=300).json()[
        "results"
    ][0]


def _negate_wo_a(checkpoint: Path) -> int:
    """Flip every grouped output projection in a generated sharded checkpoint.

    Only ``wo_a`` changes, so the two checkpoints are identical in every other
    parameter and the reference pair differs solely by what the direct reload
    has to write into graph-owned storage.
    """
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {index[name] for name in index if name.endswith(".wo_a.weight")}
    assert shards, "the generated checkpoint has no wo_a tensors"
    flipped = 0
    for shard in sorted(shards):
        state = load_file(checkpoint / shard)
        for name in [key for key in state if key.endswith(".wo_a.weight")]:
            state[name] = -state[name]
            flipped += 1
        save_file(state, checkpoint / shard, metadata={"format": "pt"})
    return flipped


def test_deepseek_v41_checkpoint_direct_reload_replays_original_graph(tmp_path, monkeypatch):
    case = direct_case(monkeypatch)
    require_model_dir(case)
    checkpoint_a, checkpoint_b = tmp_path / "A", tmp_path / "B"
    source = make_weight_source(case, torch.device("cpu"))
    # The source is seeded per tensor, so writing twice yields the same values
    # and B can be built by flipping wo_a in place instead of copying A.
    source.write_checkpoint(checkpoint_a)
    source.write_checkpoint(checkpoint_b)
    assert _negate_wo_a(checkpoint_b)

    with _checkpoint_server(checkpoint_b, case) as server:
        cold_b = server_signature(server, case, 1)

    with _checkpoint_server(checkpoint_a, case) as server:
        _rpc(server, "dsv41_watch_graph")
        cold_a = server_signature(server, case, 1)
        assert not cold_a.same_generation(cold_b), "wo_a-only perturbation is invisible to the prompts"
        before = _rpc(server, "dsv41_graph_state")
        assert before["pointers"] and before["replays"] > 0
        for checkpoint, reference in ((checkpoint_b, cold_b), (checkpoint_a, cold_a)):
            _rpc(server, "reload_weights", weights_path=str(checkpoint), is_checkpoint_format=True)
            actual = server_signature(server, case, 1)
            after = _rpc(server, "dsv41_graph_state")
            for key in ("pid", "graphs", "pointers"):
                assert after[key] == before[key], (checkpoint, key, before[key], after[key])
            assert after["captures"] == 0 and after["replays"] > before["replays"]
            assert actual.matches(reference), (checkpoint, actual, reference)
            before = after
