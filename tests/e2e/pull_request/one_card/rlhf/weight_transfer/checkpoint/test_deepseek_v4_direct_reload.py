# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay the original decode graph after changing only DSV4 wo_a weights."""

import shutil
from contextlib import contextmanager

import pytest
import torch
from requests.exceptions import HTTPError
from safetensors.torch import load_file, save_file
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.rlhf.common import (
    is_paused,
    post_control,
    rlhf_server,
    server_visible_devices,
    wait_for_free_device_memory,
)
from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_CASE, deepseek_v4_direct_case
from tests.e2e.common.rlhf.weight_transfer.reference_check import reference_serve_args, server_signature
from tests.e2e.common.rlhf.weight_transfer.weight_source import make_weight_source


@contextmanager
def _checkpoint_server(checkpoint, case):
    port = get_open_port()
    utilization = 0.75
    wait_for_free_device_memory(0, utilization)
    args = reference_serve_args(case, port=port, gpu_memory_utilization=utilization)
    with rlhf_server(
        str(checkpoint),
        vllm_serve_args=args,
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


def _assert_graph_storage_unchanged(before, after):
    assert any(manager["graph_ids"] for manager in before["graphs"].values()), "No captured decode graph"
    for key in ("pid", "graphs", "pointers"):
        assert after[key] == before[key], (key, before[key], after[key])
    assert not any(after["captures"].values()), "Unexpected graph recapture"


def _assert_decode_graph_reused(before, after):
    _assert_graph_storage_unchanged(before, after)
    assert sum(after["replays"].values()) > sum(before["replays"].values()), "No decode graph replay"


@pytest.mark.e2e_model(DEEPSEEK_V4_CASE.model)
def test_deepseek_v4_checkpoint_direct_reload_replays_original_graph(tmp_path):
    case = deepseek_v4_direct_case()
    checkpoint_a, checkpoint_b = tmp_path / "A", tmp_path / "B"
    source = make_weight_source(case, torch.device("cpu"))
    source.write_checkpoint(checkpoint_a)
    checkpoint_b.mkdir()
    shutil.copyfile(checkpoint_a / "config.json", checkpoint_b / "config.json")
    state = load_file(checkpoint_a / "model.safetensors")
    projections = [name for name in state if name.endswith(".wo_a.weight")]
    assert len(projections) == 4
    for name in projections:
        state[name] = -state[name]
    save_file(state, checkpoint_b / "model.safetensors", metadata={"format": "pt"})
    del state

    with _checkpoint_server(checkpoint_b, case) as server:
        cold_b = server_signature(server, case, 1)

    with _checkpoint_server(checkpoint_a, case) as server:
        _rpc(server, "start_graph_execution_capture")
        cold_a = server_signature(server, case, 1)
        assert not cold_a.same_generation(cold_b), "wo_a-only perturbation is invisible to the prompts"
        before = _rpc(server, "dsv4_graph_state")
        assert len(before["pointers"]) == case.hf_overrides["num_hidden_layers"]
        assert sum(before["replays"].values()) > 0
        for checkpoint, reference in ((checkpoint_b, cold_b), (checkpoint_a, cold_a)):
            _rpc(server, "reload_weights", weights_path=str(checkpoint), is_checkpoint_format=True)
            _assert_graph_storage_unchanged(before, _rpc(server, "dsv4_graph_state"))
            actual = server_signature(server, case, 1)
            after = _rpc(server, "dsv4_graph_state")
            _assert_decode_graph_reused(before, after)
            assert actual.matches(reference), (checkpoint, actual, reference)
            before = after


@pytest.mark.e2e_model(DEEPSEEK_V4_CASE.model)
def test_deepseek_v4_checkpoint_direct_reload_recovers_after_invalid_shape(tmp_path):
    case = deepseek_v4_direct_case()
    checkpoint, corrupt = tmp_path / "A", tmp_path / "invalid"
    make_weight_source(case, torch.device("cpu")).write_checkpoint(checkpoint)
    corrupt.mkdir()
    shutil.copyfile(checkpoint / "config.json", corrupt / "config.json")
    state = load_file(checkpoint / "model.safetensors")
    projection = "model.layers.3.self_attn.wo_a.weight"
    state[projection] = state[projection][:, :-1].contiguous()
    save_file(state, corrupt / "model.safetensors", metadata={"format": "pt"})
    del state

    with _checkpoint_server(checkpoint, case) as server:
        reference = server_signature(server, case, 1)
        _rpc(server, "start_graph_execution_capture")
        before = _rpc(server, "dsv4_graph_state")
        post_control(server, "pause", params={"mode": "wait"})
        with pytest.raises(HTTPError) as rejected:
            _rpc(server, "reload_weights", weights_path=str(corrupt), is_checkpoint_format=True)
        assert rejected.value.response.status_code == 500
        assert is_paused(server.url_root)
        # The worker entered checkpoint layout before the loader rejected the malformed weight.
        interrupted = _rpc(server, "dsv4_weight_signature")
        assert len(interrupted["wo_a"][projection][1]) == 2

        _rpc(server, "reload_weights", weights_path=str(checkpoint), is_checkpoint_format=True)
        assert is_paused(server.url_root)
        _assert_graph_storage_unchanged(before, _rpc(server, "dsv4_graph_state"))
        post_control(server, "resume")
        assert server_signature(server, case, 1).matches(reference)
        after = _rpc(server, "dsv4_graph_state")
        _assert_decode_graph_reused(before, after)
