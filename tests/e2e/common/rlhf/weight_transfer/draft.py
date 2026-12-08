# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Draft update and restoration checks against normal startup loading."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeAlias

import requests
import torch
from modelscope import snapshot_download  # type: ignore[import-untyped]
from prometheus_client.parser import text_string_to_metric_families
from vllm import envs
from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
from vllm.utils.network_utils import get_open_port

from tests.e2e.common.rlhf.common import (
    post_control,
    rlhf_server,
    server_visible_devices,
    wait_for_free_device_memory,
)
from tests.e2e.common.rlhf.weight_transfer.case import DraftWeightUpdateCase, WeightUpdateModelCase
from tests.e2e.common.rlhf.weight_transfer.reference_check import (
    draft_serve_args,
    generation_signature,
    parameter_addresses,
    parameter_digests,
)
from tests.e2e.common.rlhf.weight_transfer.weight_source import FixedRandomWeightSource, fixed_startup_checkpoint

if TYPE_CHECKING:
    from pytest import MonkeyPatch

    from tests.e2e.conftest import RemoteOpenAIServer


DraftUpdate: TypeAlias = tuple[str, FixedRandomWeightSource, str]
DraftUpdates: TypeAlias = tuple[DraftUpdate, ...]
SendUpdate: TypeAlias = Callable[[str, FixedRandomWeightSource], None]
TransferContext: TypeAlias = Callable[["RemoteOpenAIServer", DraftUpdates], AbstractContextManager[SendUpdate]]

UPDATE_TIMEOUT = 300


class WeightUpdateClient(HTTPVLLMWeightSyncClient):
    """Select the draft START endpoint without changing the trainer protocol."""

    def __init__(self, base_url: str):
        super().__init__(base_url=base_url, timeout=UPDATE_TIMEOUT)
        self.is_draft = False

    def start_weight_update(self) -> None:
        self._post("start_draft_weight_update" if self.is_draft else "start_weight_update")


def draft_metrics(server: RemoteOpenAIServer) -> dict[str, float]:
    response = requests.get(server.url_for("metrics"), timeout=5)
    response.raise_for_status()
    names = ("vllm:spec_decode_num_drafts_total", "vllm:spec_decode_num_draft_tokens_total")
    counters: dict[str, float] = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in names:
                counters[sample.name] = counters.get(sample.name, 0.0) + sample.value
    assert all(name in counters for name in names), f"Missing speculative decoding counters: {counters}"
    return counters


def _worker_results(server: RemoteOpenAIServer, method: str, tensor_parallel_size: int) -> list[Any]:
    results = post_control(server, "collective_rpc", json={"method": method}).json()["results"]
    assert len(results) == tensor_parallel_size, f"{method}: expected {tensor_parallel_size} worker results"
    return results


def assert_graph_execution_reused(before, after, *, tensor_parallel_size: int = 1) -> None:
    assert len(before) == len(after) == tensor_parallel_size, "Missing worker graph execution records"
    for rank, (previous, current) in enumerate(zip(before, after)):
        assert current["graphs"] == previous["graphs"], f"Worker {rank}: captured graphs or managers changed"
        assert current["captures"] == previous["captures"], f"Worker {rank}: unexpected graph recapture"
        for role in ("target", "draft"):
            previous_replays = sum(n for name, n in previous["replays"].items() if name.startswith(f"{role}."))
            current_replays = sum(n for name, n in current["replays"].items() if name.startswith(f"{role}."))
            assert current_replays > previous_replays, f"Worker {rank}: {role} executed no full graph replay"


def collect_draft_observation(
    server: RemoteOpenAIServer,
    case: WeightUpdateModelCase,
    *,
    tensor_parallel_size: int = 1,
    capture_graphs: bool = False,
):
    """Observe every worker's parameters, derived state and draft proposals."""
    metrics_before = draft_metrics(server)
    signature, draft_outputs = [], []
    with server.get_client() as client:
        for prompt in case.prompts:
            _worker_results(server, "start_draft_output_capture", tensor_parallel_size)
            try:
                signature.extend(generation_signature(client, case.id, prompts=(prompt,)))
            finally:
                outputs = _worker_results(server, "finish_draft_output_capture", tensor_parallel_size)
            assert all(outputs), "No draft proposal was captured on one or more workers"
            draft_outputs.append(outputs)

    # Random weights need not have a useful acceptance rate, but the real draft
    # must participate and produce tokens before target verification.
    metrics_after = draft_metrics(server)
    assert all(metrics_after[name] > value for name, value in metrics_before.items()), (
        f"{case.id}: speculative decoding counters did not increase: before={metrics_before}, after={metrics_after}"
    )
    snapshots = _worker_results(server, "snapshot_weight_update_models", tensor_parallel_size)
    projections = _worker_results(server, "snapshot_draft_context_projections", tensor_parallel_size)
    # Parameter/projection contents compare per rank across cold/live servers;
    # storage addresses compare only within the same live server.
    observation = {
        "parameters": [parameter_digests(snapshot) for snapshot in snapshots],
        "generation": signature,
        "draft_outputs": draft_outputs,
        "context_projections": [{name: value["digest"] for name, value in rank.items()} for rank in projections],
    }
    runtime = {
        "projection_addresses": [{name: value["data_ptr"] for name, value in rank.items()} for rank in projections],
    }
    if capture_graphs:
        runtime["graph_execution"] = _worker_results(server, "snapshot_graph_execution", tensor_parallel_size)
    return snapshots, observation, runtime


def run_draft_weight_transfer(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    enforce_eager: bool,
    speculative_case: DraftWeightUpdateCase,
    *,
    backend: str,
    tensor_parallel_size: int,
    inference_device_index: int,
    trainer_device_index: int,
    transfer_context: TransferContext,
    reload_mode: str = "layerwise",
    check_target_update: bool = False,
) -> None:
    """Compare reloads with startup, optionally switching target/draft updates."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    torch.npu.set_device(trainer_device_index)
    device = torch.device("npu", trainer_device_index)
    case, draft_case = speculative_case.target, speculative_case.draft
    # Populate tokenizer assets before subsequent servers use the offline cache.
    if envs.VLLM_USE_MODELSCOPE:
        snapshot_download(case.model, allow_file_pattern=["*.json"], local_files_only=False)
    initial_source = FixedRandomWeightSource(case, device, seed=0, draft_case=draft_case, draft_seed=0)
    first_draft_updated = FixedRandomWeightSource(case, device, seed=0, draft_case=draft_case, draft_seed=1)
    assert initial_source.draft_source is not None
    assert first_draft_updated.draft_source is not None
    # Startup already provides the oracle for restoring D0. Most cases only
    # need a D1 cold load; one mixed case also measures a changed target.
    reference_sources = {"draft-1": first_draft_updated}
    planned_updates: list[DraftUpdate] = [("draft", first_draft_updated.draft_source, "draft-1")]
    if check_target_update:
        target_updated = FixedRandomWeightSource(case, device, seed=1, draft_case=draft_case, draft_seed=1)
        reference_sources["target-1"] = target_updated
        # T1/D1 checks shared embeddings/heads after switching update roles.
        # Restore T0 so the original T0/D1 oracle also checks target restoration.
        planned_updates.extend((("target", target_updated, "target-1"), ("target", initial_source, "draft-1")))
    planned_updates.append(("draft", initial_source.draft_source, "initial"))
    updates: DraftUpdates = tuple(planned_updates)
    env_dict = {
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_RELOAD_MODE": reload_mode,
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "ASCEND_RT_VISIBLE_DEVICES": server_visible_devices(inference_device_index, tensor_parallel_size),
    }

    @contextmanager
    def start_server(source, *, live=False):
        # Gate every TP worker and keep cold/live launch settings identical.
        for rank in range(tensor_parallel_size):
            wait_for_free_device_memory(inference_device_index + rank, 0.2)
        port = get_open_port()
        with (
            fixed_startup_checkpoint(source) as checkpoint,
            rlhf_server(
                checkpoint,
                vllm_serve_args=draft_serve_args(
                    Path(checkpoint),
                    speculative_case,
                    port,
                    enforce_eager=enforce_eager,
                    live=live,
                    backend=backend,
                    tensor_parallel_size=tensor_parallel_size,
                ),
                server_host="127.0.0.1",
                server_port=port,
                env_dict=env_dict,
            ) as server,
        ):
            yield server

    references = {}
    for reference_name, source in reference_sources.items():
        with start_server(source) as server:
            _, references[reference_name], _ = collect_draft_observation(
                server, case, tensor_parallel_size=tensor_parallel_size
            )
            (tmp_path / f"{reference_name}-reference.json").write_text(json.dumps(references[reference_name], indent=2))

    with (
        start_server(initial_source, live=True) as server,
        transfer_context(server, updates) as send_update,
    ):
        architectures = _worker_results(server, "draft_model_architecture", tensor_parallel_size)
        assert all(name.endswith(speculative_case.draft_architecture) for name in architectures), architectures
        if not enforce_eager:
            previous_graph_execution = _worker_results(server, "start_graph_execution_capture", tensor_parallel_size)
        try:
            before, references["initial"], original_runtime = collect_draft_observation(
                server, case, tensor_parallel_size=tensor_parallel_size, capture_graphs=not enforce_eager
            )
            (tmp_path / "initial-reference.json").write_text(json.dumps(references["initial"], indent=2))
            if not enforce_eager:
                (tmp_path / "initial-graph-execution.json").write_text(
                    json.dumps(original_runtime["graph_execution"], indent=2)
                )
                assert_graph_execution_reused(
                    previous_graph_execution,
                    original_runtime["graph_execution"],
                    tensor_parallel_size=tensor_parallel_size,
                )
                previous_graph_execution = original_runtime["graph_execution"]
            original_addresses = [parameter_addresses(snapshot) for snapshot in before]
            (tmp_path / "initial-snapshot.json").write_text(json.dumps(before, indent=2))
            assert all(
                parameter_digests(snapshot)["draft"] != reference["draft"]
                for snapshot, reference in zip(before, references["draft-1"]["parameters"])
            ), "Draft payload is not observable on one or more workers"
            # Different parameters alone cannot expose stale weights used by a
            # captured graph when both payloads happen to propose the same tokens.
            for rank in range(tensor_parallel_size):
                assert any(
                    initial[rank] != updated[rank]
                    for initial, updated in zip(
                        references["initial"]["draft_outputs"], references["draft-1"]["draft_outputs"]
                    )
                ), f"Worker {rank}: D0 and D1 produce identical draft proposals"

            for update_round, (role, source, reference_name) in enumerate(updates, start=1):
                print(f"[trainer] {speculative_case.id}: {role} update round={update_round}", flush=True)
                post_control(server, "pause")
                # Do not level-2 sleep: it discards both models, but this session
                # replaces only one. Failed transfers must leave scheduling paused.
                send_update(role, source)
                post_control(server, "resume")
                after, observation, runtime = collect_draft_observation(
                    server, case, tensor_parallel_size=tensor_parallel_size, capture_graphs=not enforce_eager
                )
                assert runtime["projection_addresses"] == original_runtime["projection_addresses"], (
                    f"{speculative_case.id}: {role} update {update_round} changed derived tensor storage"
                )
                if not enforce_eager:
                    (tmp_path / f"update-{update_round}-{role}-graph-execution.json").write_text(
                        json.dumps(runtime["graph_execution"], indent=2)
                    )
                    assert_graph_execution_reused(
                        previous_graph_execution, runtime["graph_execution"], tensor_parallel_size=tensor_parallel_size
                    )
                    previous_graph_execution = runtime["graph_execution"]
                (tmp_path / f"update-{update_round}-{role}-snapshot.json").write_text(json.dumps(after, indent=2))
                (tmp_path / f"update-{update_round}-{role}-generation.json").write_text(
                    json.dumps(observation["generation"], indent=2)
                )
                (tmp_path / f"update-{update_round}-{role}-draft-outputs.json").write_text(
                    json.dumps(observation["draft_outputs"], indent=2)
                )
                # Full per-rank snapshots prove both the update and isolation of
                # the other model, including shared embeddings/heads.
                assert observation == references[reference_name], (
                    f"{speculative_case.id}: {role} update {update_round} differs from startup"
                )
                assert [parameter_addresses(snapshot) for snapshot in after] == original_addresses, (
                    f"{speculative_case.id}: {role} update {update_round} changed parameter storage"
                )
        finally:
            if not enforce_eager:
                _worker_results(server, "finish_graph_execution_capture", tensor_parallel_size)
