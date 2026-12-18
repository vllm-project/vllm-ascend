# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""Concurrent E → P → D requests via ECExampleConnector and MooncakeConnectorV1."""

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import pytest
import regex as re
from prometheus_client.parser import text_string_to_metric_families
from vllm.utils.network_utils import get_open_ports_list

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.two_card.epd.epd_utils import (
    EPDServers,
    baseline,
    complete,
    ec_hashes,
    images,
    metrics,
    payload,
    post,
    proxy,
    server_args,
)

MODEL = "Qwen/Qwen3-VL-8B-Instruct"


def _kv_args(role: str, port: int) -> list[str]:
    config = {
        "kv_connector": "MooncakeConnectorV1",
        "kv_role": role,
        "kv_port": port,
        "kv_connector_extra_config": {
            "prefill": {"tp_size": 1, "dp_size": 1},
            "decode": {"tp_size": 1, "dp_size": 1},
        },
    }
    return ["--kv-transfer-config", json.dumps(config)]


def _remote_hits(port: int) -> float:
    return sum(
        sample.value
        for family in text_string_to_metric_families(metrics(port))
        for sample in family.samples
        if sample.name == "vllm:external_prefix_cache_hits_total"
    )


@pytest.mark.e2e_model("Qwen/Qwen3-VL-8B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal", feature="", parallel="", deploy="epd", hardware="A3", quantization="BF16", graph_mode="eager"
)
@wait_until_npu_memory_free()
def test_1e1p1d_matches_baseline() -> None:
    bodies = [payload(url, model=MODEL) for url in images()[::2]]
    expected = baseline(bodies)
    assert len(set(expected)) == len(bodies), "Captions must distinguish the two images"
    ids = ["epd-stop-sign", "epd-cherry-blossom"]
    encode, prefill, decode, p_kv, d_kv = get_open_ports_list(5)
    with TemporaryDirectory(dir="/dev/shm") as storage:
        args = [
            server_args(encode, MODEL, storage, encoder=True),
            server_args(prefill, MODEL, storage) + _kv_args("kv_producer", p_kv),
            server_args(decode, MODEL) + _kv_args("kv_consumer", d_kv),
        ]
        with EPDServers(args) as servers, proxy(encode, decode, prefill) as port:
            rejected = post(port, {**bodies[0], "n": 2, "temperature": 1.0})
            assert rejected.status_code == 400, rejected.text
            assert not ec_hashes(storage), "Unsupported fan-out reached the encoder"

            before = _remote_hits(decode)
            with ThreadPoolExecutor(max_workers=2) as pool:
                responses = list(pool.map(lambda body, rid: complete(port, body, rid), bodies, ids))
            assert responses == expected
            hashes = ec_hashes(storage)
            assert len(hashes) == len(bodies)

            deadline = time.monotonic() + 30
            while _remote_hits(decode) <= before:
                assert time.monotonic() < deadline, "D did not consume remote KV tokens"
                time.sleep(1)

    # Match P's exact internal allocations, including their random suffixes.
    # D adds its own suffix, so compare the public part of both IDs too.
    assert Counter(servers.loads) == Counter(hashes)
    assert Counter(servers.allocations) == Counter(remote for remote, _ in servers.pulls)
    assert Counter(re.sub(r"-[0-9a-f]{8}$", "", rid) for rid in servers.allocations) == Counter(
        f"chatcmpl-{rid}" for rid in ids
    )
    for remote, local in servers.pulls:
        assert re.sub(r"-[0-9a-f]{8}$", "", remote) == re.sub(r"-[0-9a-f]{8}$", "", local)
