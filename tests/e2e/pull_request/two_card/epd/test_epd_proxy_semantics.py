# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0
"""MRV2 1E + 1PD regression against a single-server baseline."""

from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import pytest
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


@pytest.mark.e2e_model("Qwen/Qwen2.5-VL-7B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal", feature="", parallel="", deploy="epd", hardware="A3", quantization="BF16", graph_mode="eager"
)
@wait_until_npu_memory_free()
def test_concurrent_distinct_images_match_baseline(monkeypatch: pytest.MonkeyPatch) -> None:
    # Compare serial and concurrent captions exactly even when the decoder batches requests differently.
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    urls = images()
    bodies = [payload(url) for url in urls]
    text = payload(text="What is the capital of France? Answer in one word.")
    *expected, text_output = baseline([*bodies, text])
    assert expected[0] != expected[2], "The two source images must have different captions"

    encode, pd = get_open_ports_list(2)
    with TemporaryDirectory(dir="/dev/shm") as storage:
        args = [server_args(encode, storage=storage, encoder=True), server_args(pd, storage=storage)]
        with EPDServers(args) as servers, proxy(encode, pd) as port:
            for invalid in (payload(""), {**text, "messages": []}, payload(*urls[:3])):
                response = post(port, invalid)
                assert 400 <= response.status_code < 500, response.text
            assert complete(port, text) == text_output
            assert not ec_hashes(storage)

            # Duplicate each image while the first requests are still in flight.
            order = list(range(len(urls))) * 2
            with ThreadPoolExecutor(max_workers=len(order)) as pool:
                outputs = list(pool.map(lambda i: complete(port, bodies[order[i]], f"epd-{i}"), range(len(order))))
            assert outputs == [expected[i] for i in order]
            hashes = ec_hashes(storage)
            assert len(hashes) == len(urls)
    assert set(servers.loads) == hashes


@pytest.mark.e2e_model("Qwen/Qwen2.5-VL-7B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal", feature="", parallel="", deploy="epd", hardware="A3", quantization="BF16", graph_mode="eager"
)
@wait_until_npu_memory_free()
def test_fanout_preserves_image_identity_without_local_caches() -> None:
    # E receives two children and PD receives one request. The next local
    # counters diverge, so subsequent requests must use content-based hashes.
    first, second, third, _ = images()
    bodies = [payload(first, second, text="Describe both images briefly."), payload(third), payload(first)]
    expected = baseline(bodies)
    assert expected[1] != expected[2]

    encode, pd = get_open_ports_list(2)
    with TemporaryDirectory(dir="/dev/shm") as storage:
        no_cache = ["--mm-processor-cache-gb", "0"]
        args = [
            server_args(encode, storage=storage, encoder=True) + no_cache,
            server_args(pd, storage=storage) + no_cache,
        ]
        with EPDServers(args) as servers, proxy(encode, pd, mode="fanout") as port:
            for i, body in enumerate(bodies):
                assert complete(port, body, f"fanout-{i}") == expected[i]
                if i == 0:
                    assert 'epd_requests_total{stage="encode",status="ok"} 2' in metrics(port).splitlines()
            hashes = ec_hashes(storage)
            assert len(hashes) == 3
    assert set(servers.loads) == hashes
