# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import requests
from vllm.utils.network_utils import get_open_port

from examples.disaggregated_encoder.replay_pull import ec_cache_key
from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.two_card.epd.epd_utils import (
    HOST,
    MAX_MODEL_LEN,
    EPDServers,
    ec_hashes,
    images,
    payload,
    post,
    server_args,
)


@pytest.mark.e2e_model("Qwen/Qwen2.5-VL-7B-Instruct")
@pytest.mark.e2e_coverage(
    arch="multimodal", feature="", parallel="", deploy="epd", hardware="A3", quantization="BF16", graph_mode="eager"
)
@wait_until_npu_memory_free()
def test_mm_encoder_only_serves_independently() -> None:
    port = get_open_port()
    with (
        TemporaryDirectory(dir="/dev/shm") as storage,
        EPDServers([server_args(port, storage=storage, encoder=True)]),
    ):
        for prompt in ("Hello.", "Hello again."):
            response = post(port, {**payload(text=prompt), "max_tokens": 1})
            assert response.status_code == 200, response.text
            assert not ec_hashes(storage)

        for bad_input in (payload(""), payload(text=" hello" * (MAX_MODEL_LEN + 1))):
            response = post(port, {**bad_input, "max_tokens": 1})
            assert 400 <= response.status_code < 500, response.text
            assert not ec_hashes(storage)
            assert requests.get(f"http://{HOST}:{port}/health", timeout=10).status_code == 200

        response = post(port, {**payload(images()[0]), "max_tokens": 1})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["usage"]["completion_tokens"] == 0
        assert result["choices"][0]["message"]["content"] == ""
        handles = result["ec_transfer_params"]
        assert len(handles) == 1 and {ec_cache_key(key) for key in handles} == ec_hashes(storage)
        assert next(iter(handles.values()))["modality"] == "image"

    assert not Path(storage).exists()
