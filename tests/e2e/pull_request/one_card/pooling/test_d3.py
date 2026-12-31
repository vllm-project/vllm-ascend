# SPDX-License-Identifier: Apache-2.0
"""Text-only D3 API coverage on one Ascend card."""

import hashlib
import importlib.util
import json
from pathlib import Path

import huggingface_hub
import pytest
import requests
import torch
from modelscope import snapshot_download  # type: ignore[import-untyped]
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import RemoteOpenAIServer

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("vllm.model_executor.models.d3") is None,
    reason="D3 needs a vLLM revision with native D3 support",
)

D3_REPO = "vllm-sr/d3-edge"
# Generate from the pinned checkpoint's CPU runtime: prepare the questions, run logits on the ordered
# batch, then softmax over each question's valid options.
REFERENCE_PATH = Path(__file__).with_name("d3_edge_reference.json")
REQUEST_TIMEOUT_SECONDS = 45
SOFTMAX_ATOL = 0.03


@pytest.fixture(scope="module")
def d3_reference():
    return json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def d3_server(d3_reference):
    model_path = snapshot_download(D3_REPO, local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE)
    # ModelScope can return an older cached revision in offline CI.
    manifest = Path(model_path) / "MODEL_MANIFEST.json"
    assert manifest.is_file(), f"Missing D3 checkpoint manifest in {model_path}"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == d3_reference["manifest_sha256"], (
        f"Expected D3 checkpoint {d3_reference['modelscope_revision']} in {model_path}. "
        "Refresh the cache or regenerate the CPU reference."
    )

    host = "127.0.0.1"
    port = get_open_port()
    server_args = [
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        D3_REPO,
        "--enforce-eager",
        "--max-model-len",
        "512",
        "--max-num-batched-tokens",
        "512",
        "--max-num-seqs",
        "4",
        "--limit-mm-per-prompt",
        '{"image": 0, "video": 0}',
    ]
    with RemoteOpenAIServer(
        model_path, server_args, server_host=host, server_port=port, auto_port=False, max_wait_seconds=240
    ) as server:
        yield server


def test_d3_pooling_matches_checkpoint_runtime(d3_server, d3_reference):
    cases = d3_reference["cases"]
    response = requests.post(
        d3_server.url_for("classify"),
        json={"model": D3_REPO, "input": [case["input_ids"] for case in cases]},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    assert response.status_code == 200, response.text
    outputs = response.json()["data"]

    for case, output in zip(cases, outputs, strict=True):
        logits = torch.tensor(output["probs"], dtype=torch.float32)
        expected = torch.tensor(case["probabilities"], dtype=torch.float32)
        assert logits.shape == (255,)
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(
            logits[: expected.numel()].softmax(-1),
            expected,
            atol=SOFTMAX_ATOL,
            rtol=0,
            msg=lambda message, question=case["question"]: f"{question}: {message}",
        )


def test_d3_systemone_endpoint(d3_server, d3_reference):
    questions = d3_reference["questions"]
    response = requests.post(
        d3_server.url_for("v1", "systemone"),
        json={"model": D3_REPO, "state": d3_reference["state"], "questions": questions},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["object"] == "structured_decision"
    answers = payload["answers"]
    assert set(answers) == set(questions)

    expected_keys = {
        "route": set(questions["route"]["criteria"]),
        "receipt": {"yes", "no"},
        "urgency": {"0", "1", "2"},
    }
    for key, answer in answers.items():
        assert answer["type"] == questions[key]["type"]
        probabilities = answer["probabilities"]
        assert set(probabilities) == expected_keys[key]
        assert all(value >= 0 for value in probabilities.values())
        assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-5)
        assert 0 <= answer["confidence"] <= 1

    assert answers["route"]["choice"] in expected_keys["route"]
    assert answers["receipt"]["noul"] == pytest.approx(answers["receipt"]["probabilities"]["yes"])
