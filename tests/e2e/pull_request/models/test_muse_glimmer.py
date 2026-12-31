# SPDX-License-Identifier: Apache-2.0
"""Real-weight BF16 text and multimodal generation on Ascend 950DT devices."""

import base64
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import regex as re
import requests
from huggingface_hub.constants import HF_HUB_OFFLINE
from vllm import SamplingParams, envs

from tests.e2e.conftest import RemoteOpenAIServer, VllmRunner, wait_until_npu_memory_free

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
COLORS = {"red": (0, 0, 255), "blue": (255, 0, 0)}


def _model_path() -> str:
    local_path = os.getenv("MUSE_GLIMMER_MODEL_PATH")
    if local_path:
        assert Path(local_path, "config.json").is_file(), f"Invalid checkpoint: {local_path}"
        return local_path
    if not HF_HUB_OFFLINE:
        return MODEL
    try:
        if envs.VLLM_USE_MODELSCOPE:
            from modelscope import snapshot_download as ms_snapshot_download  # type: ignore[import-untyped]

            model_path = str(ms_snapshot_download(MODEL, local_files_only=True))
        else:
            from huggingface_hub import snapshot_download as hf_snapshot_download

            model_path = str(hf_snapshot_download(MODEL, local_files_only=True))
    except (OSError, ValueError) as exc:
        pytest.skip(f"Muse Glimmer checkpoint is unavailable offline: {exc}")
    if not Path(model_path, "config.json").is_file():
        pytest.skip(f"Muse Glimmer configuration is unavailable offline: {model_path}")
    return model_path


@pytest.mark.e2e_model(MODEL)
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
@wait_until_npu_memory_free()
def test_muse_glimmer_text_tp4_eager() -> None:
    """Check greedy answers alone and in a mixed-length batch at the context limit."""
    with VllmRunner(
        _model_path(),
        language_model_only=True,
        tensor_parallel_size=4,
        dtype="bfloat16",
        enforce_eager=True,
        block_size=128,
        enable_prefix_caching=False,
        enable_chunked_prefill=True,
        max_num_batched_tokens=1024,
        max_num_seqs=2,
        max_model_len=2048,
        gpu_memory_utilization=0.5,
    ) as runner:
        llm = runner.model
        tokenizer = llm.get_tokenizer()
        params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
        # Force chunked prefill and leave exactly eight positions for decode.
        suffix = tokenizer.encode("\nThe capital of France is", add_special_tokens=False)
        prefix = tokenizer.encode("This is a short sentence. " * 400, add_special_tokens=False)
        long_ids = prefix[: 2040 - len(suffix)] + suffix
        assert len(long_ids) == 2040
        prompts = [{"prompt_token_ids": long_ids}, {"prompt_token_ids": tokenizer.encode("2 + 2 =")}]
        batch = llm.generate(prompts, params, use_tqdm=False)
        for prompt, result, expected in zip(prompts, batch, ("Paris", "4"), strict=True):
            single = llm.generate([prompt], params, use_tqdm=False)[0].outputs[0]
            output = result.outputs[0]
            assert len(output.token_ids) == 8
            assert output.text.strip().startswith(expected), output.text
            assert len(single.token_ids) == 8
            assert single.text.strip().startswith(expected), single.text


def _frame(color: str) -> np.ndarray:
    return np.full((336, 336, 3), COLORS[color], dtype=np.uint8)


def _media_url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _video(path: Path, colors: tuple[str, str]) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 8, (336, 336))
    assert writer.isOpened(), "Could not create the MP4 test fixture"
    try:
        for color in colors:
            for _ in range(24):
                writer.write(_frame(color))
    finally:
        writer.release()
    return path.read_bytes()


@pytest.mark.e2e_model(MODEL)
@wait_until_npu_memory_free()
def test_muse_glimmer_multimodal_eager(tmp_path: Path) -> None:
    model_path = _model_path()
    args = [
        "--served-model-name",
        "glimmer",
        "--tensor-parallel-size",
        "4",
        "--dtype",
        "bfloat16",
        "--enforce-eager",
        "--max-model-len",
        "8192",
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        "4096",
        "--gpu-memory-utilization",
        "0.7",
        "--no-enable-prefix-caching",
        "--reasoning-parser",
        "muse_glimmer",
        "--limit-mm-per-prompt",
        '{"image":1,"video":1}',
    ]
    cases: list[tuple[list[dict[str, Any]], list[str]]] = [
        ([{"type": "text", "text": "What is 2 plus 2? Answer with a single digit."}], ["4"])
    ]
    for color in COLORS:
        success, encoded = cv2.imencode(".png", _frame(color))
        assert success
        cases.append(
            (
                [
                    {"type": "image_url", "image_url": {"url": _media_url("image/png", encoded.tobytes())}},
                    {"type": "text", "text": "What color fills the entire image? Answer with one color name."},
                ],
                [color],
            )
        )
    for colors in (("red", "blue"), ("blue", "red")):
        data = _video(tmp_path / f"{'-'.join(colors)}.mp4", colors)
        cases.append(
            (
                [
                    {"type": "video_url", "video_url": {"url": _media_url("video/mp4", data)}},
                    {
                        "type": "text",
                        "text": "What two colors fill the screen in this video, in chronological order? "
                        "Answer with just the two color names.",
                    },
                ],
                list(colors),
            )
        )

    with RemoteOpenAIServer(model_path, args, server_host="127.0.0.1") as server:
        for content, expected in cases:
            response = requests.post(
                server.url_for("v1", "chat", "completions"),
                json={
                    "model": "glimmer",
                    "messages": [{"role": "user", "content": content}],
                    "temperature": 0,
                    "max_tokens": 512,
                    "reasoning_effort": "low",
                },
                timeout=150,
            )
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"] or ""
            if expected == ["4"]:
                assert answer.strip() == "4", answer
            else:
                assert re.findall(r"\b(red|blue)\b", answer.lower()) == expected, answer
