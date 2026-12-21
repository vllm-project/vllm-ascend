# SPDX-License-Identifier: Apache-2.0
"""Real-weight Muse Glimmer image and video serving regression."""

import base64
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import regex as re
import requests
from huggingface_hub import snapshot_download as hf_snapshot_download
from huggingface_hub.constants import HF_HUB_OFFLINE
from modelscope import snapshot_download as ms_snapshot_download  # type: ignore[import-untyped]
from vllm import envs

from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free

MODEL = "meta-models/Muse-Glimmer-1.5-30B"
COLORS = {"red": (0, 0, 255), "blue": (255, 0, 0)}


def _frame(color: str) -> np.ndarray:
    return np.full((336, 336, 3), COLORS[color], dtype=np.uint8)


def _media_url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _video(path: Path, colors: tuple[str, str]) -> bytes:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 8, (336, 336))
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
    model_path = os.getenv("MUSE_GLIMMER_MODEL_PATH", MODEL)
    if model_path == MODEL and HF_HUB_OFFLINE:
        download = ms_snapshot_download if envs.VLLM_USE_MODELSCOPE else hf_snapshot_download
        try:
            model_path = str(download(MODEL, local_files_only=True))
        except (OSError, ValueError) as exc:
            pytest.skip(f"Muse Glimmer checkpoint is unavailable offline: {exc}")
        if not Path(model_path, "config.json").is_file():
            pytest.skip(f"Muse Glimmer configuration is unavailable offline: {model_path}")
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
