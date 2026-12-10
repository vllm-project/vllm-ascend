# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 checkpoint fixtures for the shared weight-transfer transactions."""

import json
from collections.abc import Iterator
from functools import cached_property
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource

from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase

SPARSE_PROMPT_TOKENS = 4608
PROMPT_TOKEN_START = 1000
MAX_MODEL_LEN = 8192


class Step5CheckpointSource(WeightSource):
    """Re-iterate native checkpoint tensors without renaming, reshaping or casting.

    Metadata is read from safetensors headers on CPU. Each IPC trainer rank
    independently reads the same ordered payload onto its own device. The
    fixture must remain unchanged for the duration of a test session.
    """

    def __init__(self, directory: str | Path, device: str | torch.device = "cpu") -> None:
        self.directory = Path(directory).resolve()
        self.device = device
        index = self.directory / "model.safetensors.index.json"
        if index.exists():
            mapping = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.directory / "model.safetensors", framework="pt") as handle:
                mapping = dict.fromkeys(handle.keys(), "model.safetensors")
        if not mapping:
            raise ValueError("Empty Step5 checkpoint")
        self.entries = sorted(mapping.items())

    @property
    def seed(self) -> int:
        # Shared reference caching requires a payload identifier. This source
        # reads a fixed checkpoint; changing a seed cannot change its contents.
        return 0

    @seed.setter
    def seed(self, value: int) -> None:
        if value != 0:
            raise ValueError("Step5 checkpoint sources cannot generate alternate seeded payloads")

    @property
    def case_id(self) -> str:
        return "step5-checkpoint"

    def __iter__(self) -> Iterator[tuple[str, torch.Tensor]]:
        return self.iter_full()

    def iter_full(self) -> Iterator[tuple[str, torch.Tensor]]:
        for name, shard in self.entries:
            with safe_open(self.directory / shard, framework="pt") as handle:
                yield name, handle.get_tensor(name).to(self.device)

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        dtypes = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F16": torch.float16,
            "I64": torch.int64,
            "I32": torch.int32,
            "U8": torch.uint8,
            "BOOL": torch.bool,
        }
        result = []
        for name, shard in self.entries:
            with safe_open(self.directory / shard, framework="pt") as handle:
                tensor = handle.get_slice(name)
                dtype = tensor.get_dtype()
                if dtype not in dtypes:
                    raise ValueError(f"{name}: unsupported Step5 fixture dtype {dtype}")
                result.append(ParamMeta(name, dtypes[dtype], tuple(tensor.get_shape())))
        return result

    def write_checkpoint(self, directory: str | Path) -> None:
        """Expose the original files to the independent startup-load reference.

        Do not reconstruct the reference from ``iter_full``: an omission or a
        transformation in the transfer source must not alter both test lanes.
        Links also retain tokenizer, processor and remote-code assets without
        making another multi-GB copy of this immutable local fixture.
        """
        target = Path(directory).resolve()
        target.mkdir(parents=True, exist_ok=True)
        for entry in self.directory.iterdir():
            (target / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())


def step5_weight_source(case: WeightUpdateModelCase, device: torch.device) -> Step5CheckpointSource:
    """Top-level factory, picklable by the shared IPC trainer's spawn context."""
    return Step5CheckpointSource(case.model, device)


def step5_checkpoint_case(directory: str | Path, *, multimodal: bool = False) -> WeightUpdateModelCase:
    """Validate a configured fixture; model/loader failures must fail the test.

    These are coverage guards, not a proof of parameter completeness. The
    fixture's config and every required tensor must describe a complete model;
    its normal startup load remains the authoritative validation.
    """
    path = Path(directory).resolve()
    config = json.loads((path / "config.json").read_text())
    architecture = "Step5ForConditionalGeneration" if multimodal else "Step5ForCausalLM"
    if architecture not in config.get("architectures", ()):
        raise ValueError(f"Expected {architecture}, got {config.get('architectures')}")
    text_config = config.get("text_config", config)
    if config.get("quantization_config") or text_config.get("quantization_config"):
        raise ValueError("A non-quantized BF16 Step5 fixture is required")

    metadata = Step5CheckpointSource(path).metadata
    required = (
        ".moe.router_bias",
        ".moe.gate.weight",
        ".share_expert.",
        ".moe.gate_proj.weight",
        ".moe.up_proj.weight",
        ".moe.down_proj.weight",
        "lm_head.weight",
    )
    if multimodal:
        required += ("vision_model.", "vit_large_projector.")
    for fragment in required:
        if not any(fragment in meta.name for meta in metadata):
            raise ValueError(f"Step5 fixture does not exercise {fragment}")
    allowed_dtypes = (torch.bfloat16, torch.float32, torch.int64, torch.int32, torch.bool)
    if not any(meta.dtype == torch.bfloat16 for meta in metadata):
        raise ValueError("Step5 fixture must contain BF16 weights")
    for meta in metadata:
        if meta.dtype not in allowed_dtypes:
            raise ValueError(f"{meta.name}: expected a BF16 fixture with FP32/integer state, got {meta.dtype}")

    extra_args = ("--no-enable-prefix-caching", "--max-model-len", str(MAX_MODEL_LEN), "--max-num-seqs", "1")
    if multimodal:
        # Run the tower on every image request, including after both updates.
        extra_args += ("--mm-processor-cache-gb", "0")
    return WeightUpdateModelCase(
        # The shared oracle caches by case ID: two fixture paths must never
        # reuse one another's reference, even when their basenames match.
        id=f"step5-{'vl' if multimodal else 'text'}:{path}",
        model=str(path),
        hf_overrides={},
        # Four native KV heads require one local KV head per Ascend DSA rank.
        tensor_parallel_size=4,
        # Native topk=512 with 8-token regions needs >4096 tokens before
        # scoring chooses among history regions instead of retaining them all.
        # Token IDs make that coverage independent of tokenizer segmentation.
        prompts=(
            tuple(range(PROMPT_TOKEN_START, PROMPT_TOKEN_START + SPARSE_PROMPT_TOKENS)),
            "Explain why the sky is blue in one sentence:",
        ),
        weight_source_factory=step5_weight_source,
        image_prompt=multimodal,
        extra_server_args=extra_args,
    )


def step5_case_from_request(request, *, multimodal: bool = False) -> WeightUpdateModelCase:
    option = "--step5-vl-checkpoint" if multimodal else "--step5-text-checkpoint"
    directory = request.config.getoption(option)
    if directory is None:
        pytest.skip(f"Supply {option} with a complete reduced BF16 Step5 checkpoint")
    return step5_checkpoint_case(directory, multimodal=multimodal)
