# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Ascend 950DT TP8 layouts supported by the resident and DSpark AOT entry points."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from torch import Tensor

TP_SIZE = 8
PROPOSALS = (5, 7)
TARGET_ROWS = tuple(steps + 1 for steps in PROPOSALS)
MAX_LENGTH = 131072
TARGET_EXPERTS = 384
DRAFT_EXPERTS = 128
TARGET_TOPK = 6
DRAFT_TOPK = 3
LAYERS = 40
DRAFT_LAYERS = 3
HIDDEN = 5120
HIDDEN_SHARD = HIDDEN // TP_SIZE
VOCAB = 129280
VOCAB_SHARD = VOCAB // TP_SIZE
HC_MULT = 4
INTERMEDIATE = 2304
SWIGLU_LIMIT = 10
MX_GROUP_SIZE = 32
ENGRAM_WIDTH = 6144
ENGRAM_HASH_COLS = 24
ENGRAM_LOCAL_HASH_COLS = ENGRAM_HASH_COLS // TP_SIZE
ENGRAM_HEAD_DIM = 256
ENGRAM_SHARD = ENGRAM_WIDTH // TP_SIZE
AUX_LAYERS = tuple(range(LAYERS - 3, LAYERS))
ENGRAM_LAYERS = (1, 14)
QUANT_MODE_W4A8 = "W4A8_MXFP"
QUANT_MODE_W4A4 = "W4A4_MXFP4"


@dataclass(frozen=True, slots=True)
class DecodeShape:
    max_reqs: int = 1
    num_spec: int = 5

    def __post_init__(self) -> None:
        if self.max_reqs != 1 or self.num_spec not in PROPOSALS:
            raise ValueError("DSpark AOT requires one request and five or seven proposals")

    @property
    def target_rows(self) -> int:
        return self.max_reqs * (self.num_spec + 1)

    @property
    def draft_rows(self) -> int:
        return self.max_reqs * self.num_spec


def decode_shape(vllm_config: Any) -> DecodeShape:
    steps = getattr(getattr(vllm_config, "speculative_config", None), "num_speculative_tokens", None)
    if steps not in PROPOSALS:
        raise ValueError("DSpark requires five or seven proposals")
    return DecodeShape(num_spec=steps)


def active_shape() -> DecodeShape:
    from vllm_ascend.ascend_config import get_decode_backend

    backend = get_decode_backend()
    if backend is None:
        raise RuntimeError("Specialized decode shape requested before backend initialization")
    return backend.shape


def supports_engram_projection(width: int, hc_mult: int, dim: int, tp: int) -> bool:
    return (width, hc_mult, dim, tp) == (ENGRAM_WIDTH, HC_MULT, HIDDEN, TP_SIZE)


@dataclass(slots=True)
class DraftStepPlan:
    full_graph: bool
    markov: tuple[Any, ...] | None = None
    prepared: bool = False


@dataclass(frozen=True, slots=True)
class DeferredTail:
    """Deferred hyper-connection post-update and collapse operands for fused LMHead projection.

    For draft layers, ``x`` is the uncollapsed expert output and ``res/post/comb/pre``
    carry the mHC mixing tensors. For Resident Verify, residual update is already applied,
    so ``x`` and ``post`` are zeroed and ``comb`` is identity.
    """

    x: Tensor
    res: Tensor
    post: Tensor
    comb: Tensor
    pre: Tensor
    replay_cache: dict[Any, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def operands(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self.x, self.res, self.post, self.comb, self.pre
