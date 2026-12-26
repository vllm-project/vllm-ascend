# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step-local QFA plans for opted-in DFlash decode groups."""

from dataclasses import dataclass, field
from typing import Any

from vllm_ascend.attention.attention_v1 import AscendMetadata

QFAShape = tuple[int, int, int, int]


def verification_shapes(shapes: tuple[QFAShape, ...], draft_tokens: int) -> frozenset[QFAShape]:
    """Keep only complete GQA groups for the current verification width."""
    return frozenset(s for s in shapes if s[3] == draft_tokens + 1 and s[0] % s[1] == 0)


@dataclass
class DFlashQFAMetadata(AscendMetadata):
    decode_shapes: frozenset[QFAShape] = frozenset()
    # Never share the inherited cache: it also owns group-specific K-scale slots.
    verify_plans: dict[tuple, Any] = field(default_factory=dict)


def share_verify_plans(
    attn_metadata: dict[str, Any],
    layer_names: list[str],
    rows: int,
    prepared_metadata_ids: set[int],
    *,
    decode_shapes: frozenset[QFAShape],
) -> None:
    """Bind compatible groups once per build, before execution or graph capture."""
    if not layer_names or id(attn_metadata.get(layer_names[0])) in prepared_metadata_ids:
        return

    plans: dict[tuple[int, int], dict[tuple, Any]] = {}
    for metadata in attn_metadata.values():
        if not isinstance(metadata, DFlashQFAMetadata) or id(metadata) in prepared_metadata_ids:
            continue
        prepared_metadata_ids.add(id(metadata))
        metadata.decode_shapes = decode_shapes
        starts, lengths = metadata.query_start_loc_gpu, metadata.seq_lens_gpu
        if starts is not None and lengths is not None:
            # Both tensors stay alive throughout the build. Equal values in
            # distinct buffers may diverge on graph replay.
            metadata.verify_plans = plans.setdefault((id(starts), id(lengths)), {})
        else:
            metadata.verify_plans = {}
