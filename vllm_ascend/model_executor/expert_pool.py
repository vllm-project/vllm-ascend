# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Token roles and routing buffers shared by resident and offloaded expert pools."""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import torch

UNRESTRICTED = 0
CONTRIBUTOR = 1
RESTRICTED = 2


@dataclass(eq=False)
class ExpertPoolState:
    """Batch state and graph-stable buffers shared by resident target routers."""

    roles: torch.Tensor
    local_padding_roles: torch.Tensor
    token_shards: int
    suffix_experts: int
    triton_scratch: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    active: bool = False
    capturing: bool = False


def build_roles(
    *,
    query_start_loc,
    draft_counts,
    is_prefilling,
    padded_rows: int,
    protected_positions: int,
    include_single_decode: bool = True,
    num_tokens: int | None = None,
    verify_width: int | None = None,
) -> npt.NDArray[np.int32]:
    """Assign roles to real verification tails, leaving prefill and padding untouched."""
    if num_tokens is None:
        num_tokens = padded_rows
    if not 0 <= num_tokens <= padded_rows:
        raise ValueError("Invalid padded token count for expert pooling")
    roles: npt.NDArray[np.int32] = np.full(padded_rows, UNRESTRICTED, dtype=np.int32)
    if draft_counts is None:
        return roles
    for i, count in enumerate(draft_counts):
        begin, end = map(int, query_start_loc[i : i + 2])
        if not 0 <= begin <= end <= num_tokens:
            raise ValueError("Invalid request bounds for expert pooling")
        if is_prefilling[i]:
            continue
        drafts = int(count)
        if drafts < 0 or (verify_width is not None and drafts >= verify_width):
            raise ValueError("Draft count exceeds the configured verification width")
        if drafts == 0:
            # Only offload counts experts already needed by a one-token decode.
            if include_single_decode and end - begin == 1:
                roles[begin:end] = CONTRIBUTOR
            continue
        start = end - drafts - 1
        if start < begin:
            raise ValueError("Verification extends before the scheduled request")
        split = min(start + protected_positions, end)
        roles[start:split] = CONTRIBUTOR
        roles[split:end] = RESTRICTED
    return roles


def copy_roles(roles: torch.Tensor, values: npt.NDArray[np.int32]) -> None:
    # Each asynchronous submission needs independent host storage until the copy completes.
    source = torch.from_numpy(values)
    if roles.device.type == "npu":
        source = source.pin_memory()
    roles[: len(values)].copy_(source, non_blocking=True)


def allocate_workspace(rows: int, experts: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate FP32 routing scores and per-expert vote counts."""
    return (
        torch.empty((rows, experts), dtype=torch.float32, device=device),
        torch.empty(experts, dtype=torch.int32, device=device),
    )
