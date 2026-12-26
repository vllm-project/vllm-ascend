# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless encoding for a restricted INT8 Engram alphabet on Atlas A3."""

import torch

ROW_BYTES = 224


def pair79_dictionary(device: torch.device) -> torch.Tensor:
    """Store the 79² adjacent code pairs in base-79 order, padded to 32 bytes."""
    positive = [*range(1, 16), *range(16, 32, 2), *range(32, 64, 4), *range(64, 128, 8)]
    values = torch.tensor([-x for x in reversed(positive)] + [0] + positive, device="cpu", dtype=torch.float16)
    lut = torch.zeros((6248, 2), device="cpu", dtype=torch.float16)
    lut[: 79**2, 0] = values.repeat_interleave(79)
    lut[: 79**2, 1] = values.repeat(79)
    return lut.to(device)


def validate_pair79_codes(dtype: str, shape: list[int], end: int) -> int:
    """Validate the code header before allocation and again at load time."""
    if dtype not in ("I8", "INT8") or len(shape) != 2 or shape[1] != 256 or shape[0] < end:
        raise ValueError(
            f"pair79 requires a complete INT8 Engram table of width 256 with at least {end} rows, "
            f"got {dtype} with shape {shape}"
        )
    return shape[0]


def validate_pair79_scales(dtype: str, shape: list[int], rows: int) -> None:
    if dtype != "F8_E8M0" or shape != [rows, 8]:
        raise ValueError("pair79 requires eight E8M0 scales per row")
