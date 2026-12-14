# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""apply_temperature picks a tile that fits the UB for the logits dtype.

``apply_temperature`` splits a vocab row into ``BLOCK_SIZE`` tiles. The tile
must fit the Ascend A2/A3 unified buffer (192 KB) *including* the FP32 working
copy the kernel makes, so its size depends on the logits dtype: an FP32 row
needs 44032 * 4 B = 172 KB, while a 16-bit row keeps the loaded tile next to
the FP32 copy and needs 32768 * (4 + 2) B = 192 KB. A single hard-coded FP32
tile overflows the UB for fp16/bf16 logits and the kernel fails to compile
("ub overflow, requires 2113536 bits while 1572864 bits available").

The compile failure itself needs an NPU, so the regression is pinned here by
the launch parameters instead; the numerics of the 16-bit path are covered by
``tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_temperature.py``.
"""

import pytest
import torch

import vllm_ascend.worker.v2.sample.gumbel as gumbel

# 44032 * 4 bytes = 172 KB, the tile that fits the UB with FP32 logits alone.
_FP32_TILE = 44032
# 32768 * (4 + 2) bytes = 192 KB, the tile that fits the FP32 copy next to the
# loaded 16-bit tile.
_WIDE_TILE = 32768


def _capture_block_size(monkeypatch, dtype: torch.dtype) -> int:
    """Run ``apply_temperature`` on CPU and return the tile it launched with."""

    captured = {}

    class _CapturingKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                captured["grid"] = grid
                captured["kwargs"] = kwargs

            return _launch

    monkeypatch.setattr(gumbel, "_temperature_kernel", _CapturingKernel())
    logits = torch.zeros((2, 1000), dtype=dtype)
    mapping = torch.zeros(2, dtype=torch.int32)
    temperature = torch.full((2,), 0.7, dtype=torch.float32)

    gumbel.apply_temperature(logits, mapping, temperature)

    return captured["kwargs"]["BLOCK_SIZE"]


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (torch.float32, _FP32_TILE),
        # One 16-bit representative is enough here: the wrapper branches on
        # dtype == torch.float32, so fp16 and bf16 pick the same tile without
        # running the kernel. Both are covered numerically by the NPU test.
        (torch.float16, _WIDE_TILE),
    ],
)
def test_temperature_tile_fits_ub_for_dtype(monkeypatch, dtype, expected):
    assert _capture_block_size(monkeypatch, dtype) == expected


def test_temperature_tile_covers_vocab_once(monkeypatch):
    """The tile is only a split, so the grid still covers the whole row."""
    captured = {}

    class _CapturingKernel:
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                captured["grid"] = grid

            return _launch

    monkeypatch.setattr(gumbel, "_temperature_kernel", _CapturingKernel())
    logits = torch.zeros((3, 152064), dtype=torch.bfloat16)
    mapping = torch.zeros(3, dtype=torch.int32)
    temperature = torch.full((3,), 0.7, dtype=torch.float32)

    gumbel.apply_temperature(logits, mapping, temperature)

    num_tokens, num_blocks = captured["grid"]
    assert num_tokens == 3
    assert num_blocks * _WIDE_TILE >= 152064
    assert (num_blocks - 1) * _WIDE_TILE < 152064
