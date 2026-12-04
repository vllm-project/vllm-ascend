# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Launch-shape tests for the grammar bitmask override.

Upstream used to pass ``BLOCK_SIZE`` as an explicit argument; newer vLLM moved
it into ``@triton.heuristics``. The dispatcher's ``KernelOverride`` forwards
only the caller's args/kwargs, so the adapter must not require the argument.
Both call shapes are pinned here.
"""

import inspect

import torch

import vllm_ascend.ops.triton.apply_grammar_bitmask as grammar_module
from vllm_ascend.ops.triton.apply_grammar_bitmask import (
    _GRAMMAR_BITMASK_BLOCK_SIZE,
    apply_grammar_bitmask_npu,
)
from vllm_ascend.triton_kernel_overrides import TRITON_KERNEL_OVERRIDES

GRAMMAR_KEY = "vllm.v1.worker.gpu.structured_outputs._apply_grammar_bitmask_kernel"
VOCAB_SIZE = 151936
MASK_STRIDE = 8


class _RecordingKernel:
    """Stand-in for the Triton kernel: records the launch arguments."""

    def __init__(self) -> None:
        self.launches: list[tuple[tuple[int, ...], tuple[object, ...], dict[str, object]]] = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


def _patch_launch(monkeypatch) -> _RecordingKernel:
    kernel = _RecordingKernel()
    monkeypatch.setattr(grammar_module, "_apply_grammar_bitmask_kernel_impl", kernel)
    monkeypatch.setattr(grammar_module, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(grammar_module, "get_vectorcore_num", lambda: 40)
    return kernel


def _launch(monkeypatch, **kwargs):
    kernel = _patch_launch(monkeypatch)
    logits = torch.zeros(8, VOCAB_SIZE)
    logits_indices = torch.zeros(2, dtype=torch.int32)
    cu_num_logits = torch.arange(0, 9, 4, dtype=torch.int32)
    bitmask = torch.zeros(2, 32, dtype=torch.int32)
    apply_grammar_bitmask_npu(
        logits,
        logits.stride(0),
        logits_indices,
        cu_num_logits,
        bitmask,
        bitmask.stride(0),
        VOCAB_SIZE,
        MASK_STRIDE,
        **kwargs,
    )
    assert len(kernel.launches) == 1
    return kernel.launches[0]


def test_block_size_defaults_to_upstream_heuristic_value(monkeypatch):
    """New vLLM omits BLOCK_SIZE; the adapter must still launch."""
    grid, _, launch_kwargs = _launch(monkeypatch)

    assert _GRAMMAR_BITMASK_BLOCK_SIZE == 8192
    assert launch_kwargs["BLOCK_SIZE"] == _GRAMMAR_BITMASK_BLOCK_SIZE
    num_vocab_blocks = (VOCAB_SIZE + _GRAMMAR_BITMASK_BLOCK_SIZE - 1) // _GRAMMAR_BITMASK_BLOCK_SIZE
    assert launch_kwargs["NUM_VOCAB_BLOCKS"] == num_vocab_blocks
    assert grid == (min(40, 2 * num_vocab_blocks),)


def test_explicit_block_size_is_honored(monkeypatch):
    """v0.34.0 passes BLOCK_SIZE explicitly; it must override the default."""
    grid, _, launch_kwargs = _launch(monkeypatch, BLOCK_SIZE=4096)

    assert launch_kwargs["BLOCK_SIZE"] == 4096
    assert launch_kwargs["NUM_VOCAB_BLOCKS"] == (VOCAB_SIZE + 4095) // 4096
    assert grid == (min(40, 2 * ((VOCAB_SIZE + 4095) // 4096)),)


def test_override_table_registers_optional_block_size():
    """The dispatcher hands over this adapter verbatim, so the default is the
    only thing that keeps the upstream call site from raising TypeError."""
    impl = TRITON_KERNEL_OVERRIDES[GRAMMAR_KEY]

    assert impl is apply_grammar_bitmask_npu
    block_size = inspect.signature(impl).parameters["BLOCK_SIZE"]
    assert block_size.default == _GRAMMAR_BITMASK_BLOCK_SIZE
