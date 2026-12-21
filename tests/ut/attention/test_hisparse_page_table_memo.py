# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU tests for the per-forward memo of ``resident_decode_page_table``.

Every sparse layer of one decode step reads the same block table / state indices
with the same page stride, so the request page table is built once per forward
instead of once per layer. The build stays inside the forward: ACL graph capture
records it once and replay recomputes it from the refreshed input tensors.

``sfa_hisparse.py`` imports the NPU runtime, so the function is loaded from its
source file and run on real CPU tensors with a stubbed forward context, the same
way ``test_hisparse_offload_graph.py`` loads the layer decisions. ``torch.npu``
is provided by the shared ``tests/ut/conftest.py`` stubs.
"""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
LAYER_SOURCE = REPO_ROOT / "vllm_ascend" / "attention" / "sfa_hisparse.py"
FUNCTION = "resident_decode_page_table"


class _ForwardContext:
    """One forward context per step, as ``set_forward_context`` provides."""

    def __init__(self) -> None:
        self.current = SimpleNamespace(additional_kwargs={})

    def get(self) -> SimpleNamespace:
        return self.current


def _load_function(context: _ForwardContext):
    """Define ``resident_decode_page_table`` from source in a CPU namespace."""
    tree = ast.parse(LAYER_SOURCE.read_text(encoding="utf-8"), filename=str(LAYER_SOURCE))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == FUNCTION)
    namespace = {"torch": torch, "get_forward_context": context.get}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(LAYER_SOURCE), "exec"), namespace)
    return namespace[FUNCTION]


def _direct_table(resident_blocks: torch.Tensor, states: torch.Tensor, page_stride: int) -> torch.Tensor:
    """The original per-layer build, used as the bit-identity reference."""
    table = resident_blocks.index_select(0, states.clamp_min(0).long())
    table.clamp_min_(0).mul_(page_stride)
    return table.masked_fill_(states[:, None] < 0, 0)


def _inputs(num_reqs: int = 10, num_blocks: int = 40, width: int = 8192, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    resident_blocks = torch.randint(-1, 512, (num_blocks, width), generator=generator, dtype=torch.int32)
    states = torch.randint(-1, num_blocks, (num_reqs,), generator=generator, dtype=torch.int32)
    return resident_blocks, states


def test_bit_identical_to_per_layer_build():
    context = _ForwardContext()
    build = _load_function(context)
    resident_blocks, states = _inputs()
    for page_stride in (1, 4, 128):
        got = build(resident_blocks, states, page_stride)
        want = _direct_table(resident_blocks, states, page_stride)
        assert torch.equal(got, want)


def test_eleven_layers_build_once_per_forward():
    context = _ForwardContext()
    build = _load_function(context)
    resident_blocks, states = _inputs()
    tables = [build(resident_blocks, states, 4) for _ in range(11)]
    # Every layer of the step gets the very same table object (one build).
    assert all(t is tables[0] for t in tables)
    assert torch.equal(tables[0], _direct_table(resident_blocks, states, 4))
    assert len(context.current.additional_kwargs["hisparse_resident_page_tables"]) == 1


def test_different_page_stride_not_shared():
    context = _ForwardContext()
    build = _load_function(context)
    resident_blocks, states = _inputs()
    a = build(resident_blocks, states, 4)
    b = build(resident_blocks, states, 128)
    assert a is not b
    assert torch.equal(a, _direct_table(resident_blocks, states, 4))
    assert torch.equal(b, _direct_table(resident_blocks, states, 128))


def test_different_states_not_shared():
    context = _ForwardContext()
    build = _load_function(context)
    resident_blocks, states = _inputs()
    other_states = states.clone()
    other_states[0] = -1
    a = build(resident_blocks, states, 4)
    b = build(resident_blocks, other_states, 4)
    assert a is not b
    assert torch.equal(b, _direct_table(resident_blocks, other_states, 4))


def test_new_forward_recomputes_after_inplace_refresh():
    resident_blocks, states = _inputs()
    first = _ForwardContext()
    build_first = _load_function(first)
    before = build_first(resident_blocks, states, 4).clone()
    # The runner refreshes the block table in place for the next step (same address).
    resident_blocks.add_(1)
    second = _ForwardContext()
    build_second = _load_function(second)
    after = build_second(resident_blocks, states, 4)
    assert torch.equal(after, _direct_table(resident_blocks, states, 4))
    assert not torch.equal(after, before)


def test_all_invalid_states_null_page():
    context = _ForwardContext()
    build = _load_function(context)
    resident_blocks, _ = _inputs()
    states = torch.full((10,), -1, dtype=torch.int32)
    got = build(resident_blocks, states, 4)
    assert torch.equal(got, torch.zeros_like(got))


def test_empty_batch():
    context = _ForwardContext()
    build = _load_function(context)
    resident_blocks, _ = _inputs()
    states = torch.empty((0,), dtype=torch.int32)
    got = build(resident_blocks, states, 4)
    assert got.shape[0] == 0
    assert torch.equal(got, _direct_table(resident_blocks, states, 4))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
