# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import runpy
import sys
from importlib import import_module
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm import triton_utils

from vllm_ascend.ops.triton import glm5_next_cann_keypool


@pytest.fixture
def pack_indices(monkeypatch):
    # The CPU UT setup can replace triton.runtime and vLLM's Triton bindings.
    # Load the production kernel with real constexpr types and the CPU interpreter.
    if isinstance(sys.modules.get("triton.runtime"), Mock):
        runtime = getattr(sys.modules.get("triton"), "runtime", None)
        if isinstance(runtime, ModuleType):
            monkeypatch.setitem(sys.modules, "triton.runtime", runtime)
        else:
            monkeypatch.delitem(sys.modules, "triton.runtime")
    triton = pytest.importorskip("triton")
    tl = import_module("triton.language")
    interpreted_function = import_module("triton.runtime.interpreter").InterpretedFunction

    interpreter = SimpleNamespace(jit=lambda **_: interpreted_function, next_power_of_2=triton.next_power_of_2)
    monkeypatch.setattr(triton_utils, "triton", interpreter)
    monkeypatch.setattr(triton_utils, "tl", tl)
    return runpy.run_path(glm5_next_cann_keypool.__file__)["pack_keypool_indices"]


@pytest.mark.parametrize("use_output_buffer", [False, True], ids=["allocated", "shared"])
def test_pack_pool_ids_with_short_history_and_padded_rows(pack_indices, use_output_buffer):
    # Slice two columns out of four so each input row has guard values.
    source = torch.tensor(
        [[71, 0, 1, 72], [73, 0, 1, 74], [75, 3, -2, 76], [77, -1, 0, 78], [79, 1, 0, 80]], dtype=torch.int32
    )
    original = source.clone()
    metadata = SimpleNamespace(positions=torch.tensor([1, 6, 18, 19]), cum_query_lens=torch.tensor([2, 4]))
    # The fifth input row is padding. The sixth output row is spare capacity.
    storage = torch.full((6, 15), 99, dtype=torch.int32) if use_output_buffer else None
    output = storage[:, 1:-1] if storage is not None else None
    try:
        result = pack_indices(source[:, 1:3], metadata, 8, 4, output, pooled_indices=True)
    except ModuleNotFoundError as exc:
        # Some Triton builds load the NVIDIA Gluon package when the CPU interpreter
        # specializes its first argument. This is an interpreter dependency.
        if exc.name != "triton.experimental.gluon.nvidia":
            raise
        pytest.skip("The Triton CPU interpreter requires the unavailable NVIDIA Gluon package.")

    expected = torch.full((5, 11), -1, dtype=torch.int32)
    expected[0, :2] = torch.tensor([0, 1])  # Only a tail, no completed pool.
    expected[1, :7] = torch.arange(7)  # A four-token history followed immediately by its tail.
    expected[2, :4] = torch.tensor([12, 13, 14, 15])
    expected[2, 8:] = torch.tensor([16, 17, 18])
    expected[3, 4:8] = torch.arange(4)  # Position 19 completes a pool and has no tail.
    torch.testing.assert_close(result, expected.unsqueeze(1))
    torch.testing.assert_close(source, original)
    if storage is not None:
        expected_storage = torch.full((6, 15), 99, dtype=torch.int32)
        expected_storage[:5, 1:12] = expected
        expected_storage[:5, 12:14] = -1  # Alignment columns inside the output view.
        torch.testing.assert_close(storage, expected_storage)
