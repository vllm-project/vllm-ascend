# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hash output lifetime and arithmetic checks without loading vLLM or CANN."""

import ast
import gc
import os
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/models/hy_v4_flash/engram.py"


def load_hash_functions():
    tree = ast.parse(SOURCE.read_text())
    names = {"hash_ngrams", "_write_ngram_hashes", "batched_hashes"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    state = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FlashNgramHashState")
    nodes.append(
        next(node for node in state.body if isinstance(node, ast.FunctionDef) and node.name == "prepare_batch_hashes")
    )
    namespace = {"np": np, "torch": torch, "os": os, "logger": Mock()}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace


class NpuOutput:
    """Only model the device/address contract for cache dispatch checks."""

    device = SimpleNamespace(type="npu")
    shape = (2, 1, 4)

    def data_ptr(self):
        return id(self)

    def stride(self):
        return (4, 4, 1)


@pytest.fixture
def hash_state():
    return SimpleNamespace(
        layout=SimpleNamespace(lookup_table=[0], pad_token_id=31),
        lookback_depth=2,
        token_map=torch.arange(32).flip(0),
        multipliers=torch.tensor([[1000000007, 1000000009, 1000000033]]).expand(2, -1),
        primes=torch.tensor([[[13, 17], [19, 23]]]).expand(2, -1, -1),
        offsets=torch.tensor([0, 13, 30, 49]).expand(2, -1),
        pad_id=0,
        visual_token_ids=(30,),
    )


def test_dynamic_npu_outputs_are_not_retained(hash_state):
    namespace = load_hash_functions()
    calls = 0

    def eager_hashes(*args):
        nonlocal calls
        calls += 1
        return args[-1]

    namespace["batched_hashes"] = eager_hashes
    # As in production, each graph would keep a strong reference to its output.
    namespace["DecodeHashGraph"] = lambda *args: SimpleNamespace(run=lambda *unused: args[-1])
    ids = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.int32)
    history = torch.zeros((1, 2), dtype=torch.int32)
    references = []
    for _ in range(256):
        output = NpuOutput()
        references.append(weakref.ref(output))
        assert namespace["prepare_batch_hashes"](hash_state, ids, history, [0, 1], output) is output
        del output
    gc.collect()
    assert all(reference() is None for reference in references)
    assert calls == 256
    assert not getattr(hash_state, "_decode_hash_graphs", {})


def test_executor_owned_output_reuses_graph(hash_state):
    namespace = load_hash_functions()
    namespace["DecodeHashGraph"] = Mock(side_effect=lambda *args: SimpleNamespace(run=Mock(return_value=args[-1])))
    ids = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.int32)
    history = torch.zeros((1, 2), dtype=torch.int32)
    output = NpuOutput()
    for _ in range(16):
        assert namespace["prepare_batch_hashes"](hash_state, ids, history, [0, 1], output, use_graph=True) is output
    assert namespace["DecodeHashGraph"].call_count == 1
    assert len(hash_state._decode_hash_graphs) == 1


@pytest.mark.parametrize("lengths", [[0, 0], [1], [1, 6, 0, 3], [6] * 8, [7, 0, 2]])
@pytest.mark.parametrize("padding", [0, 4])
def test_hash_results_match_request_local_reference(hash_state, lengths, padding):
    namespace = load_hash_functions()
    count = sum(lengths)
    generator = torch.Generator().manual_seed(1024)
    ids = torch.randint(-2, 34, (count + padding,), generator=generator)
    history = torch.randint(-2, 34, (len(lengths), 2), generator=generator)
    starts = np.cumsum([0, *lengths]).tolist()
    output = torch.full((2, count + padding, 4), 999, dtype=torch.int32)
    expected = torch.full_like(output, -1)
    for request, (start, stop) in enumerate(zip(starts, starts[1:])):
        if start != stop:
            expected[:, start:stop] = namespace["hash_ngrams"](
                ids[start:stop],
                history[request],
                hash_state.token_map,
                hash_state.multipliers,
                hash_state.primes,
                hash_state.offsets,
                hash_state.pad_id,
                hash_state.layout.pad_token_id,
                hash_state.visual_token_ids,
            )
    namespace["prepare_batch_hashes"](hash_state, ids, history, starts, output)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize("missing_map", [False, True])
def test_invalid_hash_state_is_rejected(hash_state, missing_map):
    namespace = load_hash_functions()
    if missing_map:
        hash_state.layout.lookup_table = None
    with pytest.raises(ValueError, match="Missing checkpoint|per-request lookback"):
        namespace["prepare_batch_hashes"](hash_state, None, None, [0, 1], None)
