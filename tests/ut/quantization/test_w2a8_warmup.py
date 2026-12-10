# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute startup input/ownership contracts on CPU; no NPU execution proof."""

import ast
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def runner(monkeypatch):
    path = ROOT / "vllm_ascend/worker/v2/model_runner.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NPUModelRunner")
    methods = [
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_w2a8_prefill_warmup", "_prepare_w2a8_prefill_batch", "prepare_dummy_attn"}
    ]

    class Parent:
        def prepare_dummy_attn(self, batch, valid_state_slots=False):
            return "ordinary tables", "ordinary slots"

    module = ast.parse("from __future__ import annotations\nclass Runner(Parent):\n    pass\n")
    module.body[1].body = methods
    scope = {
        "Parent": Parent,
        "torch": torch,
        "contextmanager": contextmanager,
        "nullcontext": nullcontext,
        "get_group_layout": lambda group: group.kv_cache_spec,
        "AscendAttentionState": NS(PrefillNoCache="fresh prefill"),
        "update_cos_sin": Mock(),
        "prepare_v41_dummy_ring_state": Mock(),
    }
    exec(compile(module, str(path), "exec"), scope)
    monkeypatch.setattr(torch, "npu", NS(synchronize=Mock()), raising=False)
    obj = scope["Runner"]()
    obj.device = "cpu"
    obj.max_num_tokens = obj.max_model_len = 16
    obj.req_states = NS(req_id_to_index={})
    obj.execute_model_state = None
    obj.model_state = NS(attn_metadata=object(), pcp_context=object(), block_tables=object(), slot_mappings=object())
    obj.model_config = NS(get_vocab_size=lambda: 7)
    obj.kv_cache_config = NS(
        num_blocks=12,
        kv_cache_groups=[NS(kv_cache_spec=NS(block_size=size)) for size in (2, 4)],
    )
    obj.block_tables = NS(
        input_block_tables=[torch.full((1, 16), 9, dtype=torch.int32) for _ in range(2)],
        slot_mappings=torch.full((2, 16), 99, dtype=torch.int32),
    )
    obj.input_buffers = NS(
        input_ids=torch.full((16,), 5, dtype=torch.int64),
        positions=torch.full((16,), 7, dtype=torch.int64),
        seq_lens=torch.ones(1, dtype=torch.int32),
        seq_lens_cpu=torch.ones(1, dtype=torch.int32),
        query_start_loc=torch.ones(3, dtype=torch.int32),
        is_padding=torch.ones(16, dtype=torch.bool),
    )
    obj.pcp_manager = None
    obj._maybe_extend_slot_mappings = lambda batch, slots: slots
    return obj


@pytest.mark.parametrize("fail", [False, True])
def test_startup_borrows_unowned_pages_and_restores_inputs(runner, fail):
    buffers = [
        *vars(runner.input_buffers).values(),
        *runner.block_tables.input_block_tables,
        runner.block_tables.slot_mappings,
    ]
    original = [buffer.clone() for buffer in buffers]
    metadata = vars(runner.model_state).copy()
    # The warmup lifecycle never reads or snapshots KV contents. An idle
    # startup has no valid request pages; only the null page must remain unused.
    expected_error = pytest.raises(RuntimeError, match="injected") if fail else nullcontext()
    with expected_error, runner._w2a8_prefill_warmup(16) as tokens:
        assert tokens == 14  # ceil(N/2) + ceil(N/4) <= 11 available pages.
        batch = NS(
            num_reqs=1,
            num_tokens=tokens,
            num_tokens_after_padding=tokens,
            is_prefilling_np=np.zeros(1, dtype=bool),
            prefill_len_np=np.zeros(1),
            num_computed_tokens_np=np.ones(1),
            num_computed_prefill_tokens_np=np.ones(1),
            input_ids=runner.input_buffers.input_ids[:tokens],
            positions=runner.input_buffers.positions[:tokens],
            is_padding=runner.input_buffers.is_padding[:tokens],
        )
        tables, slots = runner.prepare_dummy_attn(batch)
        assert tables[0][0, :7].tolist() == list(range(1, 8))
        assert tables[1][0, :4].tolist() == list(range(8, 12))
        assert slots[0, 0] == 2 and slots[1, 0] == 32
        assert batch.attn_state == "fresh prefill" and batch.has_prefill
        assert not batch.decode_graph_eligible and not batch.is_padding.any()
        torch.testing.assert_close(batch.positions, torch.arange(tokens))
        torch.testing.assert_close(batch.input_ids, torch.arange(tokens) % 7)
        runner.model_state.attn_metadata = "temporary"
        runner.execute_model_state = object()
        if fail:
            raise RuntimeError("injected")
    for actual, expected in zip(buffers, original):
        torch.testing.assert_close(actual, expected)
    assert vars(runner.model_state) == metadata
    assert runner.execute_model_state is None
    assert not runner._w2a8_prefill_warmup_active
    assert runner.prepare_dummy_attn(NS(num_reqs=1)) == ("ordinary tables", "ordinary slots")


@pytest.mark.parametrize("state", ["requests", "forward", "empty cache", "zero tokens", "too many tokens"])
def test_startup_rejects_invalid_ownership_and_capacity(runner, state):
    tokens = 16
    if state == "requests":
        runner.req_states.req_id_to_index = {"live": 0}
    elif state == "forward":
        runner.execute_model_state = object()
    elif state == "empty cache":
        runner.kv_cache_config.num_blocks = 1
    elif state == "zero tokens":
        tokens = 0
    elif state == "too many tokens":
        tokens = 17
    with pytest.raises((ValueError, RuntimeError)), runner._w2a8_prefill_warmup(tokens):
        pytest.fail("Invalid warmup must fail before admission")


def test_startup_uses_pcp_layout_and_restores_scope_on_failure(runner):
    calls = []

    @contextmanager
    def startup_prefill_warmup(**kwargs):
        calls.append(kwargs)
        try:
            yield
        finally:
            calls.append("restored")

    local_tables, gathered_slots = object(), object()
    runner.pcp_manager = NS(
        startup_prefill_warmup=startup_prefill_warmup,
        prepare_startup_prefill_attn=lambda batch: (local_tables, gathered_slots),
    )
    with pytest.raises(RuntimeError, match="injected"), runner._w2a8_prefill_warmup(16):
        assert runner.prepare_dummy_attn(NS()) == (local_tables, gathered_slots)
        assert calls[0]["slot_mappings"].shape == (2, 14)
        assert calls[0]["prepare_batch"] == runner._prepare_w2a8_prefill_batch
        raise RuntimeError("injected")
    assert calls[-1] == "restored"
    assert not runner._w2a8_prefill_warmup_active
