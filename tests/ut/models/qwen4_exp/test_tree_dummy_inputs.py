# SPDX-License-Identifier: Apache-2.0
"""CPU replay of native dummy caller guards and real Qwen4 input methods."""

import ast
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "vllm_ascend/models/qwen4_exp/model_state.py"
PACKAGE = types.ModuleType("qwen4_dummy_input_test")
PACKAGE.__path__ = [str(SOURCE.parent)]
sys.modules[PACKAGE.__name__] = PACKAGE


def state_class(*, old_condition=False):
    tree = ast.parse(SOURCE.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    methods = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in ("prepare_inputs", "_prepare_tree_ngram_inputs")
    ]
    if old_condition:
        prepare = next(node for node in methods if node.name == "prepare_inputs")
        # Replay the previous condition to prove the real caller reproduces the
        # startup failure, without modifying production source or fake counts.
        condition = next(node for node in prepare.body if isinstance(node, ast.If))
        condition.test = ast.parse(
            "self.tree is not None and input_batch.spec_tree_parents is not None", mode="eval"
        ).body

    class UpstreamInputs:
        def prepare_inputs(self, batch, req_states):
            return {
                "positions": batch.positions,
                "ngram_context": self.prefix,
                "query_start_loc": batch.query_start_loc,
            }

    definition = ast.ClassDef(
        name="ActualState",
        bases=[ast.Name(id="UpstreamInputs", ctx=ast.Load())],
        keywords=[],
        body=methods,
        decorator_list=[],
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), definition],
        type_ignores=[],
    )
    namespace = {
        "__name__": PACKAGE.__name__ + ".actual_state",
        "__package__": PACKAGE.__name__,
        "UpstreamInputs": UpstreamInputs,
        "torch": torch,
    }
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace["ActualState"]


def native_caller(state, batch, *, skip_attn):
    import vllm

    path = Path(vllm.__file__).parent / "v1/worker/gpu/model_runner.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GPUModelRunner")
    execute = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "execute_model")
    # Native execute_model skips this metadata branch during memory profiling,
    # but still builds model_inputs by calling model_state.prepare_inputs.
    guard = next(
        node
        for node in execute.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "batch_desc.num_ubatches > 1"
    )
    assign = next(
        node
        for node in execute.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "model_inputs" for target in node.targets)
    )
    metadata_calls = []
    state.prepare_attn = lambda *args, **kwargs: metadata_calls.append(True)
    namespace = {
        "self": SimpleNamespace(model_state=state, req_states=object()),
        "batch_desc": SimpleNamespace(num_ubatches=1),
        "dummy_run": True,
        "skip_attn_for_dummy_run": skip_attn,
        "input_batch": batch,
        "input_ids": batch.input_ids,
        "inputs_embeds": None,
    }
    # skip_attn=True must execute neither prepare_attn nor metadata indexing.
    exec(compile(ast.Module(body=[guard, assign], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["model_inputs"], metadata_calls


class DummyPLEInputTest(unittest.TestCase):
    def fixture(self, cls=None, parents=(-1, 0, 0), *, dummy=True, empty=False):
        cls = cls or state_class()
        state = cls()
        state.uses_ngram_embedding = True
        state.ngram_eos_token_id = -100
        state.prefix = torch.tensor([[100, 101]], dtype=torch.int64)
        state._tree_ngram_context = torch.full((16, 2), -9, dtype=torch.int64)
        state._tree_ple_query_start_loc = torch.arange(17, dtype=torch.int32)
        state.tree = SimpleNamespace(counts_host=(), columns=torch.zeros(1, 5), windows=torch.zeros(5, 4))
        state.qsa_prepared_input_adapter = SimpleNamespace(prepare_positions=lambda *args: None)
        state._remote_ple_layers = ()
        n = 0 if empty else len(parents)
        batch = SimpleNamespace(
            is_dummy=dummy,
            num_reqs=0 if empty else 1,
            num_tokens_after_padding=n,
            input_ids=torch.arange(10, 10 + n),
            positions=torch.arange(n),
            query_start_loc=torch.tensor([0] if empty else [0, n], dtype=torch.int32),
            query_start_loc_np=np.array([0] if empty else [0, n], dtype=np.int32),
            spec_tree_parents=torch.tensor([parents], dtype=torch.int32),
        )
        return state, batch

    def test_native_skipped_metadata_reproduces_old_empty_counts_crash(self):
        state, batch = self.fixture(state_class(old_condition=True))
        with self.assertRaises(IndexError):
            native_caller(state, batch, skip_attn=True)
        self.assertEqual(state.tree.counts_host, ())

    def test_dummy_and_idle_ignore_missing_or_stale_tree_step(self):
        class StaleCounts:
            def __getitem__(self, row):
                raise AssertionError("dummy must not read previous real tree counts")

        for empty in (False, True):
            for counts in ((), StaleCounts()):
                with self.subTest(empty=empty, counts=type(counts).__name__):
                    state, batch = self.fixture(empty=empty)
                    state.tree.counts_host = counts
                    before = state._tree_ngram_context.clone()
                    address = state._tree_ngram_context.data_ptr()
                    result, calls = native_caller(state, batch, skip_attn=True)
                    self.assertFalse(calls)
                    self.assertIs(result["query_start_loc"], batch.query_start_loc)
                    self.assertIs(result["ngram_context"], state.prefix)
                    self.assertEqual(state._tree_ngram_context.data_ptr(), address)
                    torch.testing.assert_close(state._tree_ngram_context, before)
                    self.assertIs(state.tree.counts_host, counts)

    def test_dummy_to_real_preserves_true_fork_ancestry(self):
        for parents in ((-1, 0, 0), (-1, 0, 1, 0, 3)):
            with self.subTest(parents=parents):
                state, batch = self.fixture(parents=parents)
                native_caller(state, batch, skip_attn=True)
                # On a real step the actual prepare_attn path has recorded this
                # batch's counts before prepare_inputs, as in native ordering.
                batch.is_dummy = False
                state.tree.counts_host = (len(parents) - 1,)
                result = state.prepare_inputs(batch, object())
                expected = []
                for node, parent in enumerate(parents):
                    history = [100, 101]
                    chain = []
                    while parent >= 0:
                        chain.append(int(batch.input_ids[parent]))
                        parent = parents[parent]
                    expected.append((history + chain[::-1])[-2:])
                self.assertEqual(result["ngram_context"].tolist(), expected)
                self.assertEqual(result["query_start_loc"].tolist(), list(range(len(parents) + 1)))
                # A subsequent dummy must not consume this valid real step.
                batch.is_dummy = True
                again, _ = native_caller(state, batch, skip_attn=True)
                self.assertIs(again["ngram_context"], state.prefix)
                self.assertEqual(state.tree.counts_host, (len(parents) - 1,))

    def test_real_empty_rank_has_no_tree_rows(self):
        state, batch = self.fixture(dummy=False, empty=True)
        result = state.prepare_inputs(batch, object())
        self.assertEqual(tuple(result["ngram_context"].shape), (0, 2))
        self.assertEqual(result["query_start_loc"].tolist(), [0])
        self.assertEqual(state.tree.counts_host, ())


if __name__ == "__main__":
    unittest.main()
