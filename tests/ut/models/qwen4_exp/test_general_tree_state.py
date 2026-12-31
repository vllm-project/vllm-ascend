# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""General-tree state/PLE/APC contracts, independently of NPU tree kernels."""

import ast
import importlib.util
import sys
import types
import unittest
from copy import copy
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "vllm_ascend/models/qwen4_exp"
PACKAGE = types.ModuleType("general_tree_cpu")
PACKAGE.__path__ = [str(SOURCE)]
sys.modules[PACKAGE.__name__] = PACKAGE


def module(name):
    spec = importlib.util.spec_from_file_location("general_tree_cpu." + name, SOURCE / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


PLE = module("tree_ple")
APC = module("tree_apc")
NGRAM = module("tree_metadata")
TRANSACTION = module("tree_ple_state")


def definitions(path, names, namespace, cls=None):
    nodes = ast.parse(path.read_text(encoding="utf-8")).body
    if cls is not None:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls).body
    nodes = [n for n in nodes if getattr(n, "name", None) in names]
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(path), "exec"), namespace)
    return namespace


def branch(parents, node):
    path = []
    while node >= 0:
        path.append(node)
        node = parents[node]
    return list(reversed(path))


PARENTS = [[-1, 0, 0, 1, 2, 2, 4, 5, 3], [-1, 0, 1, 0, 3, 1, 5, 6, 4]]


class BaseState:
    def __init__(self, config, device, slots):
        self.slots, self.width = slots, 4
        self.history = torch.arange(3, dtype=torch.int32).repeat(8, 1).to(device)
        self.initial = self.history[0].clone()
        self.path = self.slot_mappings = None

    def prepare_step(self, batch, counts, slots):
        self.path = None
        self.slot_mappings = slots
        self.recorded_parents = batch.spec_tree_parents
        self.recorded_counts = counts.copy()


class TestGeneralTreeState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        namespace = {
            "torch": torch,
            "np": np,
            "copy": copy,
            "AscendTreeState": BaseState,
            "__package__": PACKAGE.__name__,
        }
        definitions(ROOT / "vllm_ascend/worker/v2/spec_decode/tree_utils/commit.py", {"AscendMambaCommit"}, namespace)
        definitions(SOURCE / "tree_state.py", {"Qwen4TreeState"}, namespace)
        definitions(
            SOURCE / "model_state.py",
            {"bind_mtp_tree_topology", "bind_dflash_tree_depth", "record_tree_step"},
            namespace,
            "AscendQwen4ExpModelState",
        )
        cls.state_class, cls.methods = namespace["Qwen4TreeState"], namespace

    def state(self, mode="dflash", prefix=False):
        config = NS(speculative_config=NS(method=mode), cache_config=NS(enable_prefix_caching=prefix))
        return self.state_class(config, "cpu", 9, 8)

    def batch(self):
        parents = torch.tensor(PARENTS + [PARENTS[0]], dtype=torch.int32)
        return NS(
            num_reqs=2,
            num_draft_tokens=16,
            query_start_loc_np=np.array([0, 9, 18]),
            query_start_loc=torch.tensor([0, 9, 18]),
            positions=torch.arange(18),
            idx_mapping=torch.tensor([4, 1, -1]),
            spec_tree_parents=parents,
            spec_tree_path=None,
            is_dummy=False,
        )

    def test_dynamic_parents_and_mtp_identity_are_separate(self):
        tree = self.state()
        self.assertEqual(tree.mode, "dflash")
        self.assertIsNone(tree.parents_host)
        self.assertIsNone(tree.depths_host)
        self.assertEqual(tree.max_depth, 8)
        batch = self.batch()
        owner = NS(tree=tree, _mtp_tree_topology_bound=False)
        self.methods["record_tree_step"](owner, batch, np.array([False, False]), 2, False, object())
        self.assertIs(tree.recorded_parents, batch.spec_tree_parents)
        self.assertEqual(tree.counts_host, (8, 8))
        self.methods["bind_dflash_tree_depth"](owner, 5)
        self.assertEqual(tree.max_depth, 5)
        with self.assertRaisesRegex(ValueError, "static MTP"):
            self.methods["bind_mtp_tree_topology"](owner, (), ())
        mtp = NS(tree=self.state("mtp"), _mtp_tree_topology_bound=False)
        with self.assertRaisesRegex(ValueError, "must be bound"):
            self.methods["record_tree_step"](mtp, batch, np.array([False, False]), 2, False, object())
        with self.assertRaisesRegex(ValueError, "DFlash depth"):
            self.methods["bind_dflash_tree_depth"](mtp, 5)
        for invalid in (0, 9, True):
            with self.subTest(depth=invalid), self.assertRaises(ValueError):
                self.methods["bind_dflash_tree_depth"](owner, invalid)

    def test_history_commit_ignores_padding_and_follows_general_path(self):
        tree, batch = self.state(), self.batch()
        batch.spec_tree_path = torch.tensor([[0, 2, 5, 7, -1, -1, -1, -1, -1], [0, 1, 5, 6, 7, -1, -1, -1, -1]])
        initial = tree.history.clone()
        tree.slot_mappings = object()
        tree.commit(batch, torch.tensor([4, 5]))
        self.assertEqual(tree.history[4].tolist(), [4, 7, 9])  # width-2 + final three path nodes
        self.assertEqual(tree.history[1].tolist(), [7, 8, 9])
        torch.testing.assert_close(tree.history[7], initial[7])
        tree.slot_mappings = None
        tree.commit(batch, torch.ones(2, dtype=torch.int32))
        torch.testing.assert_close(tree.history[4], tree.initial)
        torch.testing.assert_close(tree.history[7], initial[7])

    def test_parent_shape_and_budget_guard_preserves_ordinary_prefill(self):
        tree, batch = self.state(), self.batch()
        batch.spec_tree_parents = batch.spec_tree_parents[:, :8]
        with self.assertRaisesRegex(ValueError, "fixed-width"):
            tree.record(batch, np.array([False, False]), 2, False, None)
        batch = self.batch()
        batch.query_start_loc_np = np.array([0, 10, 18])
        with self.assertRaisesRegex(ValueError, "node budget"):
            tree.record(batch, np.array([False, False]), 2, False, None)
        tree.record(batch, np.array([True, False]), 2, False, None)
        self.assertEqual(tree.counts_host, (-1, 7))

    def test_dflash_binding_follows_native_cache_setup_and_uses_original_depth(self):
        source = ROOT / "vllm_ascend/worker/v2/spec_decode/tree/speculator.py"
        nodes = ast.parse(source.read_text(encoding="utf-8")).body
        definition = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "AscendDFlash2TreeSpeculator")
        definition.body = [n for n in definition.body if isinstance(n, ast.FunctionDef) and n.name == "set_attn"]
        calls = []

        class Base:
            def set_attn(self, *args, **kwargs):
                calls.append(("native", args[1], kwargs["kernel_block_sizes"]))

        namespace = {"AscendDFlashSpeculator": Base, "DFlash2Speculator": type("DFlashBase", (), {})}
        body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), definition]
        exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(source), "exec"), namespace)
        proposer = object.__new__(namespace["AscendDFlash2TreeSpeculator"])
        proposer.num_speculative_steps = 7
        target = NS(num_speculative_tokens=32, bind_dflash_tree_depth=lambda value: calls.append(("depth", value)))
        proposer.set_attn(target, "cache", None, None, None, [128])
        self.assertEqual(calls, [("native", "cache", [128]), ("depth", 7)])
        calls.clear()
        proposer.set_attn(NS(), "other_cache", None, None, None, [128])
        self.assertEqual(calls, [("native", "other_cache", [128])])

    def test_general_ple_and_ngram_match_independent_branches(self):
        torch.manual_seed(123)
        for dtype in (torch.float32, torch.bfloat16):
            for dilation in (1, 2):
                x, prefix = torch.randn(2, 9, 3).to(dtype), torch.randn(2, 3 * dilation, 3).to(dtype)
                weights = torch.randn(3, 4).to(dtype)
                parents = torch.tensor(PARENTS)
                output = PLE.tree_ple_convolution(x, parents, prefix, weights, dilation)
                tokens = torch.arange(18).reshape(2, 9)
                history = torch.arange(-18, 0).reshape(2, 9)
                contexts = torch.empty(2, 9, 9, dtype=torch.long)
                NGRAM.fill_tree_ngram_context(tokens, parents, history, contexts)
                for row in range(2):
                    for node in range(9):
                        path = branch(PARENTS[row], node)
                        sequence = torch.cat((prefix[row], x[row, path]))
                        expected = sum(
                            sequence[-1 - 3 * dilation + tap * dilation].float() * weights[:, tap].float()
                            for tap in range(4)
                        )
                        torch.testing.assert_close(output[row, node], F.silu(expected.to(dtype)))
                        expected_history = (history[row].tolist() + tokens[row, path[:-1]].tolist())[-9:]
                        self.assertEqual(contexts[row, node].tolist(), expected_history)

    def test_general_transaction_and_apc_accept_every_prefix(self):
        torch.manual_seed(17)
        for row, parents in enumerate(PARENTS):
            inputs = torch.randn(1, 9, 2)
            prefix = torch.randn(1, 6, 2)
            for leaf in (6, 7, 8):
                accepted_path = branch(parents, leaf)
                path = torch.tensor([accepted_path + [-1] * (9 - len(accepted_path))])
                timeline = APC.ple_linear_timeline(inputs, prefix, path)
                for accepted in range(1, len(accepted_path) + 1):
                    expected = torch.cat((prefix, inputs[:, accepted_path[:accepted]]), dim=1)[:, -6:]
                    torch.testing.assert_close(APC.ple_prefix_window(timeline, 6, torch.tensor([accepted])), expected)
                    torch.testing.assert_close(
                        PLE.accepted_ple_prefix(inputs, prefix, path, torch.tensor([accepted])), expected
                    )
                cache = torch.cat((prefix, torch.zeros(1, 8, 2)), dim=1)
                tree = NS(
                    prefix_caching=True,
                    counts_host=(8,),
                    batch=NS(query_start_loc_np=[0, 9], spec_tree_parents=torch.tensor([parents])),
                )
                transaction = TRANSACTION.Qwen4PLETreeTransaction(tree)
                residual = torch.zeros(9, 2)
                weights = torch.randn(2, 4)
                metadata = NS(spec_state_indices_tensor=torch.tensor([0]), num_accepted_tokens=torch.ones(1))

                def no_stock_tree_dispatch(**kwargs):
                    self.fail("general tree rows reached stock chain convolution")

                transaction.verify(
                    NS(conv_state_len=6, short_conv_dilation=2),
                    no_stock_tree_dispatch,
                    inputs=inputs[0],
                    residual=residual,
                    outer_residual=None,
                    metadata=metadata,
                    conv_state=cache,
                    conv_weights=weights,
                )
                torch.testing.assert_close(
                    residual, PLE.tree_ple_convolution(inputs, torch.tensor([parents]), prefix, weights, 2)[0]
                )
                torch.testing.assert_close(cache[:, :6], prefix)
                transaction.commit(path, torch.tensor([len(accepted_path)]))
                torch.testing.assert_close(cache[:, : timeline.shape[1]], timeline)
                self.assertEqual(transaction.pending, [])

    def test_gdn_apc_linearization_matches_general_recurrent_branch(self):
        torch.manual_seed(8)
        for parents in PARENTS:
            raw = torch.randn(9, 2)
            initial = torch.randn(2, 2)
            k, v = torch.randn(9, 2), torch.randn(9, 2)
            g, beta = torch.sigmoid(torch.randn(9)), torch.sigmoid(torch.randn(9))
            states = []
            for node, parent in enumerate(parents):
                prior = initial if parent < 0 else states[parent]
                decayed = prior * g[node]
                states.append(decayed + beta[node] * torch.outer(v[node] - decayed @ k[node], k[node]))
            pages = torch.tensor([8, 3, 11, 1, 6, 4, 10, 2, 9])
            for leaf in (6, 7, 8):
                path = branch(parents, leaf)
                padded_path = torch.tensor(path + [-1] * (9 - len(path)))
                conv = torch.cat((torch.randn(2, 2), raw)).clone()
                before = conv.clone()
                temporal = torch.zeros(12, 2, 2)
                temporal[pages] = torch.stack(states)
                APC.linearize_gdn_tree_state(conv, temporal, pages, padded_path, 4)
                sequential = initial.clone()
                for accepted, node in enumerate(path, 1):
                    sequential *= g[node]
                    sequential += beta[node] * torch.outer(v[node] - sequential @ k[node], k[node])
                    torch.testing.assert_close(temporal[pages[accepted - 1]], sequential)
                    expected = torch.cat((before[:2], raw[path[:accepted]]))[-3:]
                    torch.testing.assert_close(conv[accepted - 1 : accepted + 2], expected)


if __name__ == "__main__":
    unittest.main()
