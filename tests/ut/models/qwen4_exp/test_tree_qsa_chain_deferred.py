# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU state reconstruction against a per-node parent-snapshot reference."""

import ast
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import torch

SOURCE = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/tree_qsa_chain.py"


def methods():
    module = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(x for x in module.body if isinstance(x, ast.ClassDef) and x.name == "QSAChainSegmentStep")
    wanted = {"_deferred_parents", "_run_deferred", "commit"}
    functions = [copy.deepcopy(x) for x in cls.body if isinstance(x, ast.FunctionDef) and x.name in wanted]
    namespace = {
        "torch": torch,
        "UnsupportedChainTransaction": type("Unsupported", (ValueError,), {}),
        "QSAGeneralTreeStep": NS(commit=lambda *args: "general_commit"),
    }
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), str(SOURCE), "exec"), namespace
    )
    return namespace


class Rows:
    def __init__(self, cache):
        self.cache = cache
        self.parent = cache.clone()

    def read(self):
        # Match PageRowJournal advanced-index/fresh-gather ownership.
        return self.cache.clone()

    def write(self, values):
        self.cache.copy_(values)


class Fixture:
    names = ("key", "value", "raw", "rope", "compressed")

    def __init__(self, ratio, roots, parents):
        self.ratio, self.roots, self.fork_parents = ratio, roots, parents
        self.requests = list(range(len(roots)))
        self.widths = [17] * len(roots)
        self.deferred_state_eligible = True
        self.deferred_state = None
        self.calls = 0
        self._request_indices = None
        self.capacities = {
            "key": 64,
            "value": 64,
            "raw": 32 if ratio == 4 else 256,
            "rope": 32 if ratio == 4 else 256,
            "compressed": 32,
        }
        self.plan = NS(parents=tuple(tuple(range(-1, 15)) + (parent,) for parent in parents))
        self.caches, self.journals, self.writers = {}, [], []
        for name in self.names:
            capacity = self.capacities[name]
            dtype = torch.int64 if name == "rope" else torch.bfloat16
            cache = (torch.arange(len(roots) * capacity * 4, device="cpu").reshape(-1, 2, 2) % 31).to(dtype)
            self.caches[name] = cache
            rows = Rows(cache)
            owner = torch.arange(len(roots), device="cpu").repeat_interleave(capacity)
            self.journals.append(NS(rows=rows, owners=owner, restore_initial=lambda rows=rows: rows.write(rows.parent)))
            writers = torch.full((len(roots) * capacity,), -1, dtype=torch.long, device="cpu")
            for request in self.requests:
                for node in range(16):
                    slot = self.slot(name, request, node)
                    if slot is not None:
                        writers[slot] = node
            self.writers.append(writers)
        self.initial = {name: value.clone() for name, value in self.caches.items()}

    def logical(self, request, node):
        return self.roots[request] + (node if node < 16 else self.fork_parents[request] + 1)

    def slot(self, name, request, node):
        logical = self.logical(request, node)
        if name == "compressed":
            if (logical + 1) % self.ratio:
                return None
            logical //= self.ratio
        return request * self.capacities[name] + logical % self.capacities[name]

    def write_node(self, caches, request, node):
        parent_position = self.logical(request, node) - 1
        raw_index = request * self.capacities["raw"] + parent_position % self.capacities["raw"]
        history = int(caches["raw"][raw_index, 0, 0])
        for kind, name in enumerate(self.names):
            slot = self.slot(name, request, node)
            if slot is not None:
                caches[name][slot].fill_((history + 3 * node + request + kind) % 61)
        return caches["raw"][self.slot("raw", request, node), 0, 0]

    def _stage_segment(self, metadata, selected, positions):
        return selected, None, None, self.writers

    def _call(self, selected, local_positions, view, hidden_states, output, kwargs):
        for request, nodes in selected.items():
            for node in nodes:
                output[request, node] = self.write_node(self.caches, request, node)

    def reference(self):
        versions = []
        output = torch.empty((len(self.roots), 17), dtype=torch.bfloat16, device="cpu")
        for node in range(17):
            current = {name: value.clone() for name, value in self.initial.items()}
            for request in self.requests:
                parent = self.plan.parents[request][node]
                if parent >= 0:
                    for name in self.names:
                        capacity = self.capacities[name]
                        start = request * capacity
                        current[name][start : start + capacity] = versions[parent][name][start : start + capacity]
                output[request, node] = self.write_node(current, request, node)
            versions.append(current)
        return versions, output


class DeferredContracts(unittest.TestCase):
    def test_all_main_counts_and_alternative_paths_preserve_every_cache_byte(self):
        impl = methods()
        # Boundary roots exercise ratio4/128 completion and raw-ring wrap;
        # parents deliberately differ across requests in each batch.
        for ratio, roots, parents in [(4, (31, 127), (0, 14)), (128, (127, 255), (7, 2))]:
            with self.subTest(ratio=ratio, roots=roots, parents=parents):
                fixture = Fixture(ratio, roots, parents)
                expected, wanted_output = fixture.reference()
                output = torch.empty_like(wanted_output)
                positions = torch.arange(34, device="cpu")
                self.assertEqual(impl["_deferred_parents"](fixture), parents)
                impl["_run_deferred"](fixture, None, None, positions, output, {}, parents)
                self.assertEqual(fixture.calls, 2)
                self.assertTrue(torch.equal(output.view(torch.uint8), wanted_output.view(torch.uint8)))
                for name, initial in fixture.initial.items():
                    self.assertTrue(torch.equal(fixture.caches[name].view(torch.uint8), initial.view(torch.uint8)))
                for count in range(17):
                    counts = torch.tensor([count, count], dtype=torch.long, device="cpu")
                    path = torch.arange(17, device="cpu").repeat(2, 1)
                    impl["commit"](fixture, path, counts)
                    for request in fixture.requests:
                        for name in fixture.names:
                            capacity = fixture.capacities[name]
                            start = request * capacity
                            wanted = fixture.initial[name] if count == 0 else expected[count - 1][name]
                            actual = fixture.caches[name][start : start + capacity]
                            self.assertTrue(
                                torch.equal(
                                    actual.view(torch.uint8), wanted[start : start + capacity].view(torch.uint8)
                                )
                            )
                counts = torch.tensor([parent + 2 for parent in parents], dtype=torch.long, device="cpu")
                path = torch.zeros((2, 17), dtype=torch.long, device="cpu")
                for request, parent in enumerate(parents):
                    path[request, : parent + 1] = torch.arange(parent + 1, device="cpu")
                    path[request, parent + 1] = 16
                impl["commit"](fixture, path, counts)
                for name in fixture.names:
                    self.assertTrue(
                        torch.equal(fixture.caches[name].view(torch.uint8), expected[16][name].view(torch.uint8))
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
