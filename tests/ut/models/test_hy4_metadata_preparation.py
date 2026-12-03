# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute production definitions against real CPU tensors and lifecycle probes."""

import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def definition(file, names, namespace):
    tree = ast.parse((ROOT / "vllm_ascend/models/hy_v4_flash" / file).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), file, "exec"), namespace)
    return namespace


ns = definition(
    "attention.py",
    ["flash_metadata_batch", "_flash_request_fields"],
    {
        "torch": torch,
        "dataclass": dataclass,
        "contextmanager": contextmanager,
        "_metadata_batch_fields": ContextVar("test_metadata_fields", default=None),
    },
)
definition("attention_metadata.py", ["FlashAttentionMetadata"], ns)
fields, scope = ns["_flash_request_fields"], ns["flash_metadata_batch"]


@pytest.mark.parametrize("n", [0, 1, 8, 32])
@pytest.mark.parametrize("precise", [False, True])
@pytest.mark.parametrize("mask", ["none", "decode", "mixed"])
def test_fields_match_original_and_groups_remain_independent(n, precise, mask):
    meta = SimpleNamespace(
        num_reqs=n,
        query_start_loc_cpu=torch.arange(n + 1, dtype=torch.int32) * 6,
        seq_lens_cpu=torch.arange(n, dtype=torch.int32) + 131072,
        is_prefilling=None
        if mask == "none"
        else torch.tensor([mask == "mixed" and i % 2 == 0 for i in range(n)], dtype=torch.bool),
    )
    prefill = () if meta.is_prefilling is None else tuple(meta.is_prefilling[:n].tolist())
    expected = (
        tuple(meta.query_start_loc_cpu[: n + 1].tolist()),
        tuple(meta.seq_lens_cpu[:n].tolist()),
        tuple(not x for x in prefill) if precise else (),
        prefill,
    )
    with scope():
        results = [fields(meta, precise) for _ in range(7)]
        assert all(x == expected and x is results[0] for x in results)
        groups = [
            ns["FlashAttentionMetadata"](
                results[i][0],
                results[i][1],
                torch.tensor([i]),
                torch.tensor([i + 1]),
                results[i][2],
                prefill_reqs=results[i][3],
            )
            for i in range(7)
        ]
        assert len({id(x) for x in groups}) == 7
        assert [x.block_table.item() for x in groups] == list(range(7))
        assert [x.slot_mapping.item() for x in groups] == list(range(1, 8))
    assert ns["_metadata_batch_fields"].get() is None
    # Same buffers contain the next batch: old values must never survive the scope.
    meta.seq_lens_cpu.add_(1)
    with scope():
        assert fields(meta, precise)[1] == tuple(meta.seq_lens_cpu.tolist())


def test_distinct_sources_and_request_counts_do_not_alias():
    a = SimpleNamespace(
        num_reqs=2,
        query_start_loc_cpu=torch.tensor([0, 6, 12]),
        seq_lens_cpu=torch.tensor([10, 20]),
        is_prefilling=None,
    )
    b = SimpleNamespace(**vars(a))
    b.seq_lens_cpu = torch.tensor([30, 40])
    with scope():
        assert fields(a, True)[1] == (10, 20)
        assert fields(b, True)[1] == (30, 40)
        b.num_reqs = 1
        assert fields(b, True)[1] == (30,)


def test_nested_and_failed_scopes_reset():
    with scope():
        outer = ns["_metadata_batch_fields"].get()
        with pytest.raises(RuntimeError), scope():
            assert ns["_metadata_batch_fields"].get() is not outer
            raise RuntimeError("metadata failure")
        assert ns["_metadata_batch_fields"].get() is outer
    assert ns["_metadata_batch_fields"].get() is None


def test_download_dependency_runs_off_caller_and_precedes_lookup():
    entered, release = Event(), Event()
    calls = []

    class Download:
        def synchronize(self):
            entered.set()
            assert release.wait(3)
            calls.append("download_complete")

    worker = definition(
        "engram_ops.py",
        ["_lookup_engram_rows_after_download"],
        {
            "_lookup_engram_rows": lambda fn, args: calls.append(("lookup", args)),
        },
    )["_lookup_engram_rows_after_download"]
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker, Download(), None, ("this_batch",))
        assert entered.wait(3)
        assert not future.done() and calls == []
        calls.append("caller_metadata")
        release.set()
        future.result(timeout=3)
    assert calls == ["caller_metadata", "download_complete", ("lookup", ("this_batch",))]


def test_download_failure_does_not_read_host_hashes():
    class Download:
        def synchronize(self):
            raise RuntimeError("D2H failed")

    worker = definition(
        "engram_ops.py",
        ["_lookup_engram_rows_after_download"],
        {
            "_lookup_engram_rows": lambda *a: pytest.fail("read before successful download"),
        },
    )["_lookup_engram_rows_after_download"]
    with pytest.raises(RuntimeError, match="D2H failed"):
        worker(Download(), None, ())
