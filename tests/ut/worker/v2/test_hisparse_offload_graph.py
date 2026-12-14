# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the HiSparse row-fetch decode graphs.

A decode batch with HiSparse pages off the device replays a graph that fetches the missing rows.
``aclgraph_utils.py`` and ``sfa_hisparse.py`` import the NPU runtime, so that code is loaded
from its source files and run on plain Python values:

- ``_offload_variants`` and ``_offload_graph_desc``, which name those graphs and pick one;
- ``dispatch`` of the graph manager and the methods that select, capture and drop those graphs;
- ``ModelWithContext``, which marks the forward that captures the row-fetch graphs, and the
  ledger of the layers that fetched rows in it, which a failed capture unmarks;
- the two decisions of ``sfa_hisparse.py`` that read that mark, and the record of the group
  that fetched rows.
- ``hisparse_step_metadata`` of ``model_runner.py``, which finds the residency flag of a step.
"""

import ast
import itertools
import sys
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
GRAPH_SOURCE = REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "aclgraph_utils.py"
LAYER_SOURCE = REPO_ROOT / "vllm_ascend" / "attention" / "sfa_hisparse.py"
CONTEXT_SOURCE = REPO_ROOT / "vllm_ascend" / "ascend_forward_context.py"
MODEL_RUNNER_SOURCE = REPO_ROOT / "vllm_ascend" / "worker" / "v2" / "model_runner.py"
MANAGER_UNDER_TEST = "ManagerUnderTest"
STEP_METADATA_CONNECTORS = (
    "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector",
    "vllm.distributed.kv_transfer.kv_connector.v1.multi_connector",
)
MANAGER_METHODS = (
    "dispatch",
    "_offload_variants_to_capture",
    "_has_paged_hisparse_decode_graphs",
    "_capture_offload_graphs",
    "_discard_offload_graphs",
)
GRAPH_DEFINITIONS = (
    "_OffloadDecodeDescriptor",
    "_offload_variants",
    "_offload_graph_desc",
    "RowFetchCaptureLedger",
    "_release_staged_rows",
    "ModelWithContext",
)
LAYER_FUNCTIONS = ("_resident_decode_capture_allowed", "_row_fetch_graph_matches_eager", "_record_row_fetch")
LAYER_GUARD = "_EXTRA_CTX.hisparse_offload_graph and (not _row_fetch_graph_matches_eager(cache))"
HISPARSE_SFA_MODULE = "vllm_ascend.attention.sfa_hisparse"
PROXY = "_ExtraForwardContextProxy"
FULL = "FULL"
NONE = "NONE"
PIECEWISE = "PIECEWISE"
NO_LORA = 0
ONE_LORA = 1
CAPTURE_FAILED = (
    "[hisparse] Capturing the row-fetch decode graphs failed; batches with pages off the device run eagerly."
)


@dataclass(frozen=True)
class BatchExecutionDescriptor:
    """The fields of ``vllm.v1.worker.gpu.cudagraph_utils.BatchExecutionDescriptor``."""

    cg_mode: str
    num_tokens: int
    num_reqs: int | None
    uniform_token_count: int | None = None
    max_query_len: int | None = None
    num_active_loras: int = 0
    num_ubatches: int = 1


def _parse(path: Path) -> tuple[str, ast.Module]:
    text = path.read_text(encoding="utf-8")
    return text, ast.parse(text, filename=str(path))


def _run(code: str | list[ast.stmt], namespace: dict, name: str) -> None:
    """Define ``code`` in ``namespace``, under the file name it comes from."""
    module = ast.Module(body=code, type_ignores=[]) if isinstance(code, list) else ast.parse(code, filename=name)
    exec(compile(module, name, "exec"), namespace)


class _StubModule:
    """What ``ModelWithContext`` needs from ``torch.nn.Module``."""

    def __init__(self) -> None:
        self._modules: dict[str, object] = {}

    def __call__(self, *args: object, **kwargs: object) -> object:
        return self.forward(*args, **kwargs)

    def __getattr__(self, name: str):
        # torch.nn.Module raises AttributeError for a name outside ``_modules``.
        raise AttributeError(name)


class _Model(_StubModule):
    """The wrapped model: records the capture mark of each forward."""

    def __init__(self, mark: Callable[[], object], fail: bool = False) -> None:
        super().__init__()
        self.mark = mark
        self.fail = fail
        self.forwards: list[object] = []

    def forward(self, *args: object, **kwargs: object) -> str:
        self.forwards.append(self.mark())
        if self.fail:
            raise LookupError("forward failed")
        return "output"


class _Metadata:
    """``device_metadata`` stand-in that counts its calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def begin_forward(self) -> None:
        self.calls.append("begin_forward")

    def finish(self) -> None:
        self.calls.append("finish")


class _Npu:
    """The ``torch.npu`` calls of the graph manager, with the calls counted."""

    def __init__(self) -> None:
        self.capturing = False
        self.synchronizations = 0

    def is_current_stream_capturing(self) -> bool:
        return self.capturing

    def synchronize(self) -> None:
        self.synchronizations += 1


class _Logger:
    """``logger`` stand-in that keeps every message."""

    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] = []

    def __getattr__(self, level: str) -> Callable[..., None]:
        def log(message: str, *args: object) -> None:
            self.messages.append((level, message % args if args else message))

        return log

    def of_level(self, level: str) -> list[str]:
        return [message for logged, message in self.messages if logged == level]


class _ForwardContexts:
    """A forward context per code namespace, as ``set_forward_context`` provides one per step."""

    def __init__(self, **extra: object) -> None:
        self.current = SimpleNamespace(cudagraph_runtime_mode=NONE, additional_kwargs=dict(extra))

    def get(self) -> SimpleNamespace:
        return self.current


class _BaseManager:
    """Stand-in for ``ModelCudaGraphManager``: answers and records every ``dispatch`` call."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.vllm_config = None
        # Token count that the base class pads a uniform decode batch up to.
        self.padded_tokens: dict[int, int] = {}
        self.force_eager_target = False
        self.graphs: dict[BatchExecutionDescriptor, object] = {}
        self._offload_variants: list[BatchExecutionDescriptor] = []
        self._capture_descs: dict[str, list[BatchExecutionDescriptor]] = {}

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        self.calls.append(
            {
                "num_reqs": num_reqs,
                "num_tokens": num_tokens,
                "uniform_token_count": uniform_token_count,
                "num_active_loras": num_active_loras,
                "max_query_len": max_query_len,
                "num_ubatches": num_ubatches,
            }
        )
        if uniform_token_count is not None:
            num_tokens = max(num_tokens, self.padded_tokens.get(uniform_token_count, num_tokens))
        return BatchExecutionDescriptor(
            FULL if uniform_token_count is not None else NONE,
            num_tokens,
            num_reqs,
            uniform_token_count,
            max_query_len,
            num_active_loras,
            num_ubatches,
        )


def _forward_proxy(namespace: dict) -> None:
    """Define the real forward-context proxy as ``_EXTRA_CTX``; it rejects unregistered names."""
    namespace["Any"] = Any
    _, tree = _parse(CONTEXT_SOURCE)
    _run(
        [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == PROXY],
        namespace,
        str(CONTEXT_SOURCE),
    )
    namespace["_EXTRA_CTX"] = namespace[PROXY]()


def _graph_code() -> SimpleNamespace:
    """The code of ``aclgraph_utils.py`` for the row-fetch graphs, bound to stand-ins."""
    contexts = _ForwardContexts()
    namespace: dict = {
        "_BaseManager": _BaseManager,
        "BatchExecutionDescriptor": BatchExecutionDescriptor,
        "CUDAGraphMode": SimpleNamespace(NONE=NONE, PIECEWISE=PIECEWISE, FULL=FULL),
        "Callable": Callable,
        "Mapping": Mapping,
        "dataclass": dataclass,
        "get_forward_context": contexts.get,
        "logger": _Logger(),
        "nn": SimpleNamespace(Module=_StubModule),
        "torch": SimpleNamespace(npu=_Npu()),
    }
    _forward_proxy(namespace)
    text, tree = _parse(GRAPH_SOURCE)
    _run(
        [
            node
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in GRAPH_DEFINITIONS
        ],
        namespace,
        str(GRAPH_SOURCE),
    )
    manager = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ModelAclGraphManager")
    methods = {node.name: node for node in manager.body if isinstance(node, ast.FunctionDef)}
    missing = [name for name in MANAGER_METHODS if name not in methods]
    assert not missing, missing
    assert not any(methods[name].decorator_list for name in MANAGER_METHODS)
    lines = text.splitlines(keepends=True)
    body = "\n\n".join(
        textwrap.dedent("".join(lines[methods[name].lineno - 1 : methods[name].end_lineno])) for name in MANAGER_METHODS
    )
    _run(f"class {MANAGER_UNDER_TEST}(_BaseManager):\n{textwrap.indent(body, '    ')}", namespace, str(GRAPH_SOURCE))
    return SimpleNamespace(**namespace)


def _layer_code(marked: bool | None) -> dict:
    """The two layer decisions of ``sfa_hisparse.py`` and the guard that raises in the capture."""
    namespace: dict = {"get_forward_context": _ForwardContexts().get}
    _forward_proxy(namespace)
    if marked is not None:
        namespace["_EXTRA_CTX"].hisparse_offload_graph = marked
    _, tree = _parse(LAYER_SOURCE)
    _run(
        [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in LAYER_FUNCTIONS],
        namespace,
        str(LAYER_SOURCE),
    )
    guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.unparse(node.test) == LAYER_GUARD)
    namespace["cache"] = None
    namespace["_guard"] = compile(ast.Module(body=[guard], type_ignores=[]), str(LAYER_SOURCE), "exec")
    return namespace


def _layer_guard(layer: dict, cache: SimpleNamespace) -> None:
    """Run the ``if`` of the layer forward that stops a capture which a replay would not match."""
    layer["cache"] = cache
    exec(layer["_guard"], layer)


# Tokens scheduled per request of a batch.
SCHEDULED_TOKENS = {
    "empty": torch.empty(0, dtype=torch.int64),
    "one_request": torch.tensor([1]),
    "decode_8": torch.tensor([1] * 8),
    "verify_8": torch.tensor([2] * 8),
    "mixed": torch.tensor([1, 1, 5, 1]),
}


def _batch(num_scheduled_tokens: torch.Tensor) -> dict:
    """The ``dispatch`` arguments of a batch, derived from its per-request token counts."""
    num_reqs = num_scheduled_tokens.numel()
    num_tokens = int(num_scheduled_tokens.sum())
    max_query_len = int(num_scheduled_tokens.max()) if num_reqs else 0
    # Every request decodes the same number of tokens and no row is a prefill.
    uniform = max_query_len if num_reqs > 0 and num_tokens == max_query_len * num_reqs else None
    return {
        "num_reqs": num_reqs,
        "num_tokens": num_tokens,
        "uniform_token_count": uniform,
        "num_active_loras": NO_LORA,
        "max_query_len": max_query_len or None,
        "num_ubatches": 1,
    }


def _eager_descriptor(batch: dict) -> BatchExecutionDescriptor:
    return BatchExecutionDescriptor(NONE, batch["num_tokens"], batch["num_reqs"], None, None, NO_LORA, 1)


@pytest.mark.parametrize("scheduled", SCHEDULED_TOKENS.values(), ids=SCHEDULED_TOKENS.keys())
def test_resident_batch_dispatches_through_the_base_class(scheduled: torch.Tensor) -> None:
    code = _graph_code()
    manager = code.ManagerUnderTest()
    manager._offload_variants = [code._OffloadDecodeDescriptor(FULL, 8, 8, 1, 1)]
    batch = _batch(scheduled)
    descriptor = manager.dispatch(**batch)
    assert manager.calls == [batch]
    assert descriptor == _BaseManager().dispatch(**batch)


@pytest.mark.parametrize(
    "scheduled", [SCHEDULED_TOKENS["decode_8"], SCHEDULED_TOKENS["verify_8"]], ids=["decode", "verify"]
)
def test_uniform_decode_batch_with_pages_off_the_device_replays_the_row_fetch_graph(scheduled: torch.Tensor) -> None:
    code = _graph_code()
    manager = code.ManagerUnderTest()
    manager.force_eager_target = True
    batch = _batch(scheduled)
    resident = _BaseManager().dispatch(**batch)
    variant = code._OffloadDecodeDescriptor(**vars(resident))
    manager.graphs[variant] = "row fetch graph"
    manager._offload_variants = [variant]
    descriptor = manager.dispatch(**batch)
    assert type(descriptor) is code._OffloadDecodeDescriptor
    assert manager.graphs[descriptor] == "row fetch graph"
    # The graph of the resident batch is not taken: it would skip the row fetch.
    assert manager.calls == [
        {**batch, "uniform_token_count": None, "max_query_len": None},
        batch,
    ]
    assert code.logger.messages == []


# Batches with pages off the device that keep the eager step.
# case: (scheduled tokens, active LoRAs, padded token count, (tokens, uniform tokens) of captured graphs)
EAGER_CASES = {
    "mixed_batch": ("mixed", NO_LORA, 1, ((8, 1),)),
    "lora_request": ("decode_8", ONE_LORA, 1, ((8, 1),)),
    "padding_needed": ("decode_8", NO_LORA, 16, ((16, 1),)),
    "graph_not_captured": ("decode_8", NO_LORA, 1, ((8, 2),)),
}


@pytest.mark.parametrize("case", EAGER_CASES)
def test_batch_without_row_fetch_graph_keeps_the_eager_step(case: str) -> None:
    name, num_active_loras, padded_tokens, captured = EAGER_CASES[case]
    code = _graph_code()
    manager = code.ManagerUnderTest()
    manager.force_eager_target = True
    manager.padded_tokens[1] = padded_tokens
    manager._offload_variants = [code._OffloadDecodeDescriptor(FULL, size, 8, uniform, 1) for size, uniform in captured]
    manager.graphs.update({variant: "row fetch graph" for variant in manager._offload_variants})
    batch = {**_batch(SCHEDULED_TOKENS[name]), "num_active_loras": num_active_loras}
    descriptor = manager.dispatch(**batch)
    assert descriptor == BatchExecutionDescriptor(
        NONE, batch["num_tokens"], batch["num_reqs"], None, None, num_active_loras, 1
    )
    uniform = batch["uniform_token_count"]
    # One base call makes the eager descriptor; a uniform decode batch without LoRA asks for the
    # graph with a second one.
    asks_for_graph = uniform is not None and not num_active_loras and bool(captured)
    assert len(manager.calls) == 2 if asks_for_graph else 1
    assert code.logger.of_level("warning_once") == (
        [
            "[hisparse] no row-fetch decode graph covers a batch with pages off the "
            f"device (num_reqs={batch['num_reqs']}, num_tokens={batch['num_tokens']}, "
            f"uniform_token_count={uniform}); it runs eagerly."
        ]
        if asks_for_graph
        else []
    )


def _descriptor_tables() -> dict[str, dict[str, list[BatchExecutionDescriptor]]]:
    decode = BatchExecutionDescriptor(FULL, 16, 16, 1, 1)
    verify = BatchExecutionDescriptor(FULL, 16, 8, 2, 2)
    lora = BatchExecutionDescriptor(FULL, 16, 16, 1, 1, num_active_loras=ONE_LORA)
    variable = BatchExecutionDescriptor(FULL, 16, 16, None, 4)
    piecewise = BatchExecutionDescriptor(PIECEWISE, 16, None)
    return {
        "no_graphs": {},
        "no_full_graph": {PIECEWISE: [piecewise]},
        "one_full_graph": {FULL: [decode]},
        "mixed": {PIECEWISE: [piecewise], FULL: [decode, verify, lora, variable]},
    }


@pytest.mark.parametrize("tables", _descriptor_tables().values(), ids=_descriptor_tables().keys())
def test_offload_variants_copy_the_uniform_decode_graphs_without_lora(tables: dict) -> None:
    code = _graph_code()
    variants = code._offload_variants(tables)
    expected = [
        desc for desc in tables.get(FULL, []) if desc.uniform_token_count is not None and not desc.num_active_loras
    ]
    # Same batch as the resident graph, but a different key of the graph table.
    assert [BatchExecutionDescriptor(**vars(variant)) for variant in variants] == expected
    assert all(type(variant) is code._OffloadDecodeDescriptor for variant in variants)
    assert all(variant not in tables.get(FULL, []) for variant in variants)


@pytest.mark.parametrize(
    ("desc", "num_tokens", "captured", "expected"),
    [
        (BatchExecutionDescriptor(FULL, 8, 8, 1, 1), 8, False, False),  # nothing captured
        (BatchExecutionDescriptor(FULL, 8, 8, 1, 1), 8, True, True),  # uniform decode
        (BatchExecutionDescriptor(FULL, 16, 8, 1, 1), 8, True, False),  # padded batch
        (BatchExecutionDescriptor(FULL, 16, 8, 2, 2), 16, True, True),  # verify batch
        (BatchExecutionDescriptor(FULL, 8, 8, None, 3), 8, True, False),  # tokens differ per request
        (BatchExecutionDescriptor(NONE, 8, 8), 8, True, False),  # eager step
        (BatchExecutionDescriptor(PIECEWISE, 8, None), 8, True, False),  # piecewise step
    ],
)
def test_offload_graph_desc(desc: BatchExecutionDescriptor, num_tokens: int, captured: bool, expected: bool) -> None:
    code = _graph_code()
    variant = code._OffloadDecodeDescriptor(**vars(desc))
    graphs = {variant: "row fetch graph"} if captured else {}
    chosen = code._offload_graph_desc(graphs, desc, num_tokens)
    assert (chosen is not None) is expected
    if expected:
        assert graphs[chosen] == "row fetch graph"


def _capture_setup(monkeypatch: pytest.MonkeyPatch, supported: bool = True) -> tuple:
    """A manager with the graphs of the resident batches, and the mode predicate stubbed."""
    code = _graph_code()
    stub = ModuleType(HISPARSE_SFA_MODULE)
    stub.supports_hisparse_resident_decode_graph = lambda vllm_config: supported
    monkeypatch.setitem(sys.modules, HISPARSE_SFA_MODULE, stub)
    manager = code.ManagerUnderTest()
    manager._capture_descs = {
        PIECEWISE: [BatchExecutionDescriptor(PIECEWISE, 16, None)],
        FULL: [
            BatchExecutionDescriptor(FULL, 16, 16, 1, 1),
            BatchExecutionDescriptor(FULL, 16, 16, 1, 1, num_active_loras=ONE_LORA),
        ],
    }
    return code, manager


def _descriptor_copies(manager: _BaseManager) -> dict[str, list[BatchExecutionDescriptor]]:
    return {mode: list(descs) for mode, descs in manager._capture_descs.items()}


def _mark(code: SimpleNamespace) -> Callable[[], object]:
    return lambda: code._EXTRA_CTX.hisparse_offload_graph


def test_capture_skips_the_row_fetch_graphs_when_the_mode_is_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    code, manager = _capture_setup(monkeypatch, supported=False)
    base = _descriptor_copies(manager)
    manager._capture_offload_graphs(_Model(_mark(code)), _Metadata(), None)
    assert manager._offload_variants == []
    assert manager._capture_descs == base
    assert code.logger.messages == []


def test_capture_adds_the_row_fetch_graphs_after_the_resident_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    code, manager = _capture_setup(monkeypatch)
    base = _descriptor_copies(manager)
    model = _Model(_mark(code))
    during: list[dict] = []

    def capture_graphs(wrapped: Any) -> None:
        during.append(_descriptor_copies(manager))
        assert wrapped.forward() == "output"

    manager._capture_offload_graphs(model, _Metadata(), capture_graphs)
    decode, lora = base[FULL]
    variant = code._OffloadDecodeDescriptor(**vars(decode))
    # Only the row-fetch graphs are captured, with the mark set for the model forward.
    assert during == [{FULL: [variant]}]
    assert len(model.forwards) == 1
    assert isinstance(model.forwards[0], code.RowFetchCaptureLedger)
    assert model.forwards[0].runtimes == []
    # The mark of the forward context ends with the capture.
    assert code._EXTRA_CTX.hisparse_offload_graph is None
    assert manager._capture_descs == {**base, FULL: [decode, lora, variant]}
    assert manager._offload_variants == [variant]
    assert code.logger.of_level("info") == [
        "[hisparse] Capturing 1 row-fetch decode graphs for batches with pages off the device."
    ]


def test_capture_failure_drops_the_row_fetch_graphs_and_runs_eagerly(monkeypatch: pytest.MonkeyPatch) -> None:
    code, manager = _capture_setup(monkeypatch)
    base = _descriptor_copies(manager)
    decode = base[FULL][0]
    variant = code._OffloadDecodeDescriptor(**vars(decode))
    manager.graphs.update({decode: "resident graph", variant: "row fetch graph"})

    def capture_graphs(wrapped: Any) -> None:
        raise RuntimeError("capture failed")

    manager._capture_offload_graphs(_Model(_mark(code)), _Metadata(), capture_graphs)
    assert manager.graphs == {decode: "resident graph"}
    assert manager._offload_variants == []
    assert manager._capture_descs == base
    assert code.torch.npu.synchronizations == 1
    assert code.logger.of_level("exception") == [CAPTURE_FAILED]


def test_failure_while_a_stream_is_capturing_is_not_hidden(monkeypatch: pytest.MonkeyPatch) -> None:
    code, manager = _capture_setup(monkeypatch)

    def capture_graphs(wrapped: Any) -> None:
        code.torch.npu.capturing = True
        raise RuntimeError("capture failed")

    # The bare raise of the handler passes the capture error on to the caller.
    with pytest.raises(RuntimeError, match="capture failed"):
        manager._capture_offload_graphs(_Model(_mark(code)), _Metadata(), capture_graphs)
    assert manager._offload_variants == []
    assert code.torch.npu.synchronizations == 0


@pytest.mark.parametrize("marked", [False, True])
def test_wrapper_marks_only_the_row_fetch_capture(marked: bool) -> None:
    code = _graph_code()
    model = _Model(_mark(code))
    metadata = _Metadata()
    ledger = code.RowFetchCaptureLedger() if marked else None
    code.ModelWithContext(model, device_metadata=metadata, hisparse_offload_graph=ledger).forward("input")
    # Without the mark the model reads the unset value of the forward context.
    assert model.forwards == [ledger]
    assert metadata.calls == ["begin_forward", "finish"]
    assert code._EXTRA_CTX.hisparse_offload_graph is None


def test_wrapper_resets_the_mark_when_the_model_raises() -> None:
    code = _graph_code()
    ledger = code.RowFetchCaptureLedger()
    model = _Model(_mark(code), fail=True)
    metadata = _Metadata()
    with pytest.raises(LookupError, match="forward failed"):
        code.ModelWithContext(model, device_metadata=metadata, hisparse_offload_graph=ledger).forward("input")
    assert model.forwards == [ledger]
    assert code._EXTRA_CTX.hisparse_offload_graph is None
    assert metadata.calls == ["begin_forward", "finish"]


def _branch_g3p_takes_resident_decode(draft_layer: bool, draft_capture: bool, hisparse_for_capture: bool) -> bool:
    """The decision of branch g3p, verbatim: "draft_capture if cache.draft_layer else metadata.hisparse_for_capture"."""
    return draft_capture if draft_layer else hisparse_for_capture


@pytest.mark.parametrize("marked", [None, False, True])
@pytest.mark.parametrize(
    ("draft_layer", "draft_capture", "hisparse_for_capture"), list(itertools.product([False, True], repeat=3))
)
def test_resident_decode_decision(
    marked: bool | None, draft_layer: bool, draft_capture: bool, hisparse_for_capture: bool
) -> None:
    takes = _layer_code(marked)["_resident_decode_capture_allowed"](draft_layer, draft_capture, hisparse_for_capture)
    expected = _branch_g3p_takes_resident_decode(draft_layer, draft_capture, hisparse_for_capture)
    if marked and not draft_layer:
        # The row-fetch capture of the target model has to keep fetching rows.
        expected = False
    assert takes is expected


def _handle(draft_layer: bool = False, prefetch: bool = True, group: list | None = None) -> SimpleNamespace:
    handle = SimpleNamespace(draft_layer=draft_layer, prefetch_decode_group=prefetch)
    if group is not None:
        handle.index_group_caches = group
    return handle


_TARGET_LEADER = _handle()
_DRAFT_LEADER = _handle(draft_layer=True)
# A layer of the index group, and whether its captured row fetch matches an eager step.
ROW_FETCH_CASES = {
    "single_layer": (_handle(), True),
    "layer_of_a_target_group": (_handle(group=[_TARGET_LEADER, _handle()]), True),
    "layer_of_a_draft_group": (_handle(draft_layer=True, group=[_DRAFT_LEADER, _handle(draft_layer=True)]), True),
    "draft_layer_in_a_target_group": (
        _handle(draft_layer=True, group=[_TARGET_LEADER, _handle(draft_layer=True)]),
        False,
    ),
    "target_layer_in_a_draft_group": (_handle(group=[_DRAFT_LEADER, _handle()]), False),
    "prefill_batch": (_handle(prefetch=False), False),
}


@pytest.mark.parametrize("case", ROW_FETCH_CASES)
def test_row_fetch_graph_matches_eager(case: str) -> None:
    cache, expected = ROW_FETCH_CASES[case]
    assert _layer_code(marked=True)["_row_fetch_graph_matches_eager"](cache) is expected


@pytest.mark.parametrize("marked", [None, False, True])
@pytest.mark.parametrize("case", ROW_FETCH_CASES)
def test_row_fetch_capture_stops_when_a_replay_would_differ(marked: bool | None, case: str) -> None:
    cache, expected = ROW_FETCH_CASES[case]
    layer = _layer_code(marked)
    if marked and not expected:
        with pytest.raises(RuntimeError, match="HiSparse row-fetch decode graph"):
            _layer_guard(layer, cache)
    else:
        _layer_guard(layer, cache)


class _Runtime:
    """A HiSparse runtime: the staged mark of a layer and the index group it belongs to."""

    def __init__(self, index_group: SimpleNamespace | None = None) -> None:
        # A layer that the leader of its group fetched rows for, and that did not run yet.
        self._swap_staged = True
        self.index_group = SimpleNamespace(followers=[]) if index_group is None else index_group


def _group(size: int) -> list[_Runtime]:
    """A leader and ``size`` - 1 followers of one index group, as CORE builds it.

    Every member holds the same index group, and its ``followers`` lists the
    followers (``vllm/v1/hisparse/runtime.py``: ``index_group.followers.append(self)``).
    """
    members = [_Runtime() for _ in range(max(size, 1))]
    for member in members[1:]:
        member.index_group = members[0].index_group
    members[0].index_group.followers = members[1:]
    return members[:size]


LAYER_COUNTS = [0, 1, 3, 8]
STAGED_MARK = "_swap_staged"


@pytest.mark.parametrize("count", LAYER_COUNTS)
def test_ledger_records_a_layer_once(count: int) -> None:
    code = _graph_code()
    ledger = code.RowFetchCaptureLedger()
    runtimes = [_Runtime() for _ in range(count)]
    assert ledger.runtimes == []
    for runtime in runtimes:
        ledger.record(runtime)
    for runtime in runtimes:
        ledger.record(runtime)
    # The order is kept, and a layer is not named twice.
    assert ledger.runtimes == runtimes


@pytest.mark.parametrize("count", LAYER_COUNTS)
def test_release_clears_the_staged_mark_of_each_recorded_layer(count: int) -> None:
    code = _graph_code()
    fetched, absent = _group(count), _Runtime()
    code._release_staged_rows(fetched)
    assert [getattr(runtime, STAGED_MARK) for runtime in fetched] == [False] * count
    # A layer that did not take part in the capture keeps its state.
    assert absent._swap_staged is True


@pytest.mark.parametrize(
    ("count", "layer"), [(1, "leader"), (3, "leader"), (8, "leader"), (2, "follower"), (3, "follower"), (8, "follower")]
)
def test_record_row_fetch_names_every_layer_of_the_index_group(count: int, layer: str) -> None:
    code = _graph_code()
    ledger = code.RowFetchCaptureLedger()
    layer_code = _layer_code(ledger)
    group = _group(count)
    cache = SimpleNamespace(runtime=group[0] if layer == "leader" else group[-1])
    layer_code["_record_row_fetch"](cache)
    # The leader fetches the rows of the whole group. A follower names itself and then every
    # follower of the group, which is the same set of layers without the leader.
    expected = group if layer == "leader" else [group[-1], *group[1:-1]]
    assert ledger.runtimes == expected
    layer_code["_record_row_fetch"](cache)
    assert ledger.runtimes == expected


def test_capture_failure_clears_the_mark_of_the_layers_that_fetched_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    code, manager = _capture_setup(monkeypatch)
    group = _group(4)

    class _FetchesThenFails(_Model):
        """A model whose leader fetched the rows of its group before the capture stopped."""

        def forward(self, *args: object, **kwargs: object) -> str:
            mark = self.mark()
            for runtime in group:
                mark.record(runtime)
            raise RuntimeError("capture failed")

    manager._capture_offload_graphs(_FetchesThenFails(_mark(code)), _Metadata(), lambda wrapped: wrapped.forward())
    assert [getattr(runtime, STAGED_MARK) for runtime in group] == [False] * 4
    assert manager._offload_variants == []
    assert code.logger.of_level("exception") == [CAPTURE_FAILED]


def _step_metadata_lookup(monkeypatch: pytest.MonkeyPatch) -> tuple[Callable[[object], object], type, type]:
    """``hisparse_step_metadata`` of ``model_runner.py``, with the two core connector classes stubbed."""
    hisparse_connector = ModuleType(STEP_METADATA_CONNECTORS[0])
    multi_connector = ModuleType(STEP_METADATA_CONNECTORS[1])

    class _HiSparseConnectorMetadata:
        def __init__(self, all_context_pages_resident: bool) -> None:
            self.all_context_pages_resident = all_context_pages_resident

    class _MultiKVConnectorMetadata:
        def __init__(self, metadata: tuple) -> None:
            self.metadata = metadata

    hisparse_connector.HiSparseConnectorMetadata = _HiSparseConnectorMetadata
    multi_connector.MultiKVConnectorMetadata = _MultiKVConnectorMetadata
    for name, module in zip(STEP_METADATA_CONNECTORS, (hisparse_connector, multi_connector)):
        monkeypatch.setitem(sys.modules, name, module)
    _, tree = _parse(MODEL_RUNNER_SOURCE)
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "hisparse_step_metadata"
    )
    namespace: dict[str, Any] = {"Any": Any}
    _run([function], namespace, str(MODEL_RUNNER_SOURCE))
    return namespace["hisparse_step_metadata"], _HiSparseConnectorMetadata, _MultiKVConnectorMetadata


def test_step_metadata_finds_the_connector_nested_in_a_decode_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    lookup, hisparse, multi = _step_metadata_lookup(monkeypatch)
    resident = hisparse(True)
    offloaded = hisparse(False)
    other_connector = object()

    # A Decode engine runs HiSparseConnector behind another connector.
    assert lookup(multi((other_connector, offloaded))) is offloaded
    assert lookup(multi((resident, other_connector))) is resident
    assert lookup(resident) is resident


@pytest.mark.parametrize("metadata", [None, object(), SimpleNamespace(metadata=())])
def test_step_metadata_is_none_without_a_hisparse_connector(monkeypatch: pytest.MonkeyPatch, metadata: object) -> None:
    lookup, hisparse, multi = _step_metadata_lookup(monkeypatch)

    assert lookup(metadata) is None
    assert lookup(multi((object(),))) is None


def test_record_row_fetch_without_a_capture_does_not_read_the_cache() -> None:
    """Outside a row-fetch capture nothing is recorded, and the cache is not read."""
    layer = _layer_code(None)

    class _Cache:
        @property
        def runtime(self) -> object:
            raise AssertionError("the cache was read outside a row-fetch capture")

    layer["_record_row_fetch"](_Cache())
