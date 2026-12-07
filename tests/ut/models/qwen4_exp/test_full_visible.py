# SPDX-License-Identifier: Apache-2.0
"""Execute host policy and production forward with only device boundaries mocked."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[4]
source = ROOT / "vllm_ascend/models/qwen4_exp/input_adapter.py"
policy = next(
    n
    for n in ast.parse(source.read_text()).body
    if isinstance(n, ast.FunctionDef) and n.name == "qsa_full_visible_prefill_eligible"
)
POLICY = {"torch": torch, "Any": object}
exec(compile(ast.Module(body=[policy], type_ignores=[]), str(source), "exec"), POLICY)


def _batch(length=2051, query=3):
    return SimpleNamespace(
        is_dummy=False,
        num_reqs=1,
        num_tokens=query,
        is_prefilling_np=np.array([True]),
        prefill_runs_as_decode_np=None,
        query_start_loc_np=np.array([0, query]),
        seq_lens_cpu_upper_bound=torch.tensor([length], dtype=torch.int32),
    )


def _config():
    return SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )


def _eligible(batch, config=None, **kwargs):
    return POLICY["qsa_full_visible_prefill_eligible"](
        batch,
        config or _config(),
        eager=kwargs.get("eager", True),
        for_capture=kwargs.get("for_capture", False),
        max_visible_length=kwargs.get("max_visible_length", 2051),
    )


def test_all_visible_lengths_and_first_overflow():
    for length in range(1, 2052):
        assert _eligible(_batch(length, min(length, 3)))
    assert not _eligible(_batch(2052))
    assert not _eligible(_batch(4096))


def test_cached_prefix_uses_total_history_and_cpu_upper_bound():
    batch = _batch(2052, 1)
    batch.seq_lens_np = np.array([1])  # A stale small mirror must not grant eligibility.
    assert not _eligible(batch)
    batch.seq_lens_cpu_upper_bound = None
    assert not _eligible(batch)


@pytest.mark.parametrize(
    "field,value",
    [
        ("is_dummy", True),
        ("is_cpp_profile", True),
        ("num_reqs", 0),
        ("num_tokens", 0),
        ("is_prefilling_np", None),
        ("is_prefilling_np", np.array([False])),
        ("prefill_runs_as_decode_np", np.array([True])),
        ("seq_lens_cpu_upper_bound", torch.tensor([0])),
        ("seq_lens_cpu_upper_bound", torch.empty(0, dtype=torch.int32)),
        ("seq_lens_cpu_upper_bound", torch.empty(1, device="meta")),
    ],
)
def test_unknown_or_excluded_batch_falls_back(field, value):
    batch = _batch()
    setattr(batch, field, value)
    assert not _eligible(batch)


def test_mixed_long_request_and_graph_modes_fall_back():
    batch = _batch()
    batch.num_reqs = 2
    batch.num_tokens = 4
    batch.query_start_loc_np = np.array([0, 3, 4])
    batch.is_prefilling_np = np.array([True, False])
    batch.seq_lens_cpu_upper_bound = torch.tensor([3, 4])
    assert not _eligible(batch)
    batch.is_prefilling_np[:] = True
    assert _eligible(batch)
    batch.seq_lens_cpu_upper_bound[1] = 2052
    assert not _eligible(batch)
    assert not _eligible(_batch(), eager=False)
    assert not _eligible(_batch(), for_capture=True)


def test_spec_and_parallel_configs_fall_back():
    config = _config()
    config.speculative_config = object()
    assert not _eligible(_batch(), config)
    for name in ("prefill_context_parallel_size", "decode_context_parallel_size"):
        config = _config()
        setattr(config.parallel_config, name, 2)
        assert not _eligible(_batch(), config)


def _indexer_forward(generator):
    source = ROOT / "vllm_ascend/models/qwen4_exp/qsa.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendQSAIndexer")
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"]
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[]
    )
    namespace = {"Base": torch.nn.Module, "torch": torch, "pack_qsa_group_indices_npu": generator}
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace["AscendQSAIndexer"]()


def test_forward_preserves_projection_updates_buffer_and_reentry():
    events = []
    output = torch.full((3, 2051), 17, dtype=torch.int32)
    generator = Mock(side_effect=lambda *args: events.append("generate") or args[-1])
    layer = _indexer_forward(generator)
    metadata = SimpleNamespace(
        num_actual_tokens=3,
        logical_positions=torch.arange(2048, 2051),
        seq_lens=torch.tensor([2051]),
        token_to_req=torch.zeros(3, dtype=torch.int32),
    )
    layer._metadata = Mock(return_value=(metadata, metadata))
    query, keys = torch.zeros((3, 4, 128)), torch.ones((3, 1, 128))
    layer.project_qk = Mock(side_effect=lambda *args: events.append("project") or (query, keys))
    cache = torch.zeros_like(keys)
    layer._update_and_compress = Mock(side_effect=lambda k, *args: (events.append("update"), cache.copy_(k)))
    layer._select = Mock(side_effect=lambda *args: events.append("select") or output)
    layer.skip_topk = False
    layer.token_topk, layer.compress_ratio = 2048, 4
    layer.qsa_full_visible_prefill = True
    hidden, positions = torch.zeros((3, 8)), torch.arange(3)
    result, prepared = layer(hidden, positions, output, attn=object())
    assert result is output and prepared is None
    assert events == ["project", "update", "generate"]
    torch.testing.assert_close(cache, keys)
    layer._select.assert_not_called()

    # A later long/decode step must still use the native selector with updated K.
    layer.qsa_full_visible_prefill = False
    keys.add_(1)
    layer(hidden, positions, output, attn=object())
    assert events[-3:] == ["project", "update", "select"]
    torch.testing.assert_close(cache, keys)
    generator.assert_called_once()
    layer._select.assert_called_once_with(query, metadata, output)

    # Existing shared-buffer reuse still updates K and wins over the new path.
    layer.qsa_full_visible_prefill = True
    layer.skip_topk = True
    assert layer(hidden, positions, output, attn=object())[0] is output
    assert events[-2:] == ["project", "update"]
    generator.assert_called_once()


def test_no_metadata_preserves_baseline():
    generator = Mock()
    layer = _indexer_forward(generator)
    layer._metadata = Mock(return_value=None)
    layer.skip_topk = False
    out = torch.zeros((2, 2051), dtype=torch.int32)
    layer(torch.zeros((2, 8)), torch.arange(2), out, attn=object())
    assert torch.all(out == -1)
    generator.assert_not_called()


@pytest.mark.parametrize(
    "mode,capture,expected", [(0, False, True), (0, True, False), (1, False, False), (2, False, False)]
)
@pytest.mark.parametrize("keyword_args", [True, False])
def test_model_state_passes_current_step_eligibility(monkeypatch, mode, capture, expected, keyword_args):
    import sys
    from contextlib import nullcontext
    from types import ModuleType

    source = ROOT / "vllm_ascend/models/qwen4_exp/model_state.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendQwen4ExpModelState")
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "prepare_attn"]
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]

    class Base:
        def prepare_attn(self, *args, **kwargs):
            return {"built": True}

    scope = ModuleType("qsa_policy_test.qsa")
    scope.qsa_metadata_build_scope = lambda **kwargs: nullcontext()
    monkeypatch.setitem(sys.modules, "qsa_policy_test.qsa", scope)
    namespace = {
        "__package__": "qsa_policy_test",
        "Base": Base,
        "Any": object,
        "CUDAGraphMode": SimpleNamespace(NONE=0, FULL=1),
        "qsa_full_visible_prefill_eligible": POLICY["qsa_full_visible_prefill_eligible"],
    }
    module = ast.Module(body=[cls], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    state = namespace["AscendQwen4ExpModelState"]()
    state.vllm_config = _config()
    state.qsa_prepared_input_adapter = Mock(full_visible_limit=2051)
    if keyword_args:
        result = state.prepare_attn(input_batch=_batch(), cudagraph_mode=mode, for_capture=capture)
    else:
        result = state.prepare_attn(_batch(), mode, None, None, None, None, capture)
    state.qsa_prepared_input_adapter.prepare_attention_metadata.assert_called_once_with(
        result, full_graph=mode == 1, full_visible_prefill=expected
    )


@pytest.mark.parametrize("pcp_active,query_rows", [(True, 3), (False, 2)])
def test_unknown_query_layout_keeps_native_selector(pcp_active, query_rows):
    generator = Mock()
    layer = _indexer_forward(generator)
    metadata = SimpleNamespace(num_actual_tokens=3, pcp_context=object() if pcp_active else None)
    layer._metadata = Mock(return_value=(metadata, metadata))
    layer.skip_topk = False
    layer.qsa_full_visible_prefill = True
    query = torch.zeros((query_rows, 4, 128))
    layer.project_qk = Mock(return_value=(query, torch.zeros((query_rows, 1, 128))))
    layer._update_and_compress = Mock()
    out = torch.zeros((3, 2051), dtype=torch.int32)
    layer._select = Mock(return_value=out)
    assert layer(torch.zeros((3, 8)), torch.arange(3), out, attn=object())[0] is out
    generator.assert_not_called()
    layer._select.assert_called_once()
    selected_query, selected_metadata, selected_out = layer._select.call_args.args
    torch.testing.assert_close(selected_query, query)
    assert selected_metadata is metadata and selected_out is out
    layer._update_and_compress.assert_called_once()


@pytest.mark.parametrize("budget,ratio", [(512, 4), (1024, 4), (2048, 4), (4096, 4), (1024, 2), (2048, 8), (12, 3)])
def test_configured_budget_and_ratio_determine_boundary(budget, ratio):
    limit = budget + ratio - 1
    assert limit == budget + ratio - 1
    assert (limit // ratio) == budget // ratio
    assert ((limit + 1) // ratio) > budget // ratio
    assert _eligible(_batch(limit), max_visible_length=limit)
    assert not _eligible(_batch(limit + 1), max_visible_length=limit)


@pytest.mark.parametrize("full_visible", [False, True])
@pytest.mark.parametrize("budget", [512, 1024, 2048, 4096])
def test_shared_packer_wrapper_preserves_compact_and_full_buffer_contract(full_visible, budget):
    source = ROOT / "vllm_ascend/ops/triton/qwen4_exp/qsa.py"
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack_qsa_group_indices_npu")
    kernel, launch = Mock(), Mock()
    kernel.__getitem__ = Mock(return_value=launch)
    namespace = {"torch": torch, "HAS_TRITON": True, "_pack_qsa_group_indices_kernel": kernel}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)

    class Tensor:
        device = SimpleNamespace(type="npu")
        ndim = 1

        def __init__(self, shape):
            self.shape = shape

        def numel(self):
            return self.shape[0]

        def stride(self, dim):
            return self.shape[1] if dim == 0 and len(self.shape) == 2 else 1

    positions, mapping, lengths = Tensor((3,)), Tensor((3,)), Tensor((1,))
    width = (budget if full_visible else budget // 4) + 3
    output = Tensor((3, width))
    groups = None if full_visible else Tensor((3, budget // 4))
    assert namespace["pack_qsa_group_indices_npu"](groups, positions, lengths, mapping, 4, budget, output) is output
    launch.assert_called_once()
    assert launch.call_args.kwargs["FULL_VISIBLE"] == full_visible
    assert launch.call_args.kwargs["OUTPUT_WIDTH"] == width
    assert launch.call_args.args[0] is (output if full_visible else groups)
    # Full mode must never read the aliased output as selected group input.
    if full_visible:
        assert launch.call_args.args[5:7] == (0, 0)
