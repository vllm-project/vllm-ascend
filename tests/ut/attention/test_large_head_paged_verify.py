# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU checks for the large-head paged-verify backend.

The metadata builder and attention implementation are extracted from their
source file so the checks run without importing the vLLM / torch_npu stack.
``torch`` (CPU) is the only runtime dependency.
"""

from __future__ import annotations

import ast
import sys
import textwrap
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/attention_large_head.py"
UTILS_SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/utils.py"
FA4_SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/flash_attention_v4.py"
SELECTOR_SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/backend_selector.py"

HELPERS = (
    "_pa_graph_tables",
    "_fa4_graph_tensors",
    "large_head_verify_graph_params",
    "large_head_decode_graph_params",
)
UTILS_HELPERS = (
    "expand_pa_per_token_rows",
    "derive_query_lengths",
    "uniform_query_len",
    "cumulative_q_lens",
    "max_query_len",
)
PROVIDERS = ("LargeHeadPAParamProvider",)
BUILDER_METHODS = (
    "_is_large_head",
    "_use_fa4",
    "_verify_len",
    "_large_head_eligible",
    "_attach_large_head_metadata",
    "_is_single_query_decode",
    "_full_fa4_eligible",
    "_fa4_geometry",
    "_attach_fa4_full",
    "_attach_fa4_eager",
)
IMPL_METHODS = (
    "_is_large_head_layer",
    "_strategy",
    "_eager_pa_tables",
    "_fa4_kv_caches",
    "_fa4_qo_views",
    "full_graph_fa4",
    "eager_fa4",
    "forward_paged_attention",
    "forward_fused_infer_attention",
)

PREFILL_NO_CACHE = object()


@dataclass(frozen=True, slots=True)
class _StubPAParamProvider:
    """Stand-in for attention_v1.PAParamProvider, which the backend subclasses."""

    layer_name: str | None = None


def _exec_nodes(nodes, scope):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), scope)


def _fa4_buffers(capture_size=2, max_qlen=1, block_table_width=4):
    """Stand-in for the capture-time FA4 buffers of one geometry."""
    return SimpleNamespace(
        cu_seqlens_q=torch.arange(
            0, (capture_size + 1) * max_qlen, max_qlen, dtype=torch.int32
        ),
        page_table=torch.zeros((capture_size, block_table_width), dtype=torch.int32),
        seqused_k=torch.zeros((capture_size,), dtype=torch.int32),
        max_seqlen_k=4096,
    )


def _load_scope():
    buffers = _fa4_buffers()
    scope = {
        "torch": torch,
        "dataclass": dataclass,
        "Any": Any,
        "cast": cast,
        "AscendLargeHeadMetadata": object,
        "AscendMetadata": object,
        "PAParamProvider": _StubPAParamProvider,
        "LARGE_HEAD_STRATEGY_PA": "pa",
        "LARGE_HEAD_STRATEGY_FA4": "fa4",
        "FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE": 512,
        "AscendAttentionState": SimpleNamespace(PrefillNoCache=PREFILL_NO_CACHE),
        "_EXTRA_CTX": SimpleNamespace(capturing=False),
        "_log_strategy": Mock(),
        "in_full_cudagraph_mode": Mock(return_value=False),
        "in_full_decode_only_cudagraph_mode": Mock(return_value=False),
        "expand_pa_per_token_rows": Mock(return_value=True),
        "get_fa4_graph_buffers": Mock(return_value=buffers),
        "lookup_fa4_graph_buffers": Mock(return_value=buffers),
        "update_fa4_graph_buffers": Mock(),
        "fa4_varlen_paged_attention": Mock(return_value="fa4-output"),
        "fa4_available": Mock(return_value=True),
    }

    tree = ast.parse(SOURCE.read_text())
    _exec_nodes(
        [
            node
            for node in tree.body
            if (isinstance(node, ast.FunctionDef) and node.name in HELPERS)
            or (isinstance(node, ast.ClassDef) and node.name in PROVIDERS)
        ],
        scope,
    )
    builder = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AscendLargeHeadAttentionMetadataBuilder"
    )
    _exec_nodes(
        [node for node in builder.body if isinstance(node, ast.FunctionDef) and node.name in BUILDER_METHODS],
        scope,
    )

    utils_tree = ast.parse(UTILS_SOURCE.read_text())
    _exec_nodes(
        [
            node
            for node in utils_tree.body
            if isinstance(node, ast.FunctionDef) and node.name in UTILS_HELPERS
        ],
        scope,
    )
    # Keep the real helper under a stable name; the builder checks substitute a
    # mock through the ``expand_pa_per_token_rows`` global the methods resolve.
    scope["real_expand_pa_per_token_rows"] = scope["expand_pa_per_token_rows"]
    scope["expand_pa_per_token_rows"] = Mock(return_value=True)
    return scope


@pytest.fixture()
def scope():
    return _load_scope()


@pytest.fixture()
def ascend_config(monkeypatch):
    package = types.ModuleType("vllm_ascend")
    package.__path__ = []
    config = types.ModuleType("vllm_ascend.ascend_config")
    monkeypatch.setitem(sys.modules, "vllm_ascend", package)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ascend_config", config)
    return config


def _metadata(**overrides):
    metadata = SimpleNamespace(
        causal=True,
        block_tables=torch.zeros((2, 4), dtype=torch.int32),
        attn_state="decode",
        num_prefills=0,
        num_decodes=2,
        actual_seq_lengths_q=[1, 2],
        seq_lens=torch.tensor([3, 4], dtype=torch.int32),
        seq_lens_cpu=None,
        seq_lens_gpu=None,
        seq_lens_list=[3, 4],
        large_head_strategy="",
        b1_pa_graph=False,
        pa_block_tables=None,
        pa_seq_lens=None,
        pa_rows_expanded=False,
        fa4_block_table=None,
        fa4_seqused_k=None,
        fa4_eager_seqused_k=None,
        fa4_cu_seqlens_q=None,
        fa4_max_qlen=1,
        fa4_max_seqlen_k=0,
        fa4_static_view=False,
    )
    for key, value in overrides.items():
        setattr(metadata, key, value)
    return metadata


def _builder(scope, *, head_size=512, num_speculative_tokens=1, use_fa4=False):
    builder = SimpleNamespace(
        kv_cache_spec=SimpleNamespace(head_size=head_size),
        model_config=SimpleNamespace(
            dtype=torch.float16,
            get_num_attention_heads=lambda parallel_config: 8,
            get_num_kv_heads=lambda parallel_config: 2,
        ),
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=num_speculative_tokens),
            parallel_config=object(),
            model_config=SimpleNamespace(max_model_len=4096),
        ),
        speculative_config=None,
    )
    builder._is_large_head = types.MethodType(scope["_is_large_head"], builder)
    builder._verify_len = types.MethodType(scope["_verify_len"], builder)
    builder._large_head_eligible = types.MethodType(scope["_large_head_eligible"], builder)
    builder._is_single_query_decode = types.MethodType(scope["_is_single_query_decode"], builder)
    builder._full_fa4_eligible = types.MethodType(scope["_full_fa4_eligible"], builder)
    builder._fa4_geometry = types.MethodType(scope["_fa4_geometry"], builder)
    builder._attach_fa4_full = types.MethodType(scope["_attach_fa4_full"], builder)
    builder._attach_fa4_eager = types.MethodType(scope["_attach_fa4_eager"], builder)
    builder._attach_large_head_metadata = types.MethodType(scope["_attach_large_head_metadata"], builder)
    builder._use_fa4 = Mock(return_value=use_fa4)
    return builder


def _load_impl(scope):
    tree = ast.parse(SOURCE.read_text())
    impl = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AscendLargeHeadAttentionBackendImpl"
    )
    methods = "\n".join(
        textwrap.indent(ast.unparse(node), "    ")
        for node in impl.body
        if isinstance(node, ast.FunctionDef) and node.name in IMPL_METHODS
    )
    source = (
        "class _Base:\n"
        "    def forward_paged_attention(self, *args, **kwargs):\n"
        "        return 'base-pa'\n"
        "    def forward_fused_infer_attention(self, *args, **kwargs):\n"
        "        return 'base-fia'\n"
        "\n"
        "class Impl(_Base):\n" + methods
    )
    exec(compile(source, str(SOURCE), "exec"), scope)
    return scope["Impl"]


def test_query_lengths_and_uniform_detection(scope):
    derive = scope["derive_query_lengths"]
    uniform = scope["uniform_query_len"]

    assert derive([1, 3, 3]) == [1, 2, 0]
    assert derive(None) == []
    assert uniform([1, 2, 3]) == 1
    assert uniform([3, 6]) == 3
    assert uniform([1, 4]) is None
    assert uniform(None) is None


def test_cumulative_and_max_query_len(scope):
    cu_seqlens = scope["cumulative_q_lens"]([1, 3], torch.device("cpu"))

    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens.tolist() == [0, 1, 3]
    assert scope["max_query_len"]([1, 3]) == 2
    assert scope["max_query_len"]([]) == 1


def test_verify_graph_params_pa_rebinds_the_expanded_view(scope):
    block_table = torch.zeros((3, 4), dtype=torch.int32)
    context_lens = torch.tensor([1, 2, 3], dtype=torch.int32)
    metadata = _metadata(
        large_head_strategy="pa",
        pa_block_tables=block_table,
        pa_seq_lens=context_lens,
    )

    params = scope["large_head_verify_graph_params"](metadata)

    assert params["block_table"] is block_table
    assert params["context_lens"] is context_lens


def test_verify_graph_params_fa4_has_no_task_to_rebind(scope):
    # FA4 captures refresh their per-token buffers in place and register no
    # graph task, so the graph update has nothing to rebind for those layers.
    metadata = _metadata(large_head_strategy="fa4")

    assert scope["large_head_verify_graph_params"](metadata) == {}


def test_decode_graph_params_pa_rebuilds_context_lens(scope):
    block_table = torch.zeros((4, 4), dtype=torch.int32)
    metadata = _metadata(
        large_head_strategy="pa",
        pa_block_tables=block_table,
        pa_seq_lens=torch.zeros(4, dtype=torch.int32),
    )

    params = scope["large_head_decode_graph_params"](metadata, [5, 6])

    assert params["block_table"] is block_table
    assert params["context_lens"].dtype == torch.int32
    assert params["context_lens"].tolist() == [5, 6]


def test_decode_graph_params_fa4_has_no_task_to_rebind(scope):
    metadata = _metadata(large_head_strategy="fa4")

    assert scope["large_head_decode_graph_params"](metadata, [7, 8]) == {}


def test_param_providers_resolve_the_layer_metadata(scope):
    block_table = torch.zeros((3, 4), dtype=torch.int32)
    context_lens = torch.tensor([1, 2, 3], dtype=torch.int32)
    pa_metadata = _metadata(
        large_head_strategy="pa",
        pa_block_tables=block_table,
        pa_seq_lens=context_lens,
    )
    pa_params = scope["LargeHeadPAParamProvider"]("layer").resolve({"layer": pa_metadata})
    assert pa_params["block_table"] is block_table
    assert pa_params["context_lens"] is context_lens


def test_pa_param_provider_expands_a_missing_view_at_replay(scope):
    metadata = _metadata(pa_block_tables=None, pa_seq_lens=None)

    def expand(md):
        md.pa_block_tables = torch.zeros((2, 4), dtype=torch.int32)
        md.pa_seq_lens = torch.tensor([3, 4], dtype=torch.int32)
        return True

    scope["expand_pa_per_token_rows"].side_effect = expand

    params = scope["LargeHeadPAParamProvider"]("layer").resolve({"layer": metadata})

    assert params["block_table"] is metadata.pa_block_tables
    assert params["context_lens"] is metadata.pa_seq_lens
    scope["expand_pa_per_token_rows"].assert_called_once_with(metadata)


def test_pa_param_provider_fails_when_the_view_cannot_be_expanded(scope):
    scope["expand_pa_per_token_rows"].return_value = False
    metadata = _metadata(pa_block_tables=None, pa_seq_lens=None)

    with pytest.raises(RuntimeError, match="could not be expanded"):
        scope["LargeHeadPAParamProvider"]("layer").resolve({"layer": metadata})


def test_is_large_head_only_matches_512(scope):
    is_large_head = scope["_is_large_head"]

    assert is_large_head(_builder(scope, head_size=512)) is True
    assert is_large_head(_builder(scope, head_size=256)) is False
    assert is_large_head(SimpleNamespace(kv_cache_spec=SimpleNamespace())) is False


def test_verify_len_reads_the_speculative_config(scope):
    verify_len = scope["_verify_len"]

    assert verify_len(_builder(scope, num_speculative_tokens=2)) == 3
    no_spec = SimpleNamespace(
        speculative_config=None,
        vllm_config=SimpleNamespace(speculative_config=None),
    )
    assert verify_len(no_spec) is None
    explicit = SimpleNamespace(
        speculative_config=SimpleNamespace(num_speculative_tokens=0),
        vllm_config=SimpleNamespace(speculative_config=None),
    )
    assert verify_len(explicit) == 1


def test_large_head_eligibility_requires_uniform_decode_or_verify_width(scope):
    builder = _builder(scope, num_speculative_tokens=1)  # verify width 2
    eligible = scope["_large_head_eligible"]

    assert eligible(builder, _metadata(actual_seq_lengths_q=[1, 2])) is True
    assert eligible(builder, _metadata(actual_seq_lengths_q=[2, 4])) is True
    assert eligible(builder, _metadata(actual_seq_lengths_q=[3, 6])) is False
    assert eligible(builder, _metadata(actual_seq_lengths_q=[1, 3])) is False
    assert eligible(builder, _metadata(causal=False)) is False
    assert eligible(builder, _metadata(block_tables=None)) is False
    assert eligible(builder, _metadata(attn_state=PREFILL_NO_CACHE)) is False
    assert eligible(builder, _metadata(num_prefills=1)) is False
    assert eligible(builder, _metadata(num_decodes=0)) is False

    no_spec = _builder(scope, num_speculative_tokens=None)
    no_spec.vllm_config.speculative_config = None
    assert eligible(no_spec, _metadata(actual_seq_lengths_q=[1, 2])) is True
    assert eligible(no_spec, _metadata(actual_seq_lengths_q=[2, 4])) is False


def _set_backend(config, backend):
    config.get_ascend_config = lambda: SimpleNamespace(large_head_paged_verify_config=SimpleNamespace(backend=backend))


def test_use_fa4_pa_backend_never_asks_availability(scope, ascend_config):
    _set_backend(ascend_config, "pa")
    availability = scope["fa4_available"]

    assert scope["_use_fa4"](_builder(scope)) is False
    availability.assert_not_called()


def test_use_fa4_explicit_backend_requires_the_package(scope, ascend_config):
    _set_backend(ascend_config, "fa4")
    scope["fa4_available"].return_value = False

    with pytest.raises(RuntimeError, match="not importable"):
        scope["_use_fa4"](_builder(scope))


def test_use_fa4_auto_follows_availability(scope, ascend_config):
    _set_backend(ascend_config, "auto")
    availability = scope["fa4_available"]

    availability.return_value = False
    assert scope["_use_fa4"](_builder(scope)) is False

    availability.return_value = True
    assert scope["_use_fa4"](_builder(scope)) is True


def test_attach_skips_non_large_head_layers(scope):
    metadata = _metadata()

    scope["_attach_large_head_metadata"](_builder(scope, head_size=256), metadata, for_capture=False)

    assert metadata.large_head_strategy == ""


def test_attach_full_verify_routes_to_fa4(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    update = scope["update_fa4_graph_buffers"]
    get_buffers = scope["get_fa4_graph_buffers"]
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(actual_seq_lengths_q=[2, 4], seq_lens_list=[3, 4])

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=True)

    assert metadata.large_head_strategy == "fa4"
    assert metadata.b1_pa_graph is False
    assert metadata.fa4_max_qlen == 1
    assert metadata.fa4_max_seqlen_k == 4096
    assert metadata.fa4_block_table is get_buffers.return_value.page_table
    assert metadata.fa4_seqused_k is get_buffers.return_value.seqused_k
    assert metadata.fa4_cu_seqlens_q is get_buffers.return_value.cu_seqlens_q
    assert metadata.fa4_static_view is True
    update.assert_called_once()
    get_buffers.assert_called_once_with(
        device=metadata.block_tables.device,
        capture_size=4,
        max_qlen=1,
        num_heads=8,
        num_kv_heads=2,
        head_dim=512,
        block_table_width=4,
        dtype=torch.float16,
        max_seqlen_k=4096,
    )


def test_attach_full_fa4_refreshes_the_per_token_view(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    update = scope["update_fa4_graph_buffers"]
    builder = _builder(scope, use_fa4=True)
    block_tables = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    metadata = _metadata(
        actual_seq_lengths_q=[2, 4],
        block_tables=block_tables,
        seq_lens_list=[3, 4],
        seq_lens=torch.tensor([3, 4], dtype=torch.int32),
    )
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=True)

    buffers, page_table, seqused_k = update.call_args.args
    assert page_table.tolist() == [[1, 2], [1, 2], [3, 4], [3, 4]]
    # The per-token context lengths are the request prefix plus the causal
    # position of the token inside the verify block.
    assert seqused_k.tolist() == [2, 3, 3, 4]
    assert seqused_k.dtype == torch.int32
    assert buffers is scope["get_fa4_graph_buffers"].return_value


def test_attach_full_capture_binds_fa4_for_single_query_buckets(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    get_buffers = scope["get_fa4_graph_buffers"]
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(
        actual_seq_lengths_q=[1, 2, 3, 4],
        block_tables=torch.zeros((4, 4), dtype=torch.int32),
        seq_lens_list=[1, 1, 1, 1],
        seq_lens=torch.tensor([1, 1, 1, 1], dtype=torch.int32),
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=True)

    assert metadata.large_head_strategy == "fa4"
    assert metadata.b1_pa_graph is False
    get_buffers.assert_called_once()
    assert get_buffers.call_args.kwargs["capture_size"] == 4
    buffers, page_table, seqused_k = scope["update_fa4_graph_buffers"].call_args.args
    assert buffers is get_buffers.return_value
    assert page_table.tolist() == [[0, 0, 0, 0]] * 4
    assert seqused_k.tolist() == [1, 1, 1, 1]


def test_attach_full_capture_binds_fa4_for_multi_query_bucket(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    get_buffers = scope["get_fa4_graph_buffers"]
    builder = _builder(scope, use_fa4=True)
    block_tables = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=torch.int32)
    metadata = _metadata(
        actual_seq_lengths_q=[2, 4, 6, 8],
        block_tables=block_tables,
        seq_lens_list=[2, 2, 2, 2],
        seq_lens=torch.tensor([2, 2, 2, 2], dtype=torch.int32),
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=True)

    assert metadata.large_head_strategy == "fa4"
    get_buffers.assert_called_once()
    assert get_buffers.call_args.kwargs["capture_size"] == 8
    _, page_table, seqused_k = scope["update_fa4_graph_buffers"].call_args.args
    assert page_table.tolist() == [[1, 2], [1, 2], [3, 4], [3, 4], [5, 6], [5, 6], [7, 8], [7, 8]]
    assert seqused_k.tolist() == [1, 2, 1, 2, 1, 2, 1, 2]


def test_attach_full_replay_verify_refreshes_fa4_buffers(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    lookup = scope["lookup_fa4_graph_buffers"]
    builder = _builder(scope, num_speculative_tokens=3, use_fa4=True)
    metadata = _metadata(
        actual_seq_lengths_q=[4, 8, 12, 16],
        block_tables=torch.tensor([[1], [2], [3], [4]], dtype=torch.int32),
        seq_lens_list=[7, 7, 7, 7],
        seq_lens=torch.tensor([7, 7, 7, 7], dtype=torch.int32),
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "fa4"
    lookup.assert_called_once()
    assert lookup.call_args.kwargs["capture_size"] == 16
    buffers, _, seqused_k = scope["update_fa4_graph_buffers"].call_args.args
    assert buffers is lookup.return_value
    assert seqused_k.tolist() == [4, 5, 6, 7] * 4
    scope["get_fa4_graph_buffers"].assert_not_called()


def test_attach_full_replay_rejects_context_longer_than_the_frozen_bound(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    scope["lookup_fa4_graph_buffers"].return_value.max_seqlen_k = 6
    builder = _builder(scope, num_speculative_tokens=3, use_fa4=True)
    metadata = _metadata(
        actual_seq_lengths_q=[4, 8],
        block_tables=torch.tensor([[1], [2]], dtype=torch.int32),
        seq_lens_list=[9, 1],
        seq_lens=torch.tensor([9, 1], dtype=torch.int32),
    )

    # The captured launch froze max_seqlen_k=6 and cannot be widened at replay
    # time, so a longer step has to fail instead of planning for 6 positions.
    with pytest.raises(RuntimeError, match="max_seqlen_k=6"):
        scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)
    scope["update_fa4_graph_buffers"].assert_not_called()


def test_attach_full_replay_single_token_prefill_uses_fa4(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    lookup = scope["lookup_fa4_graph_buffers"]
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(
        actual_seq_lengths_q=[1, 2, 3, 4],
        block_tables=torch.zeros((4, 4), dtype=torch.int32),
        seq_lens=torch.tensor([3, 4, 0, 0], dtype=torch.int32),
        seq_lens_list=[3, 4, 0, 0],
        num_prefills=4,
        num_decodes=0,
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "fa4"
    lookup.assert_called_once()
    assert lookup.call_args.kwargs["capture_size"] == 4
    _, _, seqused_k = scope["update_fa4_graph_buffers"].call_args.args
    # Padding rows carry a zero context length; they are clamped without
    # touching the per-request metadata tensor.
    assert seqused_k.tolist() == [3, 4, 1, 1]
    assert metadata.seq_lens.tolist() == [3, 4, 0, 0]


def test_attach_full_replay_prefill_miss_runs_eager_fa4(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    lookup = scope["lookup_fa4_graph_buffers"]
    lookup.return_value = None
    builder = _builder(scope, use_fa4=True)
    block_tables = torch.zeros((2, 4), dtype=torch.int32)
    metadata = _metadata(
        actual_seq_lengths_q=[10, 16],
        block_tables=block_tables,
        seq_lens_list=[10, 0],
        seq_lens=torch.tensor([10, 0], dtype=torch.int32),
        num_prefills=1,
        num_decodes=0,
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    # No capture bucket matches this row count, so the eager step binds its own
    # per-request tensors instead of falling back to PA.
    assert metadata.large_head_strategy == "fa4"
    assert metadata.b1_pa_graph is False
    assert metadata.fa4_static_view is False
    assert metadata.fa4_seqused_k is None
    assert metadata.fa4_block_table.tolist() == block_tables.tolist()
    assert metadata.fa4_cu_seqlens_q.tolist() == [0, 10, 16]
    assert metadata.fa4_max_qlen == 10
    assert metadata.fa4_max_seqlen_k == 10
    lookup.assert_called_once()
    assert lookup.call_args.kwargs["capture_size"] == 16
    scope["get_fa4_graph_buffers"].assert_not_called()
    scope["update_fa4_graph_buffers"].assert_not_called()


def test_attach_full_eager_prefill_over_bucket_uses_fa4(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    lookup = scope["lookup_fa4_graph_buffers"]
    lookup.return_value = None
    builder = _builder(scope, num_speculative_tokens=3, use_fa4=True)
    block_tables = torch.tensor([[1, 2]], dtype=torch.int32)
    metadata = _metadata(
        actual_seq_lengths_q=[58],
        block_tables=block_tables,
        seq_lens_list=[59],
        seq_lens=torch.tensor([59], dtype=torch.int32),
        num_prefills=1,
        num_decodes=0,
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "fa4"
    assert metadata.b1_pa_graph is False
    assert metadata.fa4_static_view is False
    assert metadata.fa4_block_table.tolist() == [[1, 2]]
    assert metadata.fa4_cu_seqlens_q.tolist() == [0, 58]
    assert metadata.fa4_max_qlen == 58
    assert metadata.fa4_max_seqlen_k == 59
    lookup.assert_called_once()
    assert lookup.call_args.kwargs["capture_size"] == 58
    scope["update_fa4_graph_buffers"].assert_not_called()


def test_attach_full_eager_mixed_batch_uses_fa4(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    scope["lookup_fa4_graph_buffers"].return_value = None
    builder = _builder(scope, num_speculative_tokens=3, use_fa4=True)
    block_tables = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    metadata = _metadata(
        actual_seq_lengths_q=[4, 63],
        block_tables=block_tables,
        seq_lens_list=[64, 59],
        seq_lens=torch.tensor([64, 59], dtype=torch.int32),
        num_prefills=1,
        num_decodes=1,
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "fa4"
    assert metadata.b1_pa_graph is False
    assert metadata.fa4_static_view is False
    assert metadata.fa4_block_table.tolist() == [[1, 2], [3, 4]]
    assert metadata.fa4_cu_seqlens_q.tolist() == [0, 4, 63]
    assert metadata.fa4_max_qlen == 59
    assert metadata.fa4_max_seqlen_k == 64
    scope["update_fa4_graph_buffers"].assert_not_called()


def test_attach_full_eager_fa4_failure_falls_back_to_pa(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    scope["lookup_fa4_graph_buffers"].return_value = None
    builder = _builder(scope, use_fa4=True)
    builder._attach_fa4_eager = Mock(return_value=False)
    metadata = _metadata(
        actual_seq_lengths_q=[58],
        block_tables=torch.zeros((1, 4), dtype=torch.int32),
        seq_lens_list=[59],
        seq_lens=torch.tensor([59], dtype=torch.int32),
        num_prefills=1,
        num_decodes=0,
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "pa"
    assert metadata.b1_pa_graph is True


def test_attach_fa4_eager_slices_block_tables_to_query_rows(scope):
    builder = _builder(scope, use_fa4=True)
    block_tables = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32)
    metadata = _metadata(
        actual_seq_lengths_q=[1, 5],
        block_tables=block_tables,
        seq_lens_list=[2, 5],
    )

    assert scope["_attach_fa4_eager"](builder, metadata) is True

    assert metadata.fa4_block_table.tolist() == [[1, 2], [3, 4]]
    assert metadata.fa4_cu_seqlens_q.tolist() == [0, 1, 5]
    assert metadata.fa4_max_qlen == 4
    assert metadata.fa4_max_seqlen_k == 5


def test_attach_fa4_eager_requires_query_rows(scope):
    builder = _builder(scope, use_fa4=True)

    assert scope["_attach_fa4_eager"](builder, _metadata(actual_seq_lengths_q=[])) is False
    assert scope["_attach_fa4_eager"](builder, _metadata(block_tables=None)) is False


def test_attach_full_decode_keeps_the_pa_view(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    expand = scope["expand_pa_per_token_rows"]
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(actual_seq_lengths_q=[1, 2])

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "pa"
    assert metadata.b1_pa_graph is True
    expand.assert_called_once_with(metadata)
    scope["update_fa4_graph_buffers"].assert_not_called()


@pytest.mark.parametrize("for_capture", [False, True])
def test_attach_full_decode_only_binds_pa_for_capture_and_replay(scope, for_capture):
    # FULL_DECODE_ONLY must use the same strategy at capture time and replay
    # time, otherwise the graph task update feeds FA4 parameters to a graph
    # captured with the PagedAttention op.
    scope["in_full_cudagraph_mode"].return_value = False
    scope["in_full_decode_only_cudagraph_mode"].return_value = True
    expand = scope["expand_pa_per_token_rows"]
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(actual_seq_lengths_q=[1, 2], num_prefills=0, num_decodes=2)

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=for_capture)

    assert metadata.large_head_strategy == "pa"
    assert metadata.b1_pa_graph is True
    expand.assert_called_once_with(metadata)
    scope["update_fa4_graph_buffers"].assert_not_called()


@pytest.mark.parametrize(
    "overrides",
    [{"causal": False}, {"block_tables": None}],
    ids=["non-causal", "cache-less-prefill"],
)
def test_attach_full_decode_only_leaves_unexpandable_steps_to_the_base_backend(scope, overrides):
    scope["in_full_cudagraph_mode"].return_value = False
    scope["in_full_decode_only_cudagraph_mode"].return_value = True
    expand = scope["expand_pa_per_token_rows"]
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(actual_seq_lengths_q=[1, 2], num_prefills=0, num_decodes=2, **overrides)

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == ""
    assert metadata.b1_pa_graph is False
    expand.assert_not_called()


def test_attach_full_padded_draft_decode_keeps_the_pa_view(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    lookup = scope["lookup_fa4_graph_buffers"]
    lookup.return_value = None
    builder = _builder(scope, use_fa4=True)
    block_tables = torch.tensor([[1], [2], [3], [0]], dtype=torch.int32)
    seq_lens = torch.tensor([5, 6, 7, 0], dtype=torch.int32)
    metadata = _metadata(
        actual_seq_lengths_q=[1, 2, 3, 3],
        block_tables=block_tables,
        seq_lens=seq_lens,
        seq_lens_list=[5, 6, 7, 0],
        num_prefills=0,
        num_decodes=3,
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    # The draft decode graph is captured as PA; its padded bucket rows (which
    # carry zero-length queries) must not be mistaken for an eager prefill that
    # binds per-step FA4 tensors.
    assert metadata.large_head_strategy == "pa"
    assert metadata.b1_pa_graph is True
    assert metadata.fa4_seqused_k is None
    assert metadata.pa_block_tables is block_tables
    assert metadata.pa_seq_lens is seq_lens
    lookup.assert_not_called()

    params = scope["large_head_decode_graph_params"](metadata, [5, 6, 7, 0])
    assert params["block_table"].shape == (4, 1)
    assert params["context_lens"].tolist() == [5, 6, 7, 0]


def test_attach_full_replay_miss_uses_eager_fa4_without_capture_buffers(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].side_effect = scope["real_expand_pa_per_token_rows"]
    scope["lookup_fa4_graph_buffers"].return_value = None
    builder = _builder(scope, use_fa4=True)
    block_tables = torch.tensor([[1, 2]], dtype=torch.int32)
    metadata = _metadata(
        actual_seq_lengths_q=[2],
        block_tables=block_tables,
        seq_lens_list=[3],
        seq_lens=torch.tensor([3], dtype=torch.int32),
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    # A replay that cannot reach the capture-time buffers must not bind new
    # ones: the captured launch would keep reading the old addresses. An
    # uncaptured step has no captured launch, so it binds its own tensors.
    assert metadata.large_head_strategy == "fa4"
    assert metadata.b1_pa_graph is False
    assert metadata.fa4_static_view is False
    assert metadata.fa4_block_table.tolist() == [[1, 2]]
    assert metadata.fa4_cu_seqlens_q.tolist() == [0, 2]
    assert metadata.fa4_max_qlen == 2
    assert metadata.fa4_max_seqlen_k == 3
    scope["get_fa4_graph_buffers"].assert_not_called()
    scope["update_fa4_graph_buffers"].assert_not_called()


def test_attach_full_cudagraph_requires_expansion(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].return_value = False

    with pytest.raises(RuntimeError, match="could not be expanded"):
        scope["_attach_large_head_metadata"](_builder(scope), _metadata(), for_capture=False)


def test_attach_full_fa4_requires_expansion(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].return_value = False

    with pytest.raises(RuntimeError, match="could not be expanded"):
        scope["_attach_large_head_metadata"](
            _builder(scope, use_fa4=True), _metadata(actual_seq_lengths_q=[2, 4]), for_capture=True
        )


def test_attach_keeps_the_base_backend_for_pure_prefill(scope):
    metadata = _metadata(actual_seq_lengths_q=[4, 8], num_prefills=2, num_decodes=0)

    scope["_attach_large_head_metadata"](_builder(scope), metadata, for_capture=False)

    assert metadata.large_head_strategy == ""
    scope["expand_pa_per_token_rows"].assert_not_called()


def test_attach_routes_ineligible_decode_to_pa(scope):
    metadata = _metadata(actual_seq_lengths_q=[1, 3])

    scope["_attach_large_head_metadata"](_builder(scope), metadata, for_capture=False)

    assert metadata.large_head_strategy == "pa"
    scope["expand_pa_per_token_rows"].assert_called_once_with(metadata)


def test_attach_ineligible_decode_requires_expansion(scope):
    scope["expand_pa_per_token_rows"].return_value = False

    with pytest.raises(RuntimeError, match="one-query-per-row PA view"):
        scope["_attach_large_head_metadata"](_builder(scope), _metadata(actual_seq_lengths_q=[1, 3]), for_capture=False)


def test_attach_rejects_non_causal_decode(scope):
    with pytest.raises(RuntimeError, match="non-causal decode"):
        scope["_attach_large_head_metadata"](_builder(scope), _metadata(causal=False), for_capture=False)


def test_attach_fa4_populates_the_graph_tensors(scope):
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(actual_seq_lengths_q=[2, 4])

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "fa4"
    assert metadata.fa4_block_table is metadata.block_tables
    assert metadata.fa4_seqused_k is metadata.seq_lens
    assert metadata.fa4_cu_seqlens_q.tolist() == [0, 2, 4]
    assert metadata.fa4_max_qlen == 2


def test_attach_capture_routes_to_pa_without_fa4_metadata(scope):
    seq_lens_gpu = torch.tensor([7, 8], dtype=torch.int32)
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(actual_seq_lengths_q=[1, 2], seq_lens_gpu=seq_lens_gpu, seq_lens_list=[7, 8])

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=True)

    assert metadata.large_head_strategy == "pa"
    assert metadata.b1_pa_graph is True


def test_attach_fa4_materializes_host_seq_lens_on_cache_device(scope):
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(
        actual_seq_lengths_q=[1, 2],
        seq_lens_gpu=None,
        seq_lens=torch.tensor([3, 4], dtype=torch.int64),
    )

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.fa4_seqused_k.dtype == torch.int32
    assert metadata.fa4_seqused_k.device == metadata.block_tables.device
    assert metadata.fa4_seqused_k.tolist() == [3, 4]
    assert metadata.fa4_cu_seqlens_q.device == metadata.block_tables.device


def test_attach_pa_rollback_expands_the_view(scope):
    expand = scope["expand_pa_per_token_rows"]
    builder = _builder(scope, use_fa4=False)
    metadata = _metadata(actual_seq_lengths_q=[1, 2])

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "pa"
    assert metadata.b1_pa_graph is False
    expand.assert_called_once_with(metadata)


def test_attach_pa_rollback_requires_expansion(scope):
    scope["expand_pa_per_token_rows"].return_value = False

    with pytest.raises(RuntimeError, match="backend='pa'"):
        scope["_attach_large_head_metadata"](_builder(scope, use_fa4=False), _metadata(), for_capture=False)


def test_expand_pa_per_token_rows_splits_multi_query_rows(scope):
    expand = scope["real_expand_pa_per_token_rows"]
    block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    metadata = SimpleNamespace(
        block_tables=block_table,
        actual_seq_lengths_q=[3, 4],
        seq_lens_list=[3, 4],
        seq_lens=torch.tensor([3, 4], dtype=torch.int32),
        pa_rows_expanded=False,
    )

    assert expand(metadata) is True

    assert metadata.pa_block_tables.tolist() == [[1, 2], [1, 2], [1, 2], [3, 4]]
    assert metadata.pa_seq_lens.dtype == torch.int32
    # The FULL capture queries the PA workspace from this tensor, so it must
    # stay on the host instead of being copied to the device.
    assert metadata.pa_seq_lens.device.type == "cpu"
    assert metadata.pa_seq_lens.tolist() == [1, 2, 3, 4]
    assert metadata.pa_rows_expanded is True


def test_expand_pa_per_token_rows_aliases_single_query_rows(scope):
    expand = scope["real_expand_pa_per_token_rows"]
    block_table = torch.zeros((2, 4), dtype=torch.int32)
    seq_lens = torch.tensor([2, 3], dtype=torch.int32)
    metadata = SimpleNamespace(
        block_tables=block_table,
        actual_seq_lengths_q=[1, 2],
        seq_lens_list=[2, 3],
        seq_lens=seq_lens,
        pa_rows_expanded=False,
    )

    assert expand(metadata) is True

    assert metadata.pa_block_tables is block_table
    assert metadata.pa_seq_lens is seq_lens


def test_expand_pa_per_token_rows_aliases_padded_single_query_rows(scope):
    expand = scope["real_expand_pa_per_token_rows"]
    block_table = torch.zeros((4, 4), dtype=torch.int32)
    seq_lens = torch.tensor([2, 3, 4, 0], dtype=torch.int32)
    metadata = SimpleNamespace(
        block_tables=block_table,
        actual_seq_lengths_q=[1, 2, 3, 3],
        seq_lens_list=[2, 3, 4, 0],
        seq_lens=seq_lens,
        pa_rows_expanded=False,
    )

    assert expand(metadata) is True

    # Padded graph rows still own one query row each, so the per-request view
    # (including the padded block-table row) is the exact PA view.
    assert metadata.pa_block_tables is block_table
    assert metadata.pa_seq_lens is seq_lens


def test_expand_pa_per_token_rows_ignores_zero_query_rows(scope):
    expand = scope["real_expand_pa_per_token_rows"]
    block_table = torch.tensor([[1], [2], [3]], dtype=torch.int32)
    metadata = SimpleNamespace(
        block_tables=block_table,
        actual_seq_lengths_q=[2, 2, 3],
        seq_lens_list=[2, 2, 3],
        seq_lens=torch.tensor([2, 2, 3], dtype=torch.int32),
        pa_rows_expanded=False,
    )

    assert expand(metadata) is True

    assert metadata.pa_block_tables.tolist() == [[1], [1], [3]]
    assert metadata.pa_seq_lens.tolist() == [1, 2, 3]


def test_expand_pa_per_token_rows_rejects_inconsistent_layouts(scope):
    expand = scope["real_expand_pa_per_token_rows"]
    metadata = SimpleNamespace(
        block_tables=torch.zeros((2, 4), dtype=torch.int32),
        actual_seq_lengths_q=[1, 2, 3],
        seq_lens_list=[2, 3],
        seq_lens=torch.tensor([2, 3], dtype=torch.int32),
        pa_rows_expanded=False,
    )

    assert expand(metadata) is False
    assert metadata.pa_rows_expanded is False
    assert not hasattr(metadata, "pa_block_tables")


def test_expand_pa_per_token_rows_is_idempotent(scope):
    expand = scope["real_expand_pa_per_token_rows"]
    existing = torch.zeros((2, 4), dtype=torch.int32)
    metadata = SimpleNamespace(pa_rows_expanded=True, pa_block_tables=existing)

    assert expand(metadata) is True
    assert metadata.pa_block_tables is existing


def _load_fa4_buffer_update():
    tree = ast.parse(FA4_SOURCE.read_text())
    scope = {"torch": torch, "Fa4GraphBuffers": SimpleNamespace}
    _exec_nodes(
        [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "update_fa4_graph_buffers"
        ],
        scope,
    )
    return scope["update_fa4_graph_buffers"]


def test_update_fa4_graph_buffers_refreshes_in_place_and_repeats_the_tail():
    update = _load_fa4_buffer_update()
    buffers = SimpleNamespace(
        page_table=torch.full((4, 2), -1, dtype=torch.int32),
        seqused_k=torch.full((4,), -1, dtype=torch.int32),
    )
    page_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    seqused_k = torch.tensor([5, 6], dtype=torch.int32)

    update(buffers, page_table, seqused_k)

    # Rows keep the capture-time addresses; only their contents move.
    assert buffers.page_table.tolist() == [[1, 2], [3, 4], [3, 4], [3, 4]]
    # Padding repeats the last live row instead of a zero-length batch entry.
    assert buffers.seqused_k.tolist() == [5, 6, 6, 6]


def test_is_large_head_layer_requires_global_attention(scope):
    impl = _load_impl(scope)()
    impl.head_size = 512
    impl.sliding_window = None

    assert impl._is_large_head_layer() is True

    impl.sliding_window = 128
    assert impl._is_large_head_layer() is False

    impl.head_size = 256
    impl.sliding_window = None
    assert impl._is_large_head_layer() is False


def test_strategy_prefers_full_fa4_then_fa4_then_pa(scope):
    impl = _load_impl(scope)()
    impl.head_size = 512
    impl.sliding_window = None
    impl.vllm_config = SimpleNamespace()

    scope["fa4_available"].return_value = True
    scope["in_full_cudagraph_mode"].return_value = True
    assert impl._strategy(_metadata(large_head_strategy="fa4")) == "fa4"
    assert impl._strategy(_metadata(large_head_strategy="pa")) == "pa"

    scope["fa4_available"].return_value = False
    assert impl._strategy(_metadata(large_head_strategy="fa4")) == "pa"

    scope["in_full_cudagraph_mode"].return_value = False
    scope["fa4_available"].return_value = True
    assert impl._strategy(_metadata(large_head_strategy="fa4")) == "fa4"

    scope["fa4_available"].return_value = False
    assert impl._strategy(_metadata(large_head_strategy="fa4")) == "pa"
    assert impl._strategy(_metadata(large_head_strategy="pa")) == "pa"
    assert impl._strategy(_metadata(large_head_strategy="")) == "pa"
    assert impl._strategy(_metadata(large_head_strategy="", num_decodes=0)) is None

    impl.sliding_window = 128
    assert impl._strategy(_metadata(large_head_strategy="pa")) is None

    # Non-causal (vision/prefix-LM) batches stay on the base backend instead
    # of running the causal paged view.
    impl.sliding_window = None
    assert impl._strategy(_metadata(large_head_strategy="fa4", causal=False)) is None


def test_eager_pa_tables_rebuilds_decode_lengths_without_expanding(scope):
    impl = _load_impl(scope)()
    block_table = torch.zeros((2, 4), dtype=torch.int32)
    metadata = _metadata(
        block_tables=block_table,
        actual_seq_lengths_q=[1, 2],
        seq_lens_list=[5, 6],
        pa_rows_expanded=True,
    )

    tables, context_lens = impl._eager_pa_tables(metadata)

    assert tables is block_table
    assert context_lens.dtype == torch.int32
    assert context_lens.device.type == "cpu"
    assert context_lens is not metadata.seq_lens
    assert context_lens.tolist() == [5, 6]
    scope["expand_pa_per_token_rows"].assert_not_called()


def test_eager_pa_tables_rebuilds_padded_decode_lengths_without_expanding(scope):
    impl = _load_impl(scope)()
    block_table = torch.zeros((4, 4), dtype=torch.int32)
    metadata = _metadata(
        block_tables=block_table,
        actual_seq_lengths_q=[1, 2, 3, 3],
        seq_lens_list=[5, 6, 7, 0],
        pa_rows_expanded=True,
    )

    tables, context_lens = impl._eager_pa_tables(metadata)

    assert tables is block_table
    assert context_lens.tolist() == [5, 6, 7, 0]
    scope["expand_pa_per_token_rows"].assert_not_called()


def test_eager_pa_tables_expands_multi_query_steps(scope):
    impl = _load_impl(scope)()
    block_table = torch.zeros((4, 4), dtype=torch.int32)
    context_lens = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    metadata = _metadata(actual_seq_lengths_q=[2, 4], pa_rows_expanded=True)

    def expand(target):
        target.pa_block_tables = block_table
        target.pa_seq_lens = context_lens
        return True

    expand_mock = scope["expand_pa_per_token_rows"]
    expand_mock.side_effect = expand

    tables, lens = impl._eager_pa_tables(metadata)

    assert tables is block_table
    assert lens is context_lens
    expand_mock.assert_called_once_with(metadata)


def test_expand_pa_per_token_rows_reuses_the_view_for_the_same_layout(scope):
    expand = scope["real_expand_pa_per_token_rows"]
    metadata = _metadata(actual_seq_lengths_q=[2, 4], seq_lens_list=[3, 4])

    assert expand(metadata) is True
    tables, context_lens = metadata.pa_block_tables, metadata.pa_seq_lens
    assert expand(metadata) is True
    assert metadata.pa_block_tables is tables
    assert metadata.pa_seq_lens is context_lens

    # A draft step copy can change the lengths without changing the metadata
    # object; the view has to be rebuilt for the new layout.
    metadata.actual_seq_lengths_q = [1, 2]
    metadata.seq_lens_list = [2, 3]
    metadata.seq_lens = torch.tensor([2, 3], dtype=torch.int32)
    assert expand(metadata) is True
    assert metadata.pa_block_tables.shape[0] == 2
    assert metadata.pa_seq_lens.tolist() == [2, 3]


def test_fa4_kv_caches_transpose_bnsd(scope):
    impl = _load_impl(scope)()
    impl.key_cache = torch.zeros((2, 8, 4, 3))
    impl.value_cache = torch.zeros((2, 8, 4, 3))
    impl.use_bnsd_kv_cache = True

    key_cache, value_cache = impl._fa4_kv_caches()
    assert key_cache.shape == (2, 4, 8, 3)
    assert value_cache.shape == (2, 4, 8, 3)

    impl.use_bnsd_kv_cache = False
    key_cache, value_cache = impl._fa4_kv_caches()
    assert key_cache is impl.key_cache
    assert value_cache is impl.value_cache


def _fa4_impl(scope):
    impl = _load_impl(scope)()
    impl._layer_name = "layer"
    impl.num_heads = 8
    impl.head_size = 512
    impl.scale = 0.125
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096))
    impl._fa4_kv_caches = Mock(return_value=("k", "v"))
    impl.full_graph_pa = Mock(return_value="pa-output")
    return impl


def _fa4_capture_metadata(**overrides):
    values = {
        "large_head_strategy": "fa4",
        "fa4_block_table": torch.zeros((2, 4), dtype=torch.int32),
        "fa4_seqused_k": torch.tensor([3, 4], dtype=torch.int32),
        "fa4_cu_seqlens_q": torch.tensor([0, 1, 2], dtype=torch.int32),
        "fa4_max_qlen": 1,
        "fa4_max_seqlen_k": 4096,
        "pa_block_tables": torch.zeros((2, 4), dtype=torch.int32),
        "pa_seq_lens": torch.tensor([3, 4], dtype=torch.int32),
    }
    values.update(overrides)
    return _metadata(**values)


def test_full_graph_fa4_runs_the_capture_time_buffers_inline(scope):
    impl = _fa4_impl(scope)
    metadata = _fa4_capture_metadata()
    query = torch.zeros((2, 8, 512), dtype=torch.float16)
    output = torch.zeros((2, 8, 512), dtype=torch.float16)

    assert impl.full_graph_fa4(query, metadata, output) is output

    # No graph task: the kernel keeps the capture-time pointers, and refreshing
    # those buffers is what re-binds the step.
    impl.full_graph_pa.assert_not_called()
    kwargs = scope["fa4_varlen_paged_attention"].call_args.kwargs
    assert kwargs["block_table"] is metadata.fa4_block_table
    assert kwargs["seqused_k"] is metadata.fa4_seqused_k
    assert kwargs["cu_seqlens_q"] is metadata.fa4_cu_seqlens_q
    assert kwargs["max_seqlen_q"] == 1
    assert kwargs["max_seqlen_k"] == 4096
    # FA4 takes (total_q, nheads, headdim), so the packed vLLM tensors are viewed.
    assert kwargs["query"].shape == (2, 8, 512)
    assert kwargs["out"].shape == (2, 8, 512)
    assert kwargs["out"].data_ptr() == output.data_ptr()
    assert kwargs["causal"] is True


def test_forward_paged_attention_dispatches_on_strategy(scope):
    impl = _load_impl(scope)()
    metadata = _metadata(fa4_static_view=True)
    impl._strategy = Mock(return_value="fa4")
    impl.full_graph_fa4 = Mock(return_value="full-fa4")
    impl.eager_fa4 = Mock(return_value="eager-fa4")
    impl.full_graph_pa = Mock(return_value="full-pa")
    impl.eager_pa = Mock(return_value="eager-pa")
    context = scope["_EXTRA_CTX"]

    # The static capture buffers drive the FA4 choice, not the capturing flag:
    # the aclgraph warm-up pass runs with capturing=False but must stay on the
    # capture-time per-token buffers.
    context.capturing = False
    assert impl.forward_paged_attention("query", metadata, "out") == "full-fa4"
    metadata.fa4_static_view = False
    context.capturing = True
    assert impl.forward_paged_attention("query", metadata, "out") == "eager-fa4"

    impl._strategy.return_value = "pa"
    context.capturing = True
    assert impl.forward_paged_attention("query", metadata, "out") == "full-pa"
    context.capturing = False
    assert impl.forward_paged_attention("query", metadata, "out") == "eager-pa"

    # FULL_DECODE_ONLY capture warm-up runs with capturing=False but keeps the
    # metadata bound to the captured PA task; it must not run the eager op.
    metadata.b1_pa_graph = True
    context.capturing = False
    assert impl.forward_paged_attention("query", metadata, "out") == "full-pa"
    metadata.b1_pa_graph = False

    impl._strategy.return_value = None
    assert impl.forward_paged_attention("query", metadata, "out") == "base-pa"


def test_forward_fused_infer_attention_keeps_512_out_of_shared_fia(scope):
    impl = _load_impl(scope)()
    impl.vllm_config = SimpleNamespace()
    metadata = _metadata(large_head_strategy="pa")
    impl._strategy = Mock(return_value="pa")
    impl.full_graph_pa = Mock(return_value="full-pa")
    impl.eager_pa = Mock(return_value="eager-pa")
    impl.full_graph_fa4 = Mock(return_value="full-fa4")
    impl.eager_fa4 = Mock(return_value="eager-fa4")
    context = scope["_EXTRA_CTX"]
    scope["in_full_cudagraph_mode"].return_value = False

    context.capturing = False
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "eager-pa"

    context.capturing = True
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "full-pa"

    # Capture warm-up for FULL_DECODE_ONLY: capturing=False, b1_pa_graph=True.
    metadata.b1_pa_graph = True
    context.capturing = False
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "full-pa"
    metadata.b1_pa_graph = False

    impl._strategy.return_value = "fa4"
    metadata.fa4_static_view = False
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "eager-fa4"
    metadata.fa4_static_view = True
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "full-fa4"

    impl._strategy.return_value = None
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "base-fia"


def test_eager_fa4_rebuilds_seqused_k_from_cpu_lengths(scope):
    impl = _fa4_impl(scope)
    block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 4, 63], dtype=torch.int32)
    metadata = _metadata(
        fa4_static_view=False,
        fa4_block_table=block_table,
        fa4_seqused_k=None,
        fa4_cu_seqlens_q=cu_seqlens_q,
        fa4_max_qlen=59,
        fa4_max_seqlen_k=0,
        seq_lens_list=[64, 59],
    )
    query = torch.zeros((63, 8, 512), dtype=torch.float16)
    output = torch.zeros((63, 8, 512), dtype=torch.float16)

    assert impl.eager_fa4(query, metadata, output) is output

    kwargs = scope["fa4_varlen_paged_attention"].call_args.kwargs
    assert kwargs["block_table"] is block_table
    assert kwargs["cu_seqlens_q"] is cu_seqlens_q
    assert kwargs["seqused_k"].tolist() == [64, 59]
    assert kwargs["max_seqlen_q"] == 59
    assert kwargs["max_seqlen_k"] == 64
    assert kwargs["query"].shape == (63, 8, 512)
    assert kwargs["out"].shape == (63, 8, 512)
    assert kwargs["causal"] is True


def test_eager_fa4_slices_host_lengths_and_caches_device_seqused_k(scope):
    impl = _fa4_impl(scope)
    block_table = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 4, 63], dtype=torch.int32)
    metadata = _metadata(
        fa4_static_view=False,
        fa4_block_table=block_table,
        fa4_seqused_k=None,
        fa4_cu_seqlens_q=cu_seqlens_q,
        fa4_max_qlen=59,
        fa4_max_seqlen_k=0,
        seq_lens_list=[64, 59],
        # Longer host mirror: only the query rows are bound, and the cast to
        # int32 happens on the host before the single device copy.
        seq_lens_cpu=torch.tensor([64, 59, 0], dtype=torch.int64),
    )
    query = torch.zeros((63, 8, 512), dtype=torch.float16)
    output = torch.zeros((63, 8, 512), dtype=torch.float16)

    impl.eager_fa4(query, metadata, output)
    first = scope["fa4_varlen_paged_attention"].call_args.kwargs["seqused_k"]
    assert first.dtype == torch.int32
    assert first.tolist() == [64, 59]
    assert metadata.fa4_eager_seqused_k is first

    # The metadata object is shared by every layer in the attention group, so
    # the next layer reuses the device tensor instead of rebuilding it.
    impl.eager_fa4(query, metadata, output)
    second = scope["fa4_varlen_paged_attention"].call_args.kwargs["seqused_k"]
    assert second is first


def _fake_module(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _install_selector_fakes(monkeypatch, vllm_config, *, full_decode_only=False, fa4_available=True):
    fakes = {
        "vllm": _fake_module("vllm"),
        "vllm.config": _fake_module(
            "vllm.config", get_current_vllm_config_or_none=lambda: vllm_config
        ),
        "vllm.v1": _fake_module("vllm.v1"),
        "vllm.v1.attention": _fake_module("vllm.v1.attention"),
        "vllm.v1.attention.backend": _fake_module(
            "vllm.v1.attention.backend", AttentionType=SimpleNamespace(DECODER="decoder")
        ),
        "vllm_ascend": _fake_module("vllm_ascend"),
        "vllm_ascend.utils": _fake_module("vllm_ascend.utils", is_950=lambda: False),
        "vllm_ascend.attention": _fake_module("vllm_ascend.attention"),
        "vllm_ascend.attention.utils": _fake_module(
            "vllm_ascend.attention.utils",
            FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE=512,
            in_full_decode_only_cudagraph_mode=lambda _config: full_decode_only,
        ),
        "vllm_ascend.attention.flash_attention_v4": _fake_module(
            "vllm_ascend.attention.flash_attention_v4", fa4_available=lambda: fa4_available
        ),
    }
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)


def test_selector_rejects_fa4_with_full_decode_only(monkeypatch):
    tree = ast.parse(SELECTOR_SOURCE.read_text())
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "_want_large_head_paged_verify"
    )
    scope = {"logger": Mock(), "ValueError": ValueError}
    _exec_nodes([node], scope)
    backend_config = SimpleNamespace(enabled=True, backend="fa4")
    scope["get_ascend_config"] = lambda: SimpleNamespace(large_head_paged_verify_config=backend_config)

    vllm_config = SimpleNamespace(
        use_v2_model_runner=True,
        speculative_config=SimpleNamespace(uses_dynamic_speculative_decoding=lambda: False),
    )
    _install_selector_fakes(monkeypatch, vllm_config, full_decode_only=True)

    selector_config = SimpleNamespace(
        head_size=512,
        has_sliding_window=False,
        attn_type="decoder",
        use_mla=False,
        use_sparse=False,
        use_pcp=False,
        use_dcp=False,
        use_kv_connector=False,
        has_sink=False,
        use_non_causal=False,
        use_per_head_quant_scales=False,
    )
    want = scope["_want_large_head_paged_verify"]

    # backend="fa4" would bind FA4 parameters to a graph captured with PA.
    with pytest.raises(ValueError, match="FULL_DECODE_ONLY"):
        want(selector_config)

    # auto/pa stay allowed under FULL_DECODE_ONLY.
    backend_config.backend = "auto"
    assert want(selector_config) is True


def test_selector_warns_when_v2_model_runner_is_missing(monkeypatch):
    # Silently returning False here used to leave the 512-dim MTP verify layers
    # on the shared FIA path, where they fail much later with 561002.
    tree = ast.parse(SELECTOR_SOURCE.read_text())
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == "_want_large_head_paged_verify"
    )
    logger = Mock()
    scope = {"logger": logger, "ValueError": ValueError}
    _exec_nodes([node], scope)
    backend_config = SimpleNamespace(enabled=True, backend="auto")
    scope["get_ascend_config"] = lambda: SimpleNamespace(large_head_paged_verify_config=backend_config)
    _install_selector_fakes(monkeypatch, SimpleNamespace(speculative_config=None))

    assert scope["_want_large_head_paged_verify"](SimpleNamespace(head_size=512)) is False
    logger.warning_once.assert_called_once()
    assert "561002" in logger.warning_once.call_args.args[0]
