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

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/attention_v2_large_head.py"
UTILS_SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/utils.py"

HELPERS = (
    "_pa_graph_tables",
    "_fa4_graph_tensors",
    "_query_lengths",
    "_uniform_query_len",
    "_cumulative_q_lens",
    "_max_query_len",
    "large_head_verify_graph_params",
    "large_head_decode_graph_params",
)
PROVIDERS = ("LargeHeadPAParamProvider", "LargeHeadFa4ParamProvider")
BUILDER_METHODS = (
    "_is_large_head",
    "_use_fa4",
    "_verify_len",
    "_large_head_eligible",
    "_attach_large_head_metadata",
    "_prepare_fa4_capture",
)
IMPL_METHODS = (
    "_is_large_head_layer",
    "_strategy",
    "_eager_pa_tables",
    "_fa4_kv_caches",
    "_fa4_scheduler_metadata",
    "full_graph_fa4",
    "forward_paged_attention",
    "forward_fused_infer_attention",
)

PREFILL_NO_CACHE = object()


def _exec_nodes(nodes, scope):
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), scope)


def _load_scope():
    scope = {
        "torch": torch,
        "dataclass": dataclass,
        "Any": Any,
        "cast": cast,
        "AscendLargeHeadMetadata": object,
        "AscendMetadata": object,
        "LARGE_HEAD_STRATEGY_PA": "pa",
        "LARGE_HEAD_STRATEGY_FA4": "fa4",
        "FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE": 512,
        "AscendAttentionState": SimpleNamespace(PrefillNoCache=PREFILL_NO_CACHE),
        "_EXTRA_CTX": SimpleNamespace(capturing=False),
        "in_full_cudagraph_mode": Mock(return_value=False),
        "expand_pa_per_token_rows": Mock(return_value=True),
        "get_fa4_scheduler_metadata": Mock(return_value="scheduler-metadata"),
        "get_fa4_graph_buffers": Mock(return_value="fa4-buffers"),
        "lookup_fa4_graph_buffers": Mock(return_value=None),
        "register_task": Mock(),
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
            if isinstance(node, ast.FunctionDef) and node.name == "expand_pa_per_token_rows"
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
        seq_lens_gpu=None,
        seq_lens_list=[3, 4],
        large_head_strategy="",
        b1_pa_graph=False,
        pa_block_tables=None,
        pa_seq_lens=None,
        pa_rows_expanded=False,
        fa4_block_table=None,
        fa4_seqused_k=None,
        fa4_cu_seqlens_q=None,
        fa4_max_qlen=1,
        fa4_scheduler_metadata=None,
    )
    for key, value in overrides.items():
        setattr(metadata, key, value)
    return metadata


def _builder(scope, *, head_size=512, num_speculative_tokens=1, use_fa4=False):
    builder = SimpleNamespace(
        kv_cache_spec=SimpleNamespace(head_size=head_size),
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda parallel_config: 8,
            get_num_kv_heads=lambda parallel_config: 2,
        ),
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=num_speculative_tokens),
            parallel_config=object(),
        ),
        speculative_config=None,
    )
    builder._is_large_head = types.MethodType(scope["_is_large_head"], builder)
    builder._verify_len = types.MethodType(scope["_verify_len"], builder)
    builder._large_head_eligible = types.MethodType(scope["_large_head_eligible"], builder)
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
    query_lengths = scope["_query_lengths"]
    uniform = scope["_uniform_query_len"]

    assert query_lengths([1, 3, 3]) == [1, 2, 0]
    assert query_lengths(None) == []
    assert uniform([1, 2, 3]) == 1
    assert uniform([3, 6]) == 3
    assert uniform([1, 4]) is None
    assert uniform(None) is None


def test_cumulative_and_max_query_len(scope):
    cu_seqlens = scope["_cumulative_q_lens"]([1, 3], torch.device("cpu"))

    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens.tolist() == [0, 1, 3]
    assert scope["_max_query_len"]([1, 3]) == 2
    assert scope["_max_query_len"]([]) == 1


def test_verify_graph_params_pa_rebinds_the_expanded_view(scope):
    block_table = torch.zeros((3, 4), dtype=torch.int32)
    context_lens = torch.tensor([1, 2, 3], dtype=torch.int32)
    metadata = _metadata(
        large_head_strategy="pa",
        pa_block_tables=block_table,
        pa_seq_lens=context_lens,
    )

    params = scope["large_head_verify_graph_params"]("layer", metadata)

    assert params["block_table"] is block_table
    assert params["context_lens"] is context_lens


def test_verify_graph_params_fa4_returns_paged_tensors(scope):
    block_table = torch.zeros((2, 4), dtype=torch.int32)
    seqused_k = torch.tensor([3, 4], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    metadata = _metadata(
        large_head_strategy="fa4",
        fa4_block_table=block_table,
        fa4_seqused_k=seqused_k,
        fa4_cu_seqlens_q=cu_seqlens_q,
    )

    params = scope["large_head_verify_graph_params"]("layer", metadata)

    assert params["block_table"] is block_table
    assert params["seqused_k"] is seqused_k
    assert params["cu_seqlens_q"] is cu_seqlens_q


def test_verify_graph_params_reject_incomplete_metadata(scope):
    with pytest.raises(RuntimeError, match="incomplete metadata"):
        scope["large_head_verify_graph_params"]("layer", _metadata(large_head_strategy="fa4"))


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


def test_decode_graph_params_fa4_rebuilds_seqused_k(scope):
    block_table = torch.zeros((2, 4), dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    metadata = _metadata(
        large_head_strategy="fa4",
        fa4_block_table=block_table,
        fa4_seqused_k=torch.tensor([1, 2], dtype=torch.int32),
        fa4_cu_seqlens_q=cu_seqlens_q,
    )

    params = scope["large_head_decode_graph_params"](metadata, [7, 8])

    assert params["block_table"] is block_table
    assert params["cu_seqlens_q"] is cu_seqlens_q
    assert params["seqused_k"].tolist() == [7, 8]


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

    seqused_k = torch.tensor([3, 4], dtype=torch.int32)
    cu_seqlens_q = torch.tensor([0, 1, 2], dtype=torch.int32)
    fa4_metadata = _metadata(
        large_head_strategy="fa4",
        fa4_block_table=block_table,
        fa4_seqused_k=seqused_k,
        fa4_cu_seqlens_q=cu_seqlens_q,
    )
    fa4_params = scope["LargeHeadFa4ParamProvider"]("layer").resolve({"layer": fa4_metadata})
    assert fa4_params["block_table"] is block_table
    assert fa4_params["seqused_k"] is seqused_k
    assert fa4_params["cu_seqlens_q"] is cu_seqlens_q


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


def test_attach_full_cudagraph_expands_the_pa_view(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    expand = scope["expand_pa_per_token_rows"]
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(actual_seq_lengths_q=[2, 4])

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=False)

    assert metadata.large_head_strategy == "pa"
    assert metadata.b1_pa_graph is True
    expand.assert_called_once_with(metadata)
    builder._use_fa4.assert_not_called()


def test_attach_full_cudagraph_requires_expansion(scope):
    scope["in_full_cudagraph_mode"].return_value = True
    scope["expand_pa_per_token_rows"].return_value = False

    with pytest.raises(RuntimeError, match="could not be expanded"):
        scope["_attach_large_head_metadata"](_builder(scope), _metadata(), for_capture=False)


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
    scope["get_fa4_scheduler_metadata"].assert_not_called()


def test_attach_capture_routes_to_pa_without_fa4_metadata(scope):
    seq_lens_gpu = torch.tensor([7, 8], dtype=torch.int32)
    builder = _builder(scope, use_fa4=True)
    metadata = _metadata(actual_seq_lengths_q=[1, 2], seq_lens_gpu=seq_lens_gpu, seq_lens_list=[7, 8])

    scope["_attach_large_head_metadata"](builder, metadata, for_capture=True)

    assert metadata.large_head_strategy == "pa"
    assert metadata.b1_pa_graph is True
    scope["get_fa4_scheduler_metadata"].assert_not_called()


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


def test_prepare_fa4_capture_precreates_buffers_and_pa_fallback(scope):
    builder = _builder(scope)
    builder.model_config = SimpleNamespace(
        dtype=torch.float16,
        get_num_attention_heads=Mock(return_value=8),
    )
    builder.vllm_config = SimpleNamespace(
        parallel_config="parallel",
        speculative_config=SimpleNamespace(num_speculative_tokens=1),
    )
    builder._prepare_fa4_capture = types.MethodType(scope["_prepare_fa4_capture"], builder)
    block_table = torch.zeros((2, 4), dtype=torch.int32)
    metadata = _metadata(
        large_head_strategy="fa4",
        fa4_block_table=block_table,
        fa4_max_qlen=2,
    )

    builder._prepare_fa4_capture(metadata)

    scope["expand_pa_per_token_rows"].assert_called_once_with(metadata)
    scope["get_fa4_graph_buffers"].assert_called_once_with(
        device=block_table.device,
        capture_size=2,
        max_qlen=2,
        num_heads=8,
        head_dim=512,
        block_table_width=4,
        dtype=torch.float16,
    )
    builder.model_config.get_num_attention_heads.assert_called_once_with("parallel")


def test_prepare_fa4_capture_ignores_non_fa4_strategy(scope):
    builder = _builder(scope)
    builder._prepare_fa4_capture = types.MethodType(scope["_prepare_fa4_capture"], builder)

    builder._prepare_fa4_capture(_metadata(large_head_strategy="pa"))

    scope["expand_pa_per_token_rows"].assert_not_called()
    scope["get_fa4_graph_buffers"].assert_not_called()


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


def test_strategy_prefers_full_pa_then_fa4_then_pa(scope):
    impl = _load_impl(scope)()
    impl.head_size = 512
    impl.sliding_window = None
    impl.vllm_config = SimpleNamespace()

    scope["in_full_cudagraph_mode"].return_value = True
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
    assert context_lens.tolist() == [5, 6]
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
    assert metadata.pa_rows_expanded is False
    expand_mock.assert_called_once_with(metadata)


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
    impl._fa4_scheduler_metadata = Mock(return_value="scheduler")
    impl.full_graph_pa = Mock(return_value="pa-output")
    return impl


def _fa4_capture_metadata(**overrides):
    values = {
        "large_head_strategy": "fa4",
        "fa4_block_table": torch.zeros((2, 4), dtype=torch.int32),
        "fa4_seqused_k": torch.tensor([3, 4], dtype=torch.int32),
        "fa4_cu_seqlens_q": torch.tensor([0, 1, 2], dtype=torch.int32),
        "fa4_max_qlen": 1,
        "fa4_scheduler_metadata": "scheduler",
        "pa_block_tables": torch.zeros((2, 4), dtype=torch.int32),
        "pa_seq_lens": torch.tensor([3, 4], dtype=torch.int32),
    }
    values.update(overrides)
    return _metadata(**values)


def test_full_graph_fa4_falls_back_to_pa_on_buffer_miss(scope):
    scope["lookup_fa4_graph_buffers"].return_value = None
    impl = _fa4_impl(scope)
    metadata = _fa4_capture_metadata()
    query = torch.zeros((2, 8, 512), dtype=torch.float16)

    assert impl.full_graph_fa4(query, metadata, "out") == "pa-output"
    impl.full_graph_pa.assert_called_once_with(query, metadata, "out")
    scope["register_task"].assert_not_called()


def test_full_graph_fa4_binds_precreated_buffers(scope):
    buffers = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 1, 2], dtype=torch.int32))
    scope["lookup_fa4_graph_buffers"].return_value = buffers
    impl = _fa4_impl(scope)
    metadata = _fa4_capture_metadata()
    query = torch.zeros((2, 8, 512), dtype=torch.float16)

    impl.full_graph_fa4(query, metadata, "out")

    task, kwargs, provider = scope["register_task"].call_args.args
    assert task is scope["fa4_varlen_paged_attention"]
    assert kwargs["cu_seqlens_q"] is buffers.cu_seqlens_q
    assert kwargs["max_seqlen_k"] == 4096
    assert kwargs["scheduler_metadata"] == "scheduler"
    assert provider.layer_name == "layer"


def test_full_graph_fa4_miss_without_pa_view_fails_fast(scope):
    scope["lookup_fa4_graph_buffers"].return_value = None
    impl = _fa4_impl(scope)
    metadata = _fa4_capture_metadata(pa_block_tables=None, pa_seq_lens=None)

    with pytest.raises(RuntimeError, match="no pre-created graph buffers"):
        impl.full_graph_fa4(torch.zeros((2, 8, 512), dtype=torch.float16), metadata)


def test_forward_paged_attention_dispatches_on_strategy(scope):
    impl = _load_impl(scope)()
    metadata = _metadata()
    impl._strategy = Mock(return_value="fa4")
    impl.full_graph_fa4 = Mock(return_value="full-fa4")
    impl.eager_fa4 = Mock(return_value="eager-fa4")
    impl.full_graph_pa = Mock(return_value="full-pa")
    impl.eager_pa = Mock(return_value="eager-pa")
    context = scope["_EXTRA_CTX"]

    context.capturing = True
    assert impl.forward_paged_attention("query", metadata, "out") == "full-fa4"
    context.capturing = False
    assert impl.forward_paged_attention("query", metadata, "out") == "eager-fa4"

    impl._strategy.return_value = "pa"
    context.capturing = True
    assert impl.forward_paged_attention("query", metadata, "out") == "full-pa"
    context.capturing = False
    assert impl.forward_paged_attention("query", metadata, "out") == "eager-pa"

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

    impl._strategy.return_value = "fa4"
    context.capturing = False
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "eager-fa4"
    context.capturing = True
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "full-fa4"

    impl._strategy.return_value = None
    assert impl.forward_fused_infer_attention("q", "k", "v", metadata, "out") == "base-fia"
