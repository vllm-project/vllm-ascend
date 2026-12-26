# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from tests.ut.attention import test_minimax_fa3 as fa3_helpers
from vllm_ascend.attention.tree_attention.common_tree import TreeShape, align_up, tree_spec_enabled

fa3 = fa3_helpers.fa3
profiles = fa3_helpers.profiles
selection = fa3_helpers.selection


@pytest.mark.parametrize(("input_tokens", "expected_input_tokens"), [(8, 8), (0, 3)])
def test_tree_draft_fa3_metadata_retains_input_token_count(tree_fa3, input_tokens, expected_input_tokens):
    builder = object.__new__(tree_fa3.AscendTreeDraftFA3AttentionMetadataBuilder)
    builder.use_graph_buffers = False
    builder.scheduler_specs = ()
    offsets = torch.tensor([0, 3, 8], dtype=torch.int32)
    common = NS(
        num_reqs=2,
        num_actual_tokens=3,
        num_input_tokens=input_tokens,
        query_start_loc=offsets,
        query_start_loc_cpu=offsets,
        seq_lens=torch.tensor([8, 5], dtype=torch.int32),
        block_table_tensor=torch.tensor([[1], [0]], dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int32),
        max_query_len=3,
        causal=False,
    )

    metadata = builder.build(0, common)

    assert metadata.num_actual_tokens == 3
    assert metadata.num_input_tokens == expected_input_tokens
    assert metadata.num_decode_tokens == 0
    assert metadata.slot_mapping.tolist() == [0, 1, 2]
    assert metadata.query_start_loc.tolist() == [0, 3]


@pytest.fixture
def fa3_mask_module(monkeypatch):
    # The upstream package exposes the context manager only in its custom_mask submodule.
    module = NS(active_mask=None)
    module.fa3_custom_mask = lambda mask: patch.object(module, "active_mask", mask)
    monkeypatch.setitem(sys.modules, "flash_attn_npu_3", NS(__path__=[]))
    monkeypatch.setitem(sys.modules, "flash_attn_npu_3.custom_mask", module)
    return module


@pytest.fixture
def resolve_backend(selection, fa3_mask_module):
    selection.config.additional_config = {"tree_spec_config": {"budget": 16}}
    namespace = {
        "torch": torch,
        "tree_spec_enabled": tree_spec_enabled,
        "get_current_hardware_profile": lambda: selection.profiles.get_hardware_profile(selection.device),
        "HardwareCapability": selection.profiles.HardwareCapability,
        "util": NS(find_spec=lambda _: object() if selection.installed else None),
    }
    fa3_helpers.execute_nodes(
        fa3_helpers.ROOT / "vllm_ascend/attention/backend_selector.py",
        {"_resolve_tree_fa3_backend", "_validate_fa3_common_constraints", "_validate_fa3_global_constraints"},
        namespace,
    )
    return lambda backend: namespace["_resolve_tree_fa3_backend"](backend, selection.selector)


@pytest.mark.parametrize(
    "backend",
    [
        "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
        "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend",
    ],
)
def test_tree_decoder_requires_mask_aware_backend(resolve_backend, selection, backend):
    assert resolve_backend(backend).endswith(".fa3_tree.AscendTreeDraftFA3AttentionBackend")
    selection.selector.attn_type = "encoder"
    assert resolve_backend(backend) == backend
    selection.selector.attn_type = "decoder"
    selection.config.additional_config.clear()
    assert resolve_backend(backend) == backend


@pytest.mark.parametrize("fault", ["package", "submodule", "mask", "use_pcp", "use_dcp", "dtype", "kv_cache_dtype"])
def test_tree_decoder_cannot_fall_back(resolve_backend, selection, fa3_mask_module, monkeypatch, fault):
    if fault == "package":
        selection.installed = False
    elif fault == "submodule":
        monkeypatch.setitem(sys.modules, "flash_attn_npu_3.custom_mask", None)
    elif fault == "mask":
        fa3_mask_module.fa3_custom_mask = None
    else:
        setattr(selection.selector, fault, {"dtype": torch.float32, "kv_cache_dtype": "int8"}.get(fault, True))
    with pytest.raises(ValueError, match="MegaTree requires"):
        resolve_backend("vllm_ascend.attention.attention_v1.AscendAttentionBackend")


def _fill_mask_cpu(block, parents, roots, *, causal):
    # Stand in for just the Triton launch. Check the builder's request slices,
    # prefix lengths and mask mode independently of the device implementation.
    root = int(roots[0])
    rows = block[0, 0]
    rows.fill_(1)
    rows[:, : root + 1] = 0
    for q in range(1, len(rows)):
        if causal:
            rows[q, : root + q + 1] = 0
        else:
            node = q
            while node:
                rows[q, root + node] = 0
                node = int(parents[0, node - 1])


@pytest.fixture
def tree_fa3(fa3):
    namespace = fa3.AscendFlashAttentionMetadataBuilder.build.__globals__
    namespace.update(TreeShape=TreeShape, align_up=align_up, fill_tree_attention_mask_triton=_fill_mask_cpu)
    fa3_helpers.execute_nodes(
        fa3_helpers.ROOT / "vllm_ascend/attention/tree_attention/fa3_tree.py",
        {
            "_is_draft_loader",
            "AscendTreeDraftFA3AttentionBackend",
            "AscendTreeDraftFA3AttentionImpl",
            "AscendTreeDraftFA3AttentionMetadata",
            "AscendTreeDraftFA3AttentionMetadataBuilder",
            "AscendTreeVerifyFA3AttentionImpl",
            "AscendTreeVerifyFA3AttentionMetadataBuilder",
        },
        namespace,
    )
    fa3.get_scheduler_metadata.side_effect = lambda **kwargs: torch.arange(8, dtype=torch.int32)
    return fa3


def test_tree_target_scopes_custom_mask_to_verification(tree_fa3, fa3_mask_module, monkeypatch):
    monkeypatch.setattr(tree_fa3.AscendFlashAttentionImpl, "forward", lambda *args: fa3_mask_module.active_mask)
    impl = tree_fa3.AscendTreeVerifyFA3AttentionImpl(4, 128, 0.1, num_kv_heads=1)
    mask = torch.eye(2, dtype=torch.int8)
    assert impl.forward(None, None, None, None, None, NS(fa3_tree_mask=mask)) is mask
    assert fa3_mask_module.active_mask is None


def test_tree_draft_replay_refreshes_only_active_tiling(tree_fa3):
    namespace = fa3_helpers.execute_nodes(
        fa3_helpers.ROOT / "vllm_ascend/worker/v2/spec_decode/tree/speculator.py",
        {"AscendDFlash2TreeSpeculator"},
        {"AscendDFlashSpeculator": object, "CUDAGraphMode": NS(NONE=None)},
    )
    builder = object.__new__(tree_fa3.AscendTreeDraftFA3AttentionMetadataBuilder)
    builder.use_graph_buffers = True
    builder.max_num_reqs = 4
    builder.scheduler_specs = [0]
    builder.scheduler_buffers = {}
    builder._compute_tiling = Mock(side_effect=lambda spec, size, offsets, lengths, *args: lengths.clone())
    group = NS(supports_draft_decode_metadata_update=True, get_metadata_builder=lambda: builder)
    draft = object.__new__(namespace["AscendDFlash2TreeSpeculator"])
    draft.attn_groups = [[group]]
    draft._store_hidden_states = draft.prepare_context_anchor = draft._precompute_context_kv = Mock()
    inputs = {size: _common([16] * size) for size in (1, 4)}
    captured = {size: builder.build(0, batch).scheduler_metadata[0] for size, batch in inputs.items()}
    addresses = {size: buf.data_ptr() for size, buf in captured.items()}
    for size in (4, 1, 4):
        batch = inputs[size]
        batch.num_tokens = batch.num_actual_tokens
        batch.seq_lens.add_(1)
        builder._compute_tiling.reset_mock()
        draft._prepare_graph_replay(batch, size, None, None, None, False)
        # DFlash.propose builds the active batch immediately before replay.
        active = builder.build(0, batch).scheduler_metadata[0]
        assert builder._compute_tiling.call_count == 1
        assert active.data_ptr() == addresses[size]
        torch.testing.assert_close(captured[size], batch.seq_lens)


@pytest.mark.parametrize("draft", [False, True])
def test_tree_loader_selects_builder_and_impl(tree_fa3, monkeypatch, draft):
    tag = "dflash_head" if draft else "backbone"
    monkeypatch.setitem(sys.modules, "vllm.compilation", NS(backends=NS(model_tag=tag)))
    backend = tree_fa3.AscendTreeDraftFA3AttentionBackend
    prefix = "AscendTreeDraftFA3" if draft else "AscendTreeVerifyFA3"
    assert backend.get_builder_cls() is getattr(tree_fa3, prefix + "AttentionMetadataBuilder")
    assert backend.get_impl_cls() is getattr(tree_fa3, prefix + "AttentionImpl")


def _builder(fa3):
    config = NS(
        parallel_config=NS(prefill_context_parallel_size=1),
        speculative_config=NS(num_speculative_tokens=15),
        scheduler_config=NS(max_num_seqs=2, max_num_batched_tokens=128),
        compilation_config=NS(cudagraph_capture_sizes=[], cudagraph_mode="full_decode_only"),
        model_config=NS(max_model_len=123),
        additional_config={"tree_spec_config": {"budget": 16}},
    )
    builder = fa3.AscendTreeVerifyFA3AttentionMetadataBuilder(NS(block_size=128), [], config, torch.device("cpu"))
    builder.scheduler_specs = {(32, 4, 128, torch.bfloat16, 0.1, 0.0, None)}
    return builder


def _common(widths, verify=None):
    offsets = torch.tensor([0, *widths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    common = NS(
        num_reqs=len(widths),
        num_actual_tokens=sum(widths),
        num_input_tokens=sum(widths),
        query_start_loc=offsets,
        query_start_loc_cpu=offsets,
        seq_lens=torch.tensor(widths, dtype=torch.int32) + 2,
        seq_lens_cpu_upper_bound=torch.tensor(widths, dtype=torch.int32) + 2,
        block_table_tensor=torch.zeros(len(widths), 1, dtype=torch.int32),
        slot_mapping=torch.arange(sum(widths), dtype=torch.int32),
        max_query_len=max(widths),
        causal=True,
        pcp_partitioned=False,
        for_cudagraph_capture=verify is None,
        tree_verify_mask_cpu=None if verify is None else torch.tensor(verify),
        spec_tree_parents=None if verify is None else torch.zeros((len(verify), 16), dtype=torch.int32),
    )
    common.replace = lambda **kwargs: NS(**(vars(common) | kwargs))
    return common


@pytest.mark.parametrize("width", [1, 3, 17, 65])
def test_non_verification_stays_causal_even_with_parents(tree_fa3, width):
    metadata = _builder(tree_fa3).build(0, _common([width], [False]))
    assert metadata.causal
    assert getattr(metadata, "fa3_tree_mask", None) is None


def test_mixed_long_prefill_and_truncated_verification(tree_fa3):
    builder = _builder(tree_fa3)
    common = _common([65, 3], [False, True])
    metadata = builder.build(0, common)
    assert not metadata.causal
    mask = metadata.fa3_tree_mask
    assert mask.shape == (68, 128)
    expected = torch.arange(128) > torch.arange(65)[:, None] + 2
    assert torch.equal(mask[:65], expected.to(torch.int8))
    assert mask[65:, :6].tolist() == [[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 1]]
    assert mask[65:, 6:].all()


def test_target_graph_retains_mask_and_tiling_across_builds(tree_fa3):
    first, second = _builder(tree_fa3), _builder(tree_fa3)
    common = _common([17, 17])
    capture = first.build_for_cudagraph_capture(common)
    assert not capture.causal and capture.max_query_len == 17
    address = capture.fa3_tree_mask.data_ptr()
    tiling = next(iter(capture.scheduler_metadata.values())).data_ptr()
    other = second.build_for_cudagraph_capture(common)
    assert other.fa3_tree_mask.data_ptr() != address
    assert first.build_for_cudagraph_capture(_common([17])).fa3_tree_mask.data_ptr() == address
    assert first.build(0, _common([65, 3], [False, True])).fa3_tree_mask.data_ptr() != address

    common.for_cudagraph_capture = False
    common.num_actual_tokens = 17
    common.tree_verify_mask_cpu = torch.tensor([True])
    common.spec_tree_parents = torch.zeros((1, 16), dtype=torch.int32)
    common.spec_tree_parents[0, 1] = 1
    replay = first.build(0, common)
    assert replay.fa3_tree_mask.data_ptr() == address
    assert next(iter(replay.scheduler_metadata.values())).data_ptr() == tiling
    assert capture.fa3_tree_mask[2, 3] == 0
    assert other.fa3_tree_mask[2, 3] == 1
    assert capture.fa3_tree_mask[17:].all()
