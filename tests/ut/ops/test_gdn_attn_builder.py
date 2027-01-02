# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, is_dataclass, replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch, sentinel

import pytest
import torch
from vllm.config import ParallelConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointMetadata
from vllm.third_party.flash_linear_attention.ops import index as _fla_index
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend, GDNAttentionMetadataBuilder
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.spec_decode import adaptive_verification
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend._310p.attention.gdn_attn_builder_310 import (
    AscendGDNAttentionBackend310,
    GDNAttentionMetadataBuilder310,
)
from vllm_ascend.attention import gdn as ascend_gdn
from vllm_ascend.attention import gdn_attn_builder as ascend_gdn_attn_builder
from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
from vllm_ascend.attention.gdn_attn_builder import (
    AscendGDNAttentionBackend,
    AscendGDNAttentionMetadataBuilder,
    AscendGDNFusedAttentionBackend,
    AscendGDNHostMetadataBackend,
    AscendGDNHostMetadataBuilder,
    AscendGDNPCPBackend,
    AscendGDNPCPHostMetadataBuilder,
    AscendGDNPCPMetadataBuilder,
)
from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
from vllm_ascend.core.kv_cache_compat import LegacyMambaSpec
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm5next.kda import Glm5NextGDNHostMetadataBuilder
from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder
from vllm_ascend.models.kimi_k3.recoverssm_metadata import AscendKimiKDARecoverSSMMetadataBuilder
from vllm_ascend.ops.kimi_kda import KimiKDAHostMetadataBuilder
from vllm_ascend.ops.triton.fla import utils as fla_utils
from vllm_ascend.ops.triton.fla.utils import (
    prepare_chunk_indices as runtime_prepare_chunk_indices,
)
from vllm_ascend.ops.triton.fla.utils import (
    prepare_chunk_offsets as runtime_prepare_chunk_offsets,
)
from vllm_ascend.ops.triton.fla.utils import (
    prepare_final_chunk_indices as runtime_prepare_final_chunk_indices,
)
from vllm_ascend.ops.triton.fla.utils import (
    prepare_update_chunk_offsets as runtime_prepare_update_chunk_offsets,
)
from vllm_ascend.ops.triton.mamba import cached_decode as cached_decode_module


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("pcp_size,pcp_rank", [(1, 0), (2, 0), (2, 1)])
@pytest.mark.parametrize("has_initial", [[False], [True], [False, False], [True, False, True]])
def test_prefill_preserves_request_convolution_history(monkeypatch, builder_cls, pcp_size, pcp_rank, has_initial):
    builder = builder_cls.__new__(builder_cls)
    builder.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size))
    monkeypatch.setattr(ascend_gdn_attn_builder, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=pcp_rank))
    num_decodes = int(len(has_initial) == 3)
    starts = torch.arange(len(has_initial) + 1, dtype=torch.int32) * 4
    initial = torch.tensor(has_initial)
    metadata = SimpleNamespace(
        num_prefills=len(has_initial) - num_decodes,
        non_spec_query_start_loc=starts,
        prefill_query_start_loc=starts[num_decodes:] - starts[num_decodes],
        has_initial_state=initial,
    )

    builder._attach_non_spec_prefill_metadata(metadata, object(), torch.arange(len(has_initial)))

    # Fresh requests ignore reused cache blocks on every rank. Continuations
    # and mixed decode rows must retain their actual request history.
    conv = metadata.non_spec_prefill_metadata.causal_conv1d
    torch.testing.assert_close(conv.initial_state_mode, torch.tensor(has_initial))
    torch.testing.assert_close(initial, torch.tensor(has_initial))


@pytest.mark.parametrize(
    "values",
    [[], [False], [True], [False] * 8, [True] * 8, [True, False, True, False, False, True]],
)
@pytest.mark.parametrize("strided", [False, True])
def test_stable_argsort_boolean_partition(values, strided):
    mask = torch.tensor(values, dtype=torch.bool)
    if strided:
        mask = torch.stack((mask, mask), dim=1)[:, 0]
    expected = sorted(range(len(values)), key=values.__getitem__)

    with patch.object(ascend_gdn_attn_builder.torch, "argsort", wraps=torch.argsort) as argsort:
        indices = ascend_gdn_attn_builder._stable_argsort_for_npu(mask)

    assert indices.tolist() == expected
    assert indices.dtype == torch.int64
    # Stable ordering alone also passes with the old AiCPU fallback. Check the
    # dispatch dtype to prevent reintroducing integer sorting for boolean masks.
    assert argsort.call_args.args[0].dtype == torch.float32
    assert argsort.call_args.kwargs["stable"] is True


def test_stable_argsort_preserves_integer_precision():
    # These distinct integers collapse to the same float32 value. Only boolean
    # masks may be cast; other callers must retain their original precision.
    values = torch.tensor([2**40 + 1, 2**40, 2**40 + 1], dtype=torch.int64)
    indices = ascend_gdn_attn_builder._stable_argsort_for_npu(values)
    assert indices.tolist() == [1, 0, 2]


@pytest.mark.parametrize(
    "values",
    [[], [False], [True], [False] * 8, [True] * 8, [True, False, True, False, False, True]],
)
@pytest.mark.parametrize("strided", [False, True])
def test_sort_free_binary_partition_matches_stable_argsort(values, strided):
    mask = torch.tensor(values, dtype=torch.bool)
    if strided:
        mask = torch.stack((mask, mask), dim=1)[:, 0]
    ref_index = ascend_gdn_attn_builder._stable_argsort_for_npu(mask)

    for num_non_spec in range(len(values) + 1):
        with patch.object(ascend_gdn_attn_builder.torch, "argsort") as argsort:
            got_non_spec, got_spec = ascend_gdn_attn_builder._sort_free_binary_partition(mask, num_non_spec)
        argsort.assert_not_called()
        assert torch.equal(got_non_spec, ref_index[:num_non_spec])
        assert torch.equal(got_spec, ref_index[num_non_spec:])
        assert got_non_spec.dtype == torch.int64
        assert got_spec.dtype == torch.int64


def test_sort_free_binary_partition_random_and_block_boundaries():
    generator = torch.Generator().manual_seed(20261229)
    for n in (1, 7, 64, 639, 640, 641, 1280):
        mask = torch.rand(n, generator=generator) < 0.4
        ref_index = ascend_gdn_attn_builder._stable_argsort_for_npu(mask)
        exact_non_spec = int((~mask).sum().item())
        for num_non_spec in {exact_non_spec, max(0, exact_non_spec - 1), min(n, exact_non_spec + 1)}:
            got_non_spec, got_spec = ascend_gdn_attn_builder._sort_free_binary_partition(mask, num_non_spec)
            assert torch.equal(got_non_spec, ref_index[:num_non_spec])
            assert torch.equal(got_spec, ref_index[num_non_spec:])


def test_sort_free_binary_partition_handles_int_mask():
    bool_mask = torch.tensor([False, True, False, True, False], dtype=torch.bool)
    int_mask = bool_mask.to(torch.int64)
    ref_index = ascend_gdn_attn_builder._stable_argsort_for_npu(bool_mask)
    got_non_spec, got_spec = ascend_gdn_attn_builder._sort_free_binary_partition(int_mask, 3)
    assert torch.equal(got_non_spec, ref_index[:3])
    assert torch.equal(got_spec, ref_index[3:])


def test_sort_free_binary_partition_fast_path_skips_torch_cat():
    mask = torch.tensor([False, True, False, True, False, True], dtype=torch.bool)
    ref_index = ascend_gdn_attn_builder._stable_argsort_for_npu(mask)

    with patch.object(ascend_gdn_attn_builder.torch, "cat", wraps=torch.cat) as cat_mock:
        got_non_spec, got_spec = ascend_gdn_attn_builder._sort_free_binary_partition(mask, 3)
    cat_mock.assert_not_called()
    assert torch.equal(got_non_spec, ref_index[:3])
    assert torch.equal(got_spec, ref_index[3:])

    with patch.object(ascend_gdn_attn_builder.torch, "cat", wraps=torch.cat) as cat_mock:
        got_pad_non_spec, got_pad_spec = ascend_gdn_attn_builder._sort_free_binary_partition(mask, 4)
    cat_mock.assert_called_once()
    assert torch.equal(got_pad_non_spec, ref_index[:4])
    assert torch.equal(got_pad_spec, ref_index[4:])


def test_sort_free_binary_partition_single_non_blocking_copy_to_target_device():
    mask = torch.tensor([False, True, False, True, False, True], dtype=torch.bool)
    target_device = torch.device("meta")
    orig_cat = torch.cat
    to_calls: list[tuple[Any, Any]] = []

    class _SpyTensor:
        def __init__(self, inner: torch.Tensor) -> None:
            self._inner = inner
            self.device = inner.device

        def to(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            to_calls.append((kwargs.get("device"), kwargs.get("non_blocking")))
            return self._inner.to(*args, **kwargs)

    with patch.object(
        ascend_gdn_attn_builder.torch,
        "cat",
        side_effect=lambda tensors, *args, **kwargs: _SpyTensor(orig_cat(tensors, *args, **kwargs)),
    ):
        got_non_spec, got_spec = ascend_gdn_attn_builder._sort_free_binary_partition(mask, 3, device=target_device)

    assert to_calls == [(target_device, True)]
    assert got_non_spec.device == target_device
    assert got_spec.device == target_device
    assert got_non_spec.shape == (3,)
    assert got_spec.shape == (3,)
    assert got_non_spec.dtype == torch.int64
    assert got_spec.dtype == torch.int64


def _assert_reused_gdn_metadata_matches(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected)
    elif is_dataclass(expected):
        for name, value in vars(expected).items():
            _assert_reused_gdn_metadata_matches(getattr(actual, name), value)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    "builder_cls",
    [
        AscendGDNAttentionMetadataBuilder,
        AscendGDNHostMetadataBuilder,
        KimiKDAHostMetadataBuilder,
        Glm5NextGDNHostMetadataBuilder,
    ],
)
@pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
@pytest.mark.parametrize(
    ("seq_lens", "query_lens", "draft_tokens", "full_graph"),
    [
        ([50, 35], [1, 1], None, False),
        ([9, 70], [9, 6], None, False),
        ([32, 12], [1, 12], None, False),
        ([24, 48], [4, 4], [3, 3], False),
        ([24, 48, 8], [4, 7, 1], [3, -1, -1], False),
        ([17, 34, 24], [5, 1, 3], [-1, 0, 2], False),  # Prefill, zero draft, then MTP.
        ([24, 48], [1, 1], [0, 0], False),
        ([24, 48, 0, 0], [4, 4, 0, 0], [3, 3, -1, -1], True),
        ([24, 48, 0, 0], [1, 1, 0, 0], [0, 0, -1, -1], True),
    ],
)
def test_rebind_gdn_group_matches_full_build(
    builder_cls, mamba_cache_mode, seq_lens, query_lens, draft_tokens, full_graph
):
    device = torch.device("cpu")
    common = create_common_attn_metadata(BatchSpec(seq_lens, query_lens), 16, device)
    common.block_table_tensor = torch.arange(len(seq_lens) * 16, dtype=torch.int32).view(-1, 16)
    other_table = common.block_table_tensor + 1000
    other_common = common.replace(block_table_tensor=other_table)
    builders = [
        _make_builder(
            device=device,
            num_heads=32,
            num_speculative_tokens=3 if draft_tokens is not None else 0,
            builder_cls=builder_cls,
            mamba_cache_mode=mamba_cache_mode,
            num_speculative_blocks=3 if draft_tokens is not None else 0,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY if full_graph else CUDAGraphMode.NONE,
        )
        for _ in range(3)
    ]
    kwargs = dict(
        num_decode_draft_tokens_cpu=None if draft_tokens is None else torch.tensor(draft_tokens, dtype=torch.int32),
        num_accepted_tokens=None if draft_tokens is None else torch.ones(len(seq_lens), dtype=torch.int32),
        num_actual_reqs=2 if full_graph else len(seq_lens),
    )
    source = builders[0].build(0, common, **kwargs)
    expected = builders[2].build(0, other_common, **kwargs)
    source_states = {
        name: getattr(source, name).clone()
        for name in ("spec_state_indices_tensor", "non_spec_state_indices_tensor")
        if getattr(source, name) is not None
    }
    with (
        patch.object(builders[1], "build", side_effect=AssertionError("Must reuse request metadata")),
        patch.object(builders[1], "_copy_sequence_indices_to_device", side_effect=AssertionError("Must reuse indices")),
        patch.object(
            ascend_gdn_attn_builder, "_build_actual_seq_lengths", side_effect=AssertionError("Must reuse lengths")
        ),
    ):
        glm = builder_cls is Glm5NextGDNHostMetadataBuilder
        updates: list | None = [] if glm or builder_cls is KimiKDAHostMetadataBuilder else None
        actual = builders[1].update_block_table(
            source,
            other_table,
            common.slot_mapping,
            graph_state_updates=updates,
            conv_index_updates=[] if glm else None,
            defer_finalize=glm,
        )
        if updates is not None:
            if glm:
                updates.append(lambda: builders[1].finalize_followers([(builders[1], actual)]))
            builders[0].graph_state_updater.apply(updates)
    _assert_reused_gdn_metadata_matches(actual, expected)
    assert actual is not source
    if source.num_prefills:
        assert actual.non_spec_prefill_metadata.chunk is source.non_spec_prefill_metadata.chunk
    if builder_cls is KimiKDAHostMetadataBuilder and source.num_spec_decodes:
        indices = actual.spec_decode_metadata.spec_causal_conv1d.cache_indices
        assert torch.equal(indices, actual.spec_state_indices_tensor[:, 0])
    for name, states in source_states.items():
        torch.testing.assert_close(getattr(source, name), states)
    assert actual.non_spec_query_start_loc is source.non_spec_query_start_loc
    for name in ("spec_token_indx", "non_spec_token_indx", "spec_query_start_loc", "num_accepted_tokens"):
        value = getattr(actual, name)
        assert value is getattr(source, name)
    for name in ("spec_decode_metadata", "non_spec_decode_metadata"):
        descriptor = getattr(actual, name)
        if descriptor is not None:
            lengths = descriptor.actual_seq_lengths
            assert lengths is getattr(source, name).actual_seq_lengths


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_batched_update_preserves_spec_descriptor_policy(builder_cls, mamba_cache_mode, adaptive):
    device = torch.device("cpu")
    builder_kwargs = dict(
        device=device,
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        builder_cls=builder_cls,
        mamba_cache_mode=mamba_cache_mode,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        enable_adaptive_verification=adaptive,
    )
    source_builder, reuser, reference = (_make_builder(**builder_kwargs) for _ in range(3))
    common = create_common_attn_metadata(BatchSpec([24, 48], [4, 4]), 16, device)
    common.block_table_tensor = torch.arange(32, dtype=torch.int32).view(2, 16) + 1
    other_table = common.block_table_tensor + 1000
    other_common = common.replace(block_table_tensor=other_table)
    accepted = torch.ones(2, dtype=torch.int32)
    drafts = torch.full((2,), 3, dtype=torch.int32)

    source = source_builder.build(0, common, accepted, drafts)
    expected = reference.build(0, other_common, accepted, drafts)
    updates: list = []
    actual = reuser.update_block_table(source, other_table, graph_state_updates=updates)
    reuser.graph_state_updater.apply(updates)

    _assert_reused_gdn_metadata_matches(actual, expected)
    assert actual.spec_decode_metadata.use_upstream_conv == expected.spec_decode_metadata.use_upstream_conv
    assert actual.spec_decode_metadata.use_upstream_recurrent == expected.spec_decode_metadata.use_upstream_recurrent
    if expected.spec_decode_metadata.actual_seq_lengths is None:
        assert actual.spec_decode_metadata.actual_seq_lengths is None


def test_materialize_cached_spec_decode_preserves_descriptor_policy(monkeypatch):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        enable_adaptive_verification=True,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    common = create_common_attn_metadata(BatchSpec([24, 48], [4, 4]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(32, dtype=torch.int32).view(2, 16) + 1
    accepted = torch.ones(2, dtype=torch.int32)
    drafts = torch.full((2,), 3, dtype=torch.int32)
    template = builder.build(0, common, accepted, drafts)
    assert template.spec_decode_metadata.use_upstream_conv
    assert template.spec_decode_metadata.use_upstream_recurrent
    assert template.spec_decode_metadata.actual_seq_lengths is None

    monkeypatch.setattr(cached_decode_module, "materialize_cached_gdn_decode", lambda *args, **kwargs: None)
    builder._materialize_cached_spec_decode(template, graph_request_count=2)

    spec = template.spec_decode_metadata
    assert spec.use_upstream_conv and spec.use_upstream_recurrent
    assert spec.actual_seq_lengths is None
    assert spec.spec_causal_conv1d.query_start_loc.data_ptr() == builder.spec_query_start_loc.data_ptr()
    assert spec.spec_causal_conv1d.cache_indices.data_ptr() == builder.spec_state_indices_tensor.data_ptr()


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("precomputed", [False, True])
def test_empty_align_batch_skips_gather_on_build_and_update(builder_cls, num_spec, precomputed):
    device = torch.device("cpu")
    empty = torch.empty(0, dtype=torch.int32)
    query = torch.zeros(1, dtype=torch.int32)
    table = torch.empty((0, 16), dtype=torch.int32)
    common = AscendCommonAttentionMetadata(
        query_start_loc=query,
        query_start_loc_cpu=query,
        seq_lens=empty,
        _seq_lens_cpu=empty,
        seq_lens_cpu=empty,
        seq_lens_cpu_upper_bound=empty,
        _num_computed_tokens_cpu=empty,
        num_computed_tokens_cpu=empty,
        num_reqs=0,
        num_actual_tokens=0,
        max_query_len=0,
        max_seq_len=0,
        block_table_tensor=table,
        slot_mapping=torch.empty(0, dtype=torch.int64),
        is_prefilling=torch.empty(0, dtype=torch.bool),
    )
    owner, other = [
        _make_builder(
            device=device,
            num_heads=32,
            num_speculative_tokens=num_spec,
            num_speculative_blocks=num_spec,
            builder_cls=builder_cls,
            mamba_cache_mode="align",
        )
        for _ in range(2)
    ]
    if precomputed:
        for builder in (owner, other):
            builder.mamba_aligned_state_indices = torch.empty((0, num_spec + 1), dtype=torch.int32)
    kwargs = dict(
        num_decode_draft_tokens_cpu=empty if num_spec else None,
        num_accepted_tokens=empty if num_spec else None,
        num_actual_reqs=0,
    )
    # The upstream helper accepts empty tensors; V2 should avoid launching its
    # arithmetic/gather operations when the output is already known to be empty.
    expected_table = owner._get_mamba_block_table(table, empty, "align")
    assert expected_table.shape == (0, num_spec + 1)
    with patch.object(
        ascend_gdn_attn_builder, "mamba_get_block_table_tensor", side_effect=AssertionError("Skip empty gather")
    ):
        source = owner.build(0, common, **kwargs)
        updated = other.update_block_table(source, table, common.slot_mapping)
    _assert_reused_gdn_metadata_matches(updated, source)
    assert updated is not source
    assert updated.non_spec_state_indices_tensor.shape == (0,)
    assert updated.non_spec_query_start_loc is source.non_spec_query_start_loc
    assert updated.non_spec_decode_metadata is None
    assert updated.non_spec_prefill_metadata is None


@pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
def test_batched_spec_group_reuses_view_with_current_table(mamba_cache_mode):
    draft_count = 3
    owner, other, reference = [
        _make_builder(
            device=torch.device("cpu"),
            num_heads=32,
            num_speculative_tokens=3,
            num_speculative_blocks=3,
            mamba_cache_mode=mamba_cache_mode,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        )
        for _ in range(3)
    ]
    width = draft_count + 1
    previous_view = None
    for step, (count, graph_rows) in enumerate([(2, 4), (1, 4), (2, 3), (1, 3), (3, 4)]):
        common = create_common_attn_metadata(
            BatchSpec([32] * count + [0] * (graph_rows - count), [width] * count + [0] * (graph_rows - count)),
            16,
            torch.device("cpu"),
        )
        common.block_table_tensor = torch.arange(graph_rows * 16, dtype=torch.int32).view(graph_rows, 16)
        drafts = torch.tensor([draft_count] * count + [-1] * (graph_rows - count), dtype=torch.int32)
        accepted = torch.full((graph_rows,), step % width + 1, dtype=torch.int32)
        source = owner.build(0, common, accepted, drafts, num_actual_reqs=count)
        table = common.block_table_tensor + 1000 * (step + 1)
        if mamba_cache_mode == "align":
            # vLLM #58737 asserts block_table rows match seq_lens rows; the
            # unpadded batch keeps padded rows, so pass only real request rows.
            other.mamba_aligned_state_indices = other._get_mamba_block_table(
                table[: source.gdn_seq_lens.shape[0]], source.gdn_seq_lens, "align"
            )
        expected = reference.update_block_table(source, table)
        other.spec_state_indices_tensor.fill_(-99)
        updates: list = []
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = other.update_block_table(source, table, graph_state_updates=updates)
        # Cached destinations and full source tables need no per-group slices.
        if previous_view is not None and previous_view.size(0) == graph_rows:
            assert actual.spec_state_indices_tensor is previous_view
            assert not any(event.key == "aten::slice" for event in profile.key_averages())
        previous_view = actual.spec_state_indices_tensor
        assert updates[0][0] is (other.mamba_aligned_state_indices if mamba_cache_mode == "align" else table)
        owner.graph_state_updater.apply(updates)
        _assert_reused_gdn_metadata_matches(actual, expected)
        assert actual.spec_decode_metadata.spec_causal_conv1d.cache_indices is actual.spec_state_indices_tensor
        assert actual.spec_decode_metadata.actual_seq_lengths is source.spec_decode_metadata.actual_seq_lengths
        assert actual.spec_decode_metadata is not source.spec_decode_metadata
        assert torch.all(actual.spec_state_indices_tensor[count:] == owner._SPEC_GRAPH_PAD_SLOT_ID)


def test_kda_spec_conv_finalize_accepts_equivalent_views():
    builder = _make_builder(
        device=torch.device("cpu"), num_heads=32, builder_cls=KimiKDAHostMetadataBuilder, num_speculative_tokens=3
    )
    builder._ensure_conv_index_buffers()
    view = builder._queue_spec_conv_indices([], [], 2)
    conv = SimpleNamespace(cache_indices=view.view_as(view))
    metadata = SimpleNamespace(
        num_prefills=0, num_spec_decodes=2, spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=conv)
    )
    assert not builder._requires_post_update_finalize(metadata)

    states = builder.spec_state_indices_tensor[:2]
    for indices in (states, states[:, 0]):
        conv.cache_indices = indices
        assert builder._requires_post_update_finalize(metadata)


@pytest.mark.parametrize("draft_count", [None, 0, 3])
@pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, KimiKDAHostMetadataBuilder])
def test_batched_gdn_graph_updates_match_individual_group_updates(draft_count, mamba_cache_mode, builder_cls):
    builders = [
        _make_builder(
            builder_cls=builder_cls,
            device=torch.device("cpu"),
            num_heads=32,
            num_speculative_tokens=3,
            num_speculative_blocks=3,
            mamba_cache_mode=mamba_cache_mode,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        )
        for _ in range(25)
    ]
    use_conv = builder_cls is KimiKDAHostMetadataBuilder
    owner, reference, *others = builders
    captured_conv = None
    addresses = [(b.spec_state_indices_tensor.data_ptr(), b.non_spec_state_indices_tensor.data_ptr()) for b in others]
    width = 1 if draft_count is None else draft_count + 1
    for step, count in enumerate([4, 2, 1, 0, 4]):
        common = create_common_attn_metadata(
            BatchSpec([32] * count + [0] * (4 - count), [width] * count + [0] * (4 - count)),
            16,
            torch.device("cpu"),
        )
        common.block_table_tensor = torch.arange(64, dtype=torch.int32).view(4, 16) + step * 10000
        drafts = None if draft_count is None else torch.tensor([draft_count] * count + [-1] * (4 - count))
        accepted = torch.full((4,), 2, dtype=torch.int32) if drafts is not None else None
        source = owner.build(0, common, accepted, drafts, num_actual_reqs=count)
        updates: list = []
        conv_updates: list = []
        actual: list = []
        for i, other in enumerate(others):
            other.spec_state_indices_tensor.fill_(-99)
            other.non_spec_state_indices_tensor.fill_(-99)
            table = common.block_table_tensor + (i + 1) * 100
            actual.append(
                other.update_block_table(source, table, graph_state_updates=updates, conv_index_updates=conv_updates)
            )
            assert torch.all(other.spec_state_indices_tensor == -99)
            assert torch.all(other.non_spec_state_indices_tensor == -99)
        assert sum(callable(update) for update in updates) == int(use_conv)
        assert len(updates) == len(others) + int(use_conv)
        assert len(conv_updates) == (len(others) if use_conv else 0)
        owner.graph_state_updater.apply(updates)
        if use_conv and step == 0 and draft_count is not None:
            captured_conv = [m.spec_decode_metadata.spec_causal_conv1d.cache_indices for m in actual]
        for i, (other, metadata) in enumerate(zip(others, actual)):
            # Separate storage prevents the reference from overwriting and
            # concealing an incorrect batched write.
            expected = reference.update_block_table(source, common.block_table_tensor + (i + 1) * 100)
            _assert_reused_gdn_metadata_matches(metadata, expected)
            if count == 0 or draft_count is None:
                assert torch.all(other.spec_state_indices_tensor[:4] == PAD_SLOT_ID)
            if captured_conv is not None:
                torch.testing.assert_close(captured_conv[i], other.spec_state_indices_tensor[:4, 0])
                if count:
                    conv = metadata.spec_decode_metadata.spec_causal_conv1d.cache_indices
                    assert conv.is_contiguous() and conv.data_ptr() == captured_conv[i].data_ptr()
        assert addresses == [
            (b.spec_state_indices_tensor.data_ptr(), b.non_spec_state_indices_tensor.data_ptr()) for b in others
        ]


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
@pytest.mark.parametrize("spec", [False, True])
def test_shared_gdn_graph_inputs_refresh_without_repeated_public_staging(builder_cls, mamba_cache_mode, spec):
    device = torch.device("cpu")
    builders = [
        _make_builder(
            device=device,
            num_heads=32,
            num_speculative_tokens=3,
            num_speculative_blocks=3,
            builder_cls=builder_cls,
            mamba_cache_mode=mamba_cache_mode,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        )
        for _ in range(2)
    ]
    owner, other = builders
    width = 4 if spec else 1
    captured = None
    for step, count in enumerate([4, 2, 1, 4, 0]):
        common = create_common_attn_metadata(
            BatchSpec([32] * count + [0] * (4 - count), [width] * count + [0] * (4 - count)), 16, device
        )
        common.block_table_tensor = torch.arange(64, dtype=torch.int32).view(4, 16) + step * 200
        drafts = torch.tensor([3 if spec else -1] * count + [-1] * (4 - count), dtype=torch.int32)
        source = owner.build(0, common, torch.full((4,), step + 1, dtype=torch.int32), drafts, num_actual_reqs=count)
        with (
            patch.object(
                other, "_pad_spec_decode_metadata", side_effect=AssertionError("Common inputs already staged")
            ),
            patch.object(other, "_pad_decode_metadata", side_effect=AssertionError("Common inputs already staged")),
            patch.object(
                ascend_gdn_attn_builder, "_build_actual_seq_lengths", side_effect=AssertionError("Lengths shared")
            ),
        ):
            metadata = other.update_block_table(source, common.block_table_tensor + 1000)
        if count == 0:
            assert torch.all(other.spec_state_indices_tensor[:4] == PAD_SLOT_ID)
            assert torch.all(owner.spec_query_start_loc[:5] == 0)
            assert torch.all(owner.num_accepted_tokens[:4] == 0)
            assert torch.all(owner.spec_actual_seq_lengths[:5] == 0)
            continue
        kind = "spec_decode_metadata" if spec else "non_spec_decode_metadata"
        descriptor = getattr(metadata, kind)
        conv = descriptor.spec_causal_conv1d if spec else descriptor.causal_conv1d
        expected_query = [i * width for i in range(count + 1)] + [count * width] * (4 - count)
        assert conv.query_start_loc.tolist() == expected_query
        assert descriptor.actual_seq_lengths is getattr(source, kind).actual_seq_lengths
        assert descriptor.actual_seq_lengths.tolist() == [0] + [width] * count + [0] * (4 - count)
        if spec:
            assert metadata.num_accepted_tokens is source.num_accepted_tokens
            assert metadata.num_accepted_tokens.tolist() == [step + 1] * count + [1] * (4 - count)
        own_states = metadata.spec_state_indices_tensor if spec else metadata.non_spec_state_indices_tensor
        source_states = source.spec_state_indices_tensor if spec else source.non_spec_state_indices_tensor
        torch.testing.assert_close(own_states[:count], source_states[:count] + 1000)
        assert torch.all(own_states[count:] == NULL_BLOCK_ID)
        pointers = (
            conv.query_start_loc.data_ptr(),
            conv.cache_indices.data_ptr(),
            descriptor.actual_seq_lengths.data_ptr(),
        )
        if captured is None:
            captured = pointers
        else:
            assert pointers == captured


@pytest.mark.parametrize(
    "builder_cls, query_len, queued",
    [
        (AscendGDNAttentionMetadataBuilder, 1, False),
        (KimiKDAHostMetadataBuilder, 1, False),
        (KimiKDAHostMetadataBuilder, 1, True),
        (KimiKDAHostMetadataBuilder, 8, True),
    ],
)
def test_rebound_gdn_graph_keeps_addresses_and_clears_inactive_state(builder_cls, query_len, queued):
    device = torch.device("cpu")
    builders = [
        _make_builder(
            builder_cls=builder_cls,
            device=device,
            num_heads=32,
            num_speculative_tokens=3,
            num_speculative_blocks=3,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        )
        for _ in range(2)
    ]
    common = create_common_attn_metadata(BatchSpec([24, 48, 0, 0], [4, 4, 0, 0]), 16, device)
    common.block_table_tensor = torch.arange(16, dtype=torch.int32).view(4, 4)
    drafts = torch.tensor([3, 3, -1, -1], dtype=torch.int32)
    accepted = torch.ones(4, dtype=torch.int32)
    source = builders[0].build(0, common, accepted, drafts, num_actual_reqs=2)
    captured = builders[1].update_block_table(source, common.block_table_tensor + 100)
    state_ptr = captured.spec_state_indices_tensor.data_ptr()
    query_ptr = captured.spec_query_start_loc.data_ptr()
    accepted_ptr = captured.num_accepted_tokens.data_ptr()
    lengths_ptr = captured.spec_decode_metadata.actual_seq_lengths.data_ptr()
    assert query_ptr == source.spec_query_start_loc.data_ptr()
    assert accepted_ptr == source.num_accepted_tokens.data_ptr()

    replay = create_common_attn_metadata(BatchSpec([64, 0, 0, 0], [4, 0, 0, 0]), 16, device)
    replay.block_table_tensor = common.block_table_tensor + 200
    source = builders[0].build(0, replay, accepted, torch.tensor([3, -1, -1, -1]), num_actual_reqs=1)
    rebound = builders[1].update_block_table(source, replay.block_table_tensor + 100, replay.slot_mapping)
    assert rebound.spec_state_indices_tensor.data_ptr() == state_ptr
    assert rebound.spec_query_start_loc.data_ptr() == query_ptr
    assert rebound.num_accepted_tokens.data_ptr() == accepted_ptr
    assert rebound.spec_decode_metadata.actual_seq_lengths.data_ptr() == lengths_ptr
    torch.testing.assert_close(captured.spec_query_start_loc, torch.tensor([0, 4, 4, 4, 4], dtype=torch.int32))
    torch.testing.assert_close(
        captured.spec_decode_metadata.actual_seq_lengths, torch.tensor([0, 4, 0, 0, 0], dtype=torch.int32)
    )
    assert torch.all(rebound.spec_state_indices_tensor[1:] == NULL_BLOCK_ID)
    torch.testing.assert_close(rebound.spec_state_indices_tensor[0], replay.block_table_tensor[0] + 100)

    # One live request must clear all four captured rows, including padding.
    batch = create_common_attn_metadata(BatchSpec([64, 0, 0, 0], [query_len, 0, 0, 0]), 16, device)
    batch.block_table_tensor = replay.block_table_tensor
    source = builders[0].build(0, batch, accepted, torch.full((4,), -1, dtype=torch.int32), num_actual_reqs=1)
    assert source.num_prefills == int(query_len > 1)
    conv_indices = captured.spec_decode_metadata.spec_causal_conv1d.cache_indices
    table = batch.block_table_tensor + 100
    if queued:
        updates: list = []
        builders[1].update_block_table(source, table, graph_state_updates=updates, conv_index_updates=[])
        if not source.num_prefills:
            assert conv_indices[0] == replay.block_table_tensor[0, 0] + 100
        builders[0].graph_state_updater.apply(updates)
    else:
        builders[1].update_block_table(source, table, batch.slot_mapping)
    assert torch.all(builders[1].spec_state_indices_tensor[:4] == PAD_SLOT_ID)
    assert torch.all(captured.spec_query_start_loc == 0)
    assert torch.all(captured.spec_decode_metadata.actual_seq_lengths == 0)
    assert torch.all(conv_indices == PAD_SLOT_ID)


@pytest.mark.parametrize(
    "builder_cls",
    [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder, KimiKDAHostMetadataBuilder],
)
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_gdn_block_table_reuse_requires_non_pcp_builder(builder_cls, pcp_size):
    config = _make_vllm_config(num_speculative_tokens=3)
    config.parallel_config.prefill_context_parallel_size = pcp_size
    spec = LegacyMambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,), num_speculative_blocks=3)
    with patch("vllm_ascend.ops.recurrent_pcp.get_pcp_group", return_value=SimpleNamespace(rank_in_group=0)):
        builder = builder_cls(spec, ["layer0"], config, torch.device("cpu"))
    assert builder.supports_update_block_table is (pcp_size == 1)


@pytest.mark.parametrize("hisparse_enabled", [False, True])
@pytest.mark.parametrize("pcp_size", [1, 2])
def test_glm5next_gdn_block_table_reuse_requires_hisparse_and_non_pcp(hisparse_enabled, pcp_size):
    from vllm_ascend.models.glm5next.gdn_metadata import Glm5NextGDNHostMetadataBuilder

    config = _make_vllm_config(num_speculative_tokens=3)
    config.parallel_config.prefill_context_parallel_size = pcp_size
    if hisparse_enabled:
        config.attention_config = SimpleNamespace(hisparse_config=SimpleNamespace())
    spec = LegacyMambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,), num_speculative_blocks=3)
    builder = Glm5NextGDNHostMetadataBuilder(spec, ["layer0"], config, torch.device("cpu"))
    assert builder.supports_update_block_table is (hisparse_enabled and pcp_size == 1)
    assert builder.batch_follower_finalize is (hisparse_enabled and pcp_size == 1)


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("full_graph", [False, True])
def test_zero_draft_static_decode_keeps_previous_accepted_state(builder_cls, full_graph):
    config = _make_vllm_config(
        num_speculative_tokens=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY if full_graph else CUDAGraphMode.NONE,
    )
    spec = LegacyMambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,), num_speculative_blocks=3)
    builder = builder_cls(spec, ["layer0"], config, torch.device("cpu"))
    common = create_common_attn_metadata(BatchSpec([24, 48], [1, 1]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(8, dtype=torch.int32).view(2, 4) + 100
    metadata = builder.build(0, common, torch.tensor([3, 2], dtype=torch.int32), torch.zeros(2, dtype=torch.int32))
    assert metadata.num_spec_decodes == 2
    assert metadata.num_decodes == 0
    assert metadata.spec_decode_metadata is not None
    assert metadata.num_accepted_tokens.tolist() == [3, 2]
    assert metadata.spec_state_indices_tensor[0, 2] == 102
    assert metadata.spec_state_indices_tensor[1, 1] == 105


def test_mixed_prefill_sentinels_do_not_cancel_live_drafts():
    config = _make_vllm_config(num_speculative_tokens=3)
    spec = LegacyMambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,), num_speculative_blocks=3)
    builder = AscendGDNAttentionMetadataBuilder(spec, ["layer0"], config, torch.device("cpu"))
    common = create_common_attn_metadata(BatchSpec([24, 8], [2, 8]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(8, dtype=torch.int32).view(2, 4)
    metadata = builder.build(0, common, torch.tensor([2, 1]), torch.tensor([1, -1]))
    assert metadata.num_spec_decodes == 1
    assert metadata.num_prefills == 1
    assert metadata.num_accepted_tokens.tolist() == [2]


@pytest.fixture(autouse=True)
def _patch_triton_cdiv(monkeypatch):
    if not hasattr(_fla_index.triton, "cdiv"):
        monkeypatch.setattr(
            _fla_index.triton,
            "cdiv",
            lambda a, b: (a + b - 1) // b,
            raising=False,
        )


@dataclass
class BatchSpec:
    seq_lens: list[int]
    query_lens: list[int]
    name: str = "unnamed"

    @property
    def batch_size(self) -> int:
        return len(self.seq_lens)


def create_common_attn_metadata(
    batch_spec: BatchSpec,
    block_size: int,
    device: torch.device,
) -> CommonAttentionMetadata:
    query_lens_cpu = torch.tensor(batch_spec.query_lens, dtype=torch.int32)
    query_start_loc_cpu = torch.zeros(
        batch_spec.batch_size + 1,
        dtype=torch.int32,
    )
    query_start_loc_cpu[1:] = query_lens_cpu.cumsum(0)
    query_start_loc = query_start_loc_cpu.to(device=device)
    num_tokens = sum(batch_spec.query_lens)

    seq_lens_cpu = torch.tensor(batch_spec.seq_lens, dtype=torch.int32)
    seq_lens = seq_lens_cpu.to(device=device)
    max_seq_len = int(seq_lens_cpu.max())
    context_lens = [batch_spec.seq_lens[i] - batch_spec.query_lens[i] for i in range(batch_spec.batch_size)]
    num_computed_tokens_cpu = torch.tensor(context_lens, dtype=torch.int32)
    # Mirror model_runner: is_prefilling = num_computed < num_prompt_tokens.
    # Chunked prefills still have prompt tokens beyond num_computed; decodes do not.
    num_prompt_tokens_cpu = torch.tensor(
        [
            context_lens[i] + batch_spec.query_lens[i] if batch_spec.query_lens[i] > 1 else context_lens[i]
            for i in range(batch_spec.batch_size)
        ],
        dtype=torch.int32,
    )
    is_prefilling = num_computed_tokens_cpu < num_prompt_tokens_cpu
    max_blocks = (max(batch_spec.seq_lens) + block_size - 1) // block_size
    block_table_tensor = torch.arange(
        batch_spec.batch_size * max_blocks,
        dtype=torch.int32,
        device=device,
    ).view(batch_spec.batch_size, max_blocks)
    slot_mapping = torch.arange(num_tokens, dtype=torch.int64, device=device)

    return AscendCommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        _seq_lens_cpu=seq_lens_cpu,
        seq_lens_cpu=seq_lens_cpu,
        seq_lens_cpu_upper_bound=seq_lens_cpu,
        _num_computed_tokens_cpu=num_computed_tokens_cpu,
        num_computed_tokens_cpu=num_computed_tokens_cpu,
        num_reqs=batch_spec.batch_size,
        num_actual_tokens=num_tokens,
        max_query_len=max(batch_spec.query_lens),
        max_seq_len=max_seq_len,
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        causal=True,
        is_prefilling=is_prefilling,
    )


def _make_vllm_config(
    *,
    max_model_len: int = 8192,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 8192,
    num_heads: int = 32,
    num_speculative_tokens: int = 0,
    enable_adaptive_verification: bool = False,
    mamba_cache_mode: str = "none",
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
):
    speculative_config = None
    if num_speculative_tokens > 0:
        speculative_config = SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            max_num_new_slots_for_drafting=0,
            parallel_drafting=False,
            enable_adaptive_verification=enable_adaptive_verification,
            use_eagle_block_drop=lambda: False,
        )

    model_config = SimpleNamespace(max_model_len=max_model_len, hf_text_config=SimpleNamespace(), dtype=torch.float32)
    model_config.get_num_attention_heads = lambda parallel_config: num_heads

    return SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=mamba_cache_mode == "align", mamba_cache_mode=mamba_cache_mode, use_replayssm=False
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=cudagraph_mode,
            max_cudagraph_capture_size=None,
            static_forward_context={},
        ),
        speculative_config=speculative_config,
        num_speculative_tokens=num_speculative_tokens,
        num_spec_tokens_for_verification=num_speculative_tokens,
        num_scheduled_spec_tokens=num_speculative_tokens,
        use_replayssm_trackers=False,
        num_hash_lookahead_tokens=0,
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        ),
        parallel_config=ParallelConfig(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
        ),
        model_config=model_config,
        additional_config=None,
    )


@pytest.mark.parametrize("pcp_size", [2, 8, 32])
@pytest.mark.parametrize("num_spec", [0, 5])
def test_kpool_capture_uses_global_gdn_capacity(pcp_size, num_spec):
    config = _make_vllm_config(
        max_num_seqs=32, num_speculative_tokens=num_spec, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    config.cache_config.use_kda_recoverssm = True
    config.model_config.hf_text_config.index_kpool = 4
    config.parallel_config.prefill_context_parallel_size = pcp_size
    query_len = num_spec + 1
    local_tokens = 2 * query_len
    config.compilation_config.max_cudagraph_capture_size = local_tokens
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,))
    # Both GLM builders share capacity preparation; cover the full matrix once.
    builder = Glm5NextGDNHostMetadataBuilder(spec, ["layer0"], config, torch.device("cpu"))
    global_reqs = min(2 * pcp_size, config.scheduler_config.max_num_seqs)
    global_tokens = global_reqs * query_len
    assert builder.decode_cudagraph_max_bs == global_tokens
    assert builder.spec_state_indices_tensor.shape[0] >= global_reqs
    assert builder.non_spec_state_indices_tensor.numel() >= global_reqs
    assert builder.spec_query_start_loc.numel() >= global_reqs + 1
    assert builder.non_spec_query_start_loc.numel() >= global_reqs + 1
    assert builder.num_accepted_tokens.numel() >= global_reqs
    assert builder.spec_token_indx.numel() >= global_tokens
    assert builder.non_spec_token_indx.numel() >= global_tokens
    assert config.compilation_config.max_cudagraph_capture_size == local_tokens
    query_start = torch.arange(global_reqs + 1, dtype=torch.int32) * query_len
    common = SimpleNamespace(
        num_reqs=global_reqs,
        num_actual_tokens=global_tokens,
        query_start_loc=query_start,
        query_start_loc_cpu=query_start.clone(),
    )
    # Exercise upstream's real capture-capacity assertion and draft metadata.
    # Kernel-specific metadata construction is covered by the build tests.
    with patch.object(builder, "build", return_value=sentinel.metadata) as build:
        assert builder.build_for_cudagraph_capture(common) is sentinel.metadata
    torch.testing.assert_close(build.call_args.args[2], torch.full((global_reqs,), query_len, dtype=torch.int32))
    torch.testing.assert_close(build.call_args.args[3], torch.full((global_reqs,), num_spec, dtype=torch.int32))


@pytest.mark.parametrize("capture_limit", [4, None])
def test_generic_gdn_keeps_local_capture_capacity(capture_limit):
    config = _make_vllm_config(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    config.parallel_config.prefill_context_parallel_size = 8
    config.compilation_config.max_cudagraph_capture_size = capture_limit
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,))
    builder = AscendGDNHostMetadataBuilder(spec, ["layer0"], config, torch.device("cpu"))
    assert builder.vllm_config is config
    assert builder.decode_cudagraph_max_bs == (16 if capture_limit is None else capture_limit)


@pytest.mark.parametrize("excluded", ["pcp1", "dcp", "eager", "unbounded"])
def test_glm_global_capture_capacity_respects_configuration(excluded):
    config = _make_vllm_config(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    config.cache_config.use_kda_recoverssm = True
    config.model_config.hf_text_config.index_kpool = 4
    config.parallel_config.prefill_context_parallel_size = 1 if excluded == "pcp1" else 8
    config.parallel_config.decode_context_parallel_size = 4 if excluded == "dcp" else 1
    config.compilation_config.max_cudagraph_capture_size = None if excluded == "unbounded" else 4
    if excluded == "eager":
        config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,))
    builder = Glm5NextGDNHostMetadataBuilder(spec, ["layer0"], config, torch.device("cpu"))
    if excluded != "unbounded":
        assert builder.vllm_config is config
    assert config.compilation_config.max_cudagraph_capture_size == (None if excluded == "unbounded" else 4)
    expected_capacity = 16 if excluded == "unbounded" else 4
    assert builder.decode_cudagraph_max_bs == expected_capacity


@pytest.mark.parametrize("builder_cls", [Glm5NextGDNHostMetadataBuilder, Glm5NextRecoverSSMMetadataBuilder])
def test_glm_pcp2_mtp5_capture_exceeds_local_limit(builder_cls):
    config = _make_vllm_config(
        max_num_seqs=128, num_speculative_tokens=5, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY
    )
    config.cache_config.use_kda_recoverssm = True
    config.parallel_config.prefill_context_parallel_size = 2
    config.compilation_config.max_cudagraph_capture_size = 256
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,))
    # 42 requests * 6 tokens locally; PCP2 restores 84 requests / 504 tokens.
    query_start = torch.arange(85, dtype=torch.int32) * 6
    common = SimpleNamespace(
        num_reqs=84,
        num_actual_tokens=504,
        query_start_loc=query_start,
        query_start_loc_cpu=query_start.clone(),
    )
    local_builder = AscendGDNHostMetadataBuilder(spec, ["layer0"], config, torch.device("cpu"))
    with pytest.raises(AssertionError, match="GDN only supports decode-only"):
        local_builder.build_for_cudagraph_capture(common)
    builder = builder_cls(spec, ["layer0"], config, torch.device("cpu"))
    with patch.object(builder, "build", return_value=sentinel.metadata):
        assert builder.build_for_cudagraph_capture(common) is sentinel.metadata
    assert builder.decode_cudagraph_max_bs == 512
    assert config.compilation_config.max_cudagraph_capture_size == 256


def test_kimi_recoverssm_does_not_inherit_glm_pcp_buffers():
    config = _make_vllm_config(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    config.cache_config.use_kda_recoverssm = True
    config.parallel_config.prefill_context_parallel_size = 2
    config.compilation_config.max_cudagraph_capture_size = 4
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,))
    with patch("vllm_ascend.ops.recurrent_pcp.get_pcp_group", return_value=SimpleNamespace(rank_in_group=1)):
        builder = AscendKimiKDARecoverSSMMetadataBuilder(spec, ["layer0"], config, torch.device("cpu"))
    assert builder.decode_cudagraph_max_bs == 8
    assert config.compilation_config.max_cudagraph_capture_size == 4
    assert builder.pcp_rank == 1
    assert builder._pcp_restore_idx.numel() == 2 * config.scheduler_config.max_num_batched_tokens
    assert not hasattr(builder, "_pcp_gather_indices")


def _make_builder(
    *,
    device: torch.device,
    num_heads: int,
    num_speculative_tokens: int,
    enable_adaptive_verification: bool = False,
    builder_cls=AscendGDNAttentionMetadataBuilder,
    mamba_cache_mode: str = "none",
    block_size: int = 16,
    num_speculative_blocks: int = 0,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.NONE,
):
    vllm_config = _make_vllm_config(
        num_heads=num_heads,
        num_speculative_tokens=num_speculative_tokens,
        enable_adaptive_verification=enable_adaptive_verification,
        mamba_cache_mode=mamba_cache_mode,
        cudagraph_mode=cudagraph_mode,
    )
    spec = LegacyMambaSpec(
        block_size=block_size,
        shapes=((1,), (1,)),
        dtypes=(torch.float32,),
        mamba_cache_mode=mamba_cache_mode,
        num_speculative_blocks=num_speculative_blocks,
    )
    if builder_cls is Glm5NextGDNHostMetadataBuilder:
        vllm_config.attention_config = SimpleNamespace(hisparse_config=SimpleNamespace())
        vllm_config.compilation_config.static_forward_context["layer0"] = SimpleNamespace(
            use_contiguous_conv_indices=True, use_shared_conv_output=True, local_projection_size=8
        )
    builder = builder_cls(spec, ["layer0"], vllm_config, device)
    if builder_cls is KimiKDAHostMetadataBuilder:
        builder.compilation_config.static_forward_context["layer0"] = SimpleNamespace(use_contiguous_conv_indices=True)
    if builder_cls in (KimiKDAHostMetadataBuilder, Glm5NextGDNHostMetadataBuilder):
        if device.type == "cpu" and mamba_cache_mode == "align":
            # Use the portable APC path for the leader. Follower writes still run on CPU.
            builder._build_fused_metadata = Mock(return_value=None)
    return builder


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("mamba_cache_mode", ["none", "align"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_decode_layout_reuse_refreshes_offsets_lengths_and_physical_states(builder_cls, mamba_cache_mode, adaptive):
    draft_count = 3
    kwargs = dict(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        builder_cls=builder_cls,
        mamba_cache_mode=mamba_cache_mode,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        enable_adaptive_verification=adaptive,
    )
    builder = _make_builder(**kwargs)
    reference = _make_builder(**kwargs)
    reference.supports_update_block_table = False
    drafts = torch.full((2,), draft_count, dtype=torch.int32)
    for step in range(3):
        common = create_common_attn_metadata(
            BatchSpec([64 + step * 16, 96 + step * 16], [draft_count + 1] * 2), 16, kwargs["device"]
        )
        common.is_prefilling.zero_()
        # Request ordering and cache contents change even with a fixed layout.
        common.block_table_tensor = torch.arange(32, dtype=torch.int32).view(2, 16).flip(0) + step * 100
        accepted = torch.tensor([1 + step, 3 - step], dtype=torch.int32)
        if step:
            builder.spec_sequence_masks.fill_(False)
            builder.spec_token_indx.fill_(-1)
            builder.spec_query_start_loc.fill_(-1)
            builder.spec_actual_seq_lengths.fill_(-1)
            builder.num_accepted_tokens.fill_(-1)
            builder.spec_state_indices_tensor.fill_(-1)
        actual = builder.build(0, common, accepted, drafts)
        expected = reference.build(0, common, accepted, drafts)
        _assert_reused_gdn_metadata_matches(actual, expected)
        if step == 0:
            query_ptr = actual.spec_query_start_loc.data_ptr()
            template = builder._decode_layout_metadata
        else:
            # A hit restores the stored layout sources instead of rebuilding them.
            assert builder._decode_layout_metadata is template
        assert actual.spec_query_start_loc.data_ptr() == query_ptr

    # A different query layout must rebuild the static graph inputs.
    changed = create_common_attn_metadata(BatchSpec([112, 144], [1, 4]), 16, kwargs["device"])
    changed.block_table_tensor = common.block_table_tensor
    changed.is_prefilling.zero_()
    actual = builder.build(0, changed, accepted, drafts)
    expected = reference.build(0, changed, accepted, drafts)
    _assert_reused_gdn_metadata_matches(actual, expected)
    assert builder._decode_layout_metadata is not None
    assert builder._decode_layout_metadata is not template
    template = builder._decode_layout_metadata

    # Prefill overwrites graph inputs. Returning to decode cannot reuse them.
    prefill = create_common_attn_metadata(BatchSpec([16, 16], [16, 16]), 16, kwargs["device"])
    prefill.block_table_tensor = common.block_table_tensor
    builder.build(0, prefill)
    assert builder._decode_layout_metadata is None
    actual = builder.build(0, common, accepted, drafts)
    expected = reference.build(0, common, accepted, drafts)
    _assert_reused_gdn_metadata_matches(actual, expected)
    assert builder._decode_layout_metadata is not None
    assert builder._decode_layout_metadata is not template


def test_host_layout_cache_hit_keeps_conv_buffers_bound():
    """A cache hit must keep the host builder's convolution contract.

    ``AscendGDNHostMetadataBuilder._finalize_metadata`` binds the shared output
    buffer and rewrites the convolution indices into the dedicated contiguous
    buffer. The cache-hit path rebuilds those descriptors, so it must finalize
    again; otherwise GLM5Next layers read the recurrent-state view and lose the
    shared output buffer.
    """
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        builder_cls=AscendGDNHostMetadataBuilder,
        mamba_cache_mode="none",
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    # Mirror the two buffers the opted-in GLM5Next layers allocate.
    builder._spec_conv_indices = torch.empty(builder.spec_sequence_masks.numel(), dtype=torch.int32)
    builder._non_spec_conv_indices = torch.empty_like(builder._spec_conv_indices)
    builder._conv_output_buffer = torch.zeros((64, 12), dtype=torch.float32)

    drafts = torch.full((2,), 3, dtype=torch.int32)
    accepted = torch.ones(2, dtype=torch.int32)
    for step in range(2):
        common = create_common_attn_metadata(
            BatchSpec([64 + step * 16, 96 + step * 16], [4, 4]), 16, torch.device("cpu")
        )
        common.is_prefilling.zero_()
        # Same layout, different physical blocks: step 1 is a cache hit.
        common.block_table_tensor = torch.arange(32, dtype=torch.int32).view(2, 16).flip(0) + step * 100
        # Stale contents must be overwritten: poison both buffers first and
        # check the values, not only the bindings.
        builder._conv_output_buffer.fill_(7)
        builder._spec_conv_indices.fill_(-1)
        expected_blocks = common.block_table_tensor[:, 0].tolist()

        metadata = builder.build(0, common, accepted, drafts)

        assert metadata.spec_decode_metadata is not None
        conv = metadata.spec_decode_metadata.spec_causal_conv1d
        assert conv.output_buffer is builder._conv_output_buffer
        assert conv.cache_indices.ndim == 1
        assert conv.cache_indices.data_ptr() == builder._spec_conv_indices.data_ptr()
        # Values, not just pointers: the dedicated index buffer holds the
        # current physical blocks and the shared output buffer was cleared.
        assert builder._spec_conv_indices[: len(expected_blocks)].tolist() == expected_blocks
        assert conv.cache_indices[: len(expected_blocks)].tolist() == expected_blocks
        assert torch.count_nonzero(builder._conv_output_buffer) == 0


def test_host_update_block_table_refreshes_conv_bindings_after_queued_writes():
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        builder_cls=AscendGDNHostMetadataBuilder,
        mamba_cache_mode="none",
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    builder.compilation_config.static_forward_context = {
        "layer0": SimpleNamespace(
            use_contiguous_conv_indices=True, use_shared_conv_output=True, local_projection_size=8
        )
    }
    common = create_common_attn_metadata(BatchSpec([24, 48], [4, 4]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(32, dtype=torch.int32).view(2, 16) + 1
    accepted = torch.ones(2, dtype=torch.int32)
    drafts = torch.full((2,), 3, dtype=torch.int32)
    source = builder.build(0, common, accepted, drafts)
    assert builder._conv_output_buffer is not None
    assert builder._spec_conv_indices is not None

    new_table = common.block_table_tensor + 1000
    builder._conv_output_buffer.fill_(7)
    builder._spec_conv_indices.fill_(-1)
    updates: list = []
    updated = builder.update_block_table(source, new_table, graph_state_updates=updates)
    # The refresh is queued; execute the batched writes and the finalizer.
    builder.graph_state_updater.apply(updates)

    conv = updated.spec_decode_metadata.spec_causal_conv1d
    assert conv.output_buffer is builder._conv_output_buffer
    assert conv.cache_indices.data_ptr() == builder._spec_conv_indices.data_ptr()
    assert builder._spec_conv_indices[:2].tolist() == new_table[:2, 0].tolist()
    assert torch.count_nonzero(builder._conv_output_buffer) == 0
    assert updated.spec_decode_metadata.use_upstream_conv == source.spec_decode_metadata.use_upstream_conv
    assert updated.spec_decode_metadata.use_upstream_recurrent == source.spec_decode_metadata.use_upstream_recurrent


def test_decode_layout_reuse_respects_padding_changes():
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    template = None
    previous_count = None
    for count in [2, 2, 1, 1, 2]:
        common = create_common_attn_metadata(BatchSpec([64, 64], [4, 4]), 16, torch.device("cpu"))
        common.is_prefilling.zero_()
        common.seq_lens_cpu_upper_bound[count:] = 0
        drafts = torch.tensor([3] * count + [-1] * (2 - count), dtype=torch.int32)
        accepted = torch.tensor([count, count], dtype=torch.int32)
        metadata = builder.build(0, common, accepted, drafts, num_actual_reqs=count)
        assert metadata.num_accepted_tokens.tolist() == [count] * count + [1] * (2 - count)
        assert metadata.spec_query_start_loc.tolist() == [min(i, count) * 4 for i in range(3)]
        assert builder._decode_layout_metadata is not None
        if count != previous_count:
            assert builder._decode_layout_metadata is not template
            template = builder._decode_layout_metadata
        else:
            assert builder._decode_layout_metadata is template
        previous_count = count


def _build_attn_metadata(
    batch_spec: BatchSpec,
    *,
    num_speculative_tokens: int,
    num_decode_draft_tokens_cpu: torch.Tensor | None,
):
    device = torch.device("cpu")
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=batch_spec,
        block_size=16,
        device=device,
    )
    builder = _make_builder(
        device=device,
        num_heads=32,
        num_speculative_tokens=num_speculative_tokens,
    )
    num_accepted_tokens = None
    if num_decode_draft_tokens_cpu is not None:
        num_accepted_tokens = torch.ones(
            batch_spec.batch_size,
            dtype=torch.int32,
        )

    attn_metadata = builder.build(
        0,
        common_attn_metadata,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
    )
    return builder, common_attn_metadata, attn_metadata


def _assert_chunk_meta_matches_runtime(builder, chunk_meta, cu_seqlens: torch.Tensor) -> None:
    hf_text_config = getattr(builder.vllm_config.model_config, "hf_text_config", None)
    linear_attn_config = getattr(hf_text_config, "linear_attn_config", None)
    if isinstance(linear_attn_config, dict) and linear_attn_config.get("num_heads") is not None:
        gdn_num_heads = linear_attn_config["num_heads"] // builder.vllm_config.parallel_config.tensor_parallel_size
    elif hf_text_config is not None and hasattr(hf_text_config, "linear_num_value_heads"):
        gdn_num_heads = (
            hf_text_config.linear_num_value_heads // builder.vllm_config.parallel_config.tensor_parallel_size
        )
    else:
        gdn_num_heads = builder.vllm_config.model_config.get_num_attention_heads(builder.vllm_config.parallel_config)
    cumsum_chunks = max(
        1,
        ascend_gdn_attn_builder._GDN_CUMSUM_WORKING_SET // (gdn_num_heads * ascend_gdn_attn_builder._GDN_CHUNK_SIZE),
    )
    cumsum_chunk_size = 1 if cumsum_chunks <= 1 else 1 << (cumsum_chunks - 1).bit_length()

    assert torch.equal(
        chunk_meta.chunk_indices_chunk64,
        runtime_prepare_chunk_indices(cu_seqlens, ascend_gdn_attn_builder._GDN_CHUNK_SIZE),
    )
    assert torch.equal(
        chunk_meta.chunk_offsets_chunk64,
        runtime_prepare_chunk_offsets(cu_seqlens, ascend_gdn_attn_builder._GDN_CHUNK_SIZE),
    )
    assert torch.equal(
        chunk_meta.update_chunk_offsets_chunk64,
        runtime_prepare_update_chunk_offsets(
            cu_seqlens,
            ascend_gdn_attn_builder._GDN_CHUNK_SIZE,
        ),
    )
    assert torch.equal(
        chunk_meta.final_chunk_indices_chunk64,
        runtime_prepare_final_chunk_indices(
            cu_seqlens,
            ascend_gdn_attn_builder._GDN_CHUNK_SIZE,
        ),
    )
    assert torch.equal(
        chunk_meta.chunk_indices_large_block,
        runtime_prepare_chunk_indices(
            cu_seqlens,
            ascend_gdn_attn_builder._GDN_SOLVE_TRIL_LARGE_BLOCK_SIZE,
        ),
    )
    assert torch.equal(
        chunk_meta.block_indices_cumsum,
        runtime_prepare_chunk_indices(
            cu_seqlens,
            cumsum_chunk_size,
        ),
    )


def _patch_missing_runtime_cdiv(monkeypatch: pytest.MonkeyPatch) -> None:
    if hasattr(fla_utils.triton, "cdiv"):
        return
    monkeypatch.setattr(
        fla_utils.triton,
        "cdiv",
        lambda x, y: (x + y - 1) // y,
        raising=False,
    )


def test_kimi_chunk_metadata_uses_linear_attention_head_count() -> None:
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=128,
        num_speculative_tokens=0,
        builder_cls=KimiKDAHostMetadataBuilder,
    )
    builder.vllm_config.model_config.hf_text_config = SimpleNamespace(
        linear_attn_config={"num_heads": 32},
    )
    cu_seqlens = torch.tensor([0, 130], dtype=torch.int32)

    chunk_meta = ascend_gdn_attn_builder._build_non_spec_chunked_prefill_metadata(
        builder,
        cu_seqlens,
        torch.device("cpu"),
    )

    assert not chunk_meta.head_sharded_pcp
    _assert_chunk_meta_matches_runtime(builder, chunk_meta, cu_seqlens)


def test_ascend_gdn_attention_uses_ascend_backend():
    from vllm_ascend.models.glm5next.kda import Glm5NextGDNHostMetadataBackend, Glm5NextLinearAttention
    from vllm_ascend.ops.kimi_kda import AscendKimiK3DeltaAttention, KimiKDAHostMetadataBackend

    fused_backend = AscendGatedDeltaNetAttention.get_attn_backend(object())  # type: ignore[arg-type]
    kimi_attention = SimpleNamespace(use_recoverssm=False)
    kimi_backend = AscendKimiK3DeltaAttention.get_attn_backend(kimi_attention)  # type: ignore[arg-type]
    glm_backend = Glm5NextLinearAttention.get_attn_backend(object())  # type: ignore[arg-type]
    assert fused_backend is AscendGDNFusedAttentionBackend
    assert kimi_backend is KimiKDAHostMetadataBackend
    assert issubclass(kimi_backend, AscendGDNHostMetadataBackend)
    assert glm_backend is Glm5NextGDNHostMetadataBackend
    assert Glm5NextLinearAttention.use_contiguous_conv_indices
    assert AscendGDNAttentionBackend.get_builder_cls() is AscendGDNAttentionMetadataBuilder


@pytest.mark.parametrize(
    "model_type,enabled,recover",
    [
        ("glm5_next", True, True),
        ("glm5_next_text", True, True),
        ("glm5_next_text", False, False),
        ("kimi_k3", True, False),
    ],
)
def test_host_backend_selects_recoverssm_only_for_opted_in_glm(model_type, enabled, recover):
    from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder

    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=model_type)),
        cache_config=SimpleNamespace(use_replayssm=enabled, use_kda_recoverssm=False),
    )
    expected = Glm5NextRecoverSSMMetadataBuilder if recover else AscendGDNHostMetadataBuilder
    with set_current_vllm_config(config):
        assert AscendGDNHostMetadataBackend.get_builder_cls() is expected
        assert not config.cache_config.use_kda_recoverssm


def test_fused_backend_selects_host_metadata_only_when_supported(monkeypatch):
    monkeypatch.setattr(
        AscendGatedDeltaNetAttention,
        "_supports_host_metadata_prefill",
        lambda: True,
    )
    monkeypatch.setattr(
        ascend_gdn_attn_builder,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    assert AscendGDNFusedAttentionBackend.get_builder_cls() is AscendGDNHostMetadataBuilder

    monkeypatch.setattr(
        ascend_gdn_attn_builder,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=2),
    )
    assert AscendGDNFusedAttentionBackend.get_builder_cls() is AscendGDNAttentionMetadataBuilder
    assert AscendGDNHostMetadataBackend.get_builder_cls() is AscendGDNHostMetadataBuilder

    monkeypatch.setattr(
        AscendGatedDeltaNetAttention,
        "_supports_host_metadata_prefill",
        lambda: False,
    )
    monkeypatch.setattr(
        ascend_gdn_attn_builder,
        "get_pcp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    assert AscendGDNFusedAttentionBackend.get_builder_cls() is AscendGDNAttentionMetadataBuilder


@pytest.mark.parametrize(
    "tp_size,dtype,fused,host_only",
    [
        (1, torch.bfloat16, True, True),
        (1, torch.float16, True, False),
        (1, torch.bfloat16, False, False),
        (2, torch.bfloat16, True, False),
        (1, None, True, False),
    ],
)
def test_pcp_backend_selects_host_metadata_only_when_supported(monkeypatch, tp_size, dtype, fused, host_only):
    from vllm_ascend.ops.recurrent_pcp import PCPRecurrentMetadataBuilderMixin

    _patch_missing_runtime_cdiv(monkeypatch)
    config = _make_vllm_config(num_heads=16)
    config.parallel_config.tensor_parallel_size = tp_size
    config.parallel_config.prefill_context_parallel_size = 2
    config.model_config.dtype = dtype
    current_config = config if dtype is not None else None
    monkeypatch.setattr(ascend_gdn_attn_builder, "get_current_vllm_config_or_none", lambda: current_config)
    monkeypatch.setattr(ascend_gdn_attn_builder, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size))
    monkeypatch.setattr(AscendGatedDeltaNetAttention, "_supports_host_metadata_prefill", lambda: fused)

    builder_cls = AscendGDNPCPBackend.get_builder_cls()
    assert builder_cls is (AscendGDNPCPHostMetadataBuilder if host_only else AscendGDNPCPMetadataBuilder)
    assert issubclass(builder_cls, PCPRecurrentMetadataBuilderMixin)
    builder = builder_cls.__new__(builder_cls)
    builder.vllm_config = config
    cu_seqlens = torch.tensor([0, 4, 269], dtype=torch.int32)
    chunk_meta = ascend_gdn_attn_builder._build_non_spec_chunked_prefill_metadata(
        builder, cu_seqlens, torch.device("cpu"), build_device_metadata=builder.build_device_chunk_metadata
    )
    assert chunk_meta.head_sharded_pcp
    if host_only:
        assert chunk_meta.chunk_indices_chunk64 is None and chunk_meta.block_indices_cumsum is None
    else:
        _assert_chunk_meta_matches_runtime(builder, chunk_meta, cu_seqlens)


def test_fla_prefill_supports_host_metadata(monkeypatch):
    monkeypatch.setattr(
        ascend_gdn,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda _capability: True),
    )
    monkeypatch.setattr(ascend_gdn, "_get_fla_gdn_prefill_op", lambda: object())
    monkeypatch.setattr(AscendGatedDeltaNetAttention, "_probe_fused_chunk", lambda: False)

    assert AscendGatedDeltaNetAttention._supports_host_metadata_prefill()


@pytest.mark.parametrize("device_type", [AscendDeviceType.A3, AscendDeviceType.A5])
def test_host_metadata_skips_unused_chunk_helpers(monkeypatch, device_type):
    monkeypatch.setattr(
        ascend_gdn_attn_builder, "get_current_hardware_profile", lambda: get_hardware_profile(device_type)
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=0,
        builder_cls=AscendGDNHostMetadataBuilder,
    )
    cu_seqlens = torch.tensor([0, 130], dtype=torch.int32)
    for helper_name in (
        "prepare_chunk_offsets",
        "prepare_update_chunk_offsets",
        "prepare_final_chunk_indices",
    ):
        monkeypatch.setattr(
            ascend_gdn_attn_builder,
            helper_name,
            lambda *args, _name=helper_name, **kwargs: pytest.fail(f"unexpected {_name} call"),
        )
    original_prepare_indices = ascend_gdn_attn_builder.prepare_chunk_indices
    chunk_sizes = []

    def record_prepare_indices(cu, chunk_size):
        chunk_sizes.append(chunk_size)
        return original_prepare_indices(cu, chunk_size)

    monkeypatch.setattr(ascend_gdn_attn_builder, "prepare_chunk_indices", record_prepare_indices)
    chunk_meta = ascend_gdn_attn_builder._build_non_spec_chunked_prefill_metadata(
        builder,
        cu_seqlens,
        torch.device("cpu"),
        build_device_metadata=False,
    )

    assert chunk_sizes == ([64, 32] if device_type == AscendDeviceType.A5 else [64])
    if device_type == AscendDeviceType.A5:
        expected_chunk32 = original_prepare_indices(cu_seqlens, 32)
        assert chunk_meta.chunk_indices_chunk32_host == tuple(expected_chunk32.to(torch.int64).flatten().tolist())
    else:
        assert chunk_meta.chunk_indices_chunk32_host is None

    assert chunk_meta.chunk_indices_chunk64 is None
    assert chunk_meta.chunk_offsets_chunk64 is None
    assert chunk_meta.update_chunk_offsets_chunk64 is None
    assert chunk_meta.final_chunk_indices_chunk64 is None
    assert chunk_meta.chunk_indices_large_block is None
    assert chunk_meta.block_indices_cumsum is None
    expected = original_prepare_indices(cu_seqlens, ascend_gdn_attn_builder._GDN_CHUNK_SIZE)
    assert chunk_meta.chunk_indices_chunk64_host == tuple(expected.to(torch.int64).flatten().tolist())


@pytest.mark.parametrize("has_pcp_context", [False, True])
def test_host_builder_exposes_host_descriptors_without_device_chunks(has_pcp_context):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=0,
        builder_cls=AscendGDNHostMetadataBuilder,
    )
    common_attn_metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[130], query_lens=[130]),
        block_size=16,
        device=torch.device("cpu"),
    )
    context = object() if has_pcp_context else None
    common_attn_metadata.pcp_context = context
    attn_metadata = builder.build(0, common_attn_metadata)
    assert attn_metadata.pcp_context is context
    chunk_meta = attn_metadata.non_spec_prefill_metadata.chunk
    assert chunk_meta.chunk_indices_chunk64 is None
    assert chunk_meta.chunk_offsets_chunk64 is None
    assert chunk_meta.chunk_indices_chunk64_host
    assert attn_metadata.chunk_indices is None
    assert attn_metadata.chunk_offsets is None


@pytest.mark.parametrize("creates_checkpoint", [False, True])
def test_host_builder_materializes_device_chunks_for_checkpoint_enabled_prefill(monkeypatch, creates_checkpoint):
    _patch_missing_runtime_cdiv(monkeypatch)
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=0,
        builder_cls=AscendGDNHostMetadataBuilder,
    )
    builder._ascend_gdn_checkpoints = True
    checkpoint = (
        SimpleNamespace(checkpoint_offsets=torch.tensor([64]), state_indices=torch.tensor([NULL_BLOCK_ID]))
        if creates_checkpoint
        else None
    )
    builder.checkpoint_builder = SimpleNamespace(build=Mock(return_value=checkpoint))
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[130], query_lens=[130]),
        block_size=16,
        device=torch.device("cpu"),
    )
    metadata = builder.build(0, common, num_actual_reqs=1)
    chunk = metadata.non_spec_prefill_metadata.chunk
    for field in (
        "chunk_indices_chunk64",
        "chunk_offsets_chunk64",
        "chunk_indices_large_block",
        "block_indices_cumsum",
    ):
        assert getattr(chunk, field) is not None
    assert metadata.checkpoint is checkpoint
    if checkpoint is not None:
        assert checkpoint.checkpoint_offsets.tolist() == [0]
    builder.checkpoint_builder.build.assert_called_once_with(common, [0])


@pytest.mark.parametrize(
    "device_type,ssm_dtype,replay,backend",
    [
        (AscendDeviceType.A3, torch.bfloat16, True, "fla"),
        (AscendDeviceType.A3, torch.float32, True, "fla"),
        (AscendDeviceType.A5, torch.bfloat16, False, "fla"),
        (AscendDeviceType.A5, torch.bfloat16, False, "triton"),
    ],
)
def test_checkpoint_backend_resources(monkeypatch, device_type, ssm_dtype, replay, backend):
    _patch_missing_runtime_cdiv(monkeypatch)
    config = _make_vllm_config(mamba_cache_mode="align")
    config.cache_config.hash_block_size = 16
    config.cache_config.cache_hit_alignment_tokens = 128
    dtypes = (torch.bfloat16, ssm_dtype) + ((torch.float32,) if replay else ())
    spec = MambaSpec(block_size=128, shapes=((1,),) * len(dtypes), dtypes=dtypes)
    layer = Mock(
        spec=AscendGatedDeltaNetAttention,
        _ascend_internal_checkpoint_enabled=True,
        requires_grid_checkpoint_alignment=False,
    )
    layer.get_cache_checkpoint_alignment.return_value = 64
    config.compilation_config.static_forward_context = {"gdn": layer}

    layer._ascend_gdn_prefill_backend = backend
    profile = get_hardware_profile(device_type)
    monkeypatch.setattr(ascend_gdn_attn_builder, "get_current_hardware_profile", lambda: profile)
    builder = AscendGDNHostMetadataBuilder(spec, ["gdn"], config, torch.device("cpu"))
    cp = MambaPrefillCheckpointMetadata(
        query_lens=[145], offsets=[128], checkpoint_offsets=torch.tensor([128]), state_indices=torch.tensor([2])
    )
    builder.checkpoint_builder = SimpleNamespace(build=Mock(return_value=cp))
    common = create_common_attn_metadata(BatchSpec([145], [145]), 128, torch.device("cpu"))
    common.mamba_prefill_checkpoints = {0: (128, 2)}
    meta = builder.build(0, common)
    prefill = meta.non_spec_prefill_metadata
    expect_fla = backend == "fla"
    assert (prefill.chunk.chunk_indices_chunk64 is None) is expect_fla
    assert (prefill.fla_checkpoint_plan is not None) is expect_fla
    if expect_fla:
        assert prefill.fla_checkpoint_plan.first_tokens == 128
        assert prefill.fla_checkpoint_plan.second.cu_seqlens_host == (0, 17)


@pytest.mark.parametrize("builder_cls", [AscendGDNHostMetadataBuilder, KimiKDAHostMetadataBuilder])
def test_checkpoint_offsets_follow_each_groups_reserved_page(monkeypatch, builder_cls):
    _patch_missing_runtime_cdiv(monkeypatch)
    config = _make_vllm_config(mamba_cache_mode="align")
    config.cache_config.hash_block_size = 16
    config.cache_config.cache_hit_alignment_tokens = 128
    checkpoint_alignment: dict[str, object]
    checkpoint_alignment = {
        "get_cache_checkpoint_alignment": lambda: 16,
        "requires_grid_checkpoint_alignment": False,
    }
    config.compilation_config.static_forward_context = {
        name: Mock(
            spec=AscendGatedDeltaNetAttention,
            _ascend_internal_checkpoint_enabled=True,
            **checkpoint_alignment,
        )
        for name in ("g0", "g1")
    }
    spec = MambaSpec(block_size=128, shapes=((1,), (1,)), dtypes=(torch.float32,))
    offsets = []
    for name, page in (("g0", NULL_BLOCK_ID), ("g1", 42)):
        builder = builder_cls(spec, [name], config, torch.device("cpu"))
        assert not builder.supports_update_block_table
        common = create_common_attn_metadata(BatchSpec([160], [160]), 128, torch.device("cpu"))
        common.block_table_tensor = torch.tensor([[page, 77]], dtype=torch.int32)
        common.mamba_prefill_checkpoints = {0: (128, page)}
        checkpoint = builder.build(0, common).checkpoint
        assert checkpoint.state_indices.tolist() == [page]
        offsets.extend(checkpoint.checkpoint_offsets.tolist())
    assert offsets == [0, 128]


def test_sequence_index_buffers_cover_spec_decode_when_cudagraph_disabled():
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
    )
    assert builder.spec_sequence_indices_cpu.numel() >= builder.vllm_config.scheduler_config.max_num_seqs

    spec_indices, non_spec_indices = builder._copy_sequence_indices_to_device(
        torch.tensor([True], dtype=torch.bool),
        num_spec_decodes=1,
    )

    assert torch.equal(spec_indices, torch.tensor([0]))
    assert non_spec_indices.numel() == 0


@pytest.mark.parametrize("sample_from_anchor", [False, True])
def test_dspark_target_reorder_threshold_includes_base_token_regardless_of_anchor(
    sample_from_anchor: bool,
):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=7,
    )
    builder.vllm_config.speculative_config.method = "dspark"
    builder.vllm_config.speculative_config.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(sample_from_anchor=sample_from_anchor),
    )

    builder._init_reorder_batch_threshold(1, supports_spec_as_decode=True)

    assert builder.reorder_batch_threshold == 8


def _cache_index_first_column(cache_indices: torch.Tensor) -> torch.Tensor:
    if cache_indices.dim() == 1:
        return cache_indices
    return cache_indices[:, 0]


def _assert_non_spec_conv1d_args_match_metadata(attn_metadata) -> None:
    conv1d_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
    assert torch.equal(conv1d_meta.query_start_loc, attn_metadata.non_spec_query_start_loc)
    assert torch.equal(
        _cache_index_first_column(conv1d_meta.cache_indices),
        attn_metadata.non_spec_state_indices_tensor,
    )
    assert torch.equal(conv1d_meta.initial_state_mode, attn_metadata.has_initial_state)


@pytest.mark.parametrize(
    ("batch_spec", "num_speculative_tokens", "num_decode_draft_tokens_cpu"),
    [
        (
            BatchSpec(
                seq_lens=[8, 12],
                query_lens=[4, 8],
                name="pure_non_spec_prefill",
            ),
            0,
            None,
        ),
        (
            BatchSpec(
                seq_lens=[8, 4, 0, 12],
                query_lens=[4, 4, 0, 8],
                name="mixed_spec_non_spec_with_padding",
            ),
            3,
            torch.tensor([-1, 3, -1, -1], dtype=torch.int32),
        ),
        (
            BatchSpec(
                seq_lens=[5, 12, 0, 9],
                query_lens=[1, 8, 0, 1],
                name="mixed_prefill_decode_without_spec",
            ),
            0,
            None,
        ),
    ],
    ids=lambda case: case.name if isinstance(case, BatchSpec) else None,
)
def test_non_spec_prefill_metadata_matches_original_inputs_and_runtime_helpers(
    batch_spec: BatchSpec,
    num_speculative_tokens: int,
    num_decode_draft_tokens_cpu: torch.Tensor | None,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_missing_runtime_cdiv(monkeypatch)
    builder, _, attn_metadata = _build_attn_metadata(
        batch_spec,
        num_speculative_tokens=num_speculative_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
    )

    prefill_metadata = getattr(attn_metadata, "non_spec_prefill_metadata", None)
    assert prefill_metadata is not None
    assert prefill_metadata.causal_conv1d is not None
    assert prefill_metadata.chunk is not None

    _assert_non_spec_conv1d_args_match_metadata(attn_metadata)

    _assert_chunk_meta_matches_runtime(
        builder,
        prefill_metadata.chunk,
        attn_metadata.prefill_query_start_loc,
    )


def test_non_spec_prefill_metadata_uses_prefill_tail_for_chunk_metadata(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_missing_runtime_cdiv(monkeypatch)
    batch_spec = BatchSpec(
        seq_lens=[5, 12, 9],
        query_lens=[1, 8, 4],
        name="decode_prefill_without_spec",
    )
    builder, _, attn_metadata = _build_attn_metadata(
        batch_spec,
        num_speculative_tokens=0,
        num_decode_draft_tokens_cpu=None,
    )

    assert attn_metadata.num_decodes == 1
    assert attn_metadata.num_prefills == 2
    assert torch.equal(
        attn_metadata.non_spec_query_start_loc,
        torch.tensor([0, 1, 9, 13], dtype=torch.int32),
    )
    assert torch.equal(
        attn_metadata.prefill_query_start_loc,
        torch.tensor([0, 8, 12], dtype=torch.int32),
    )
    assert torch.equal(
        attn_metadata.non_spec_state_indices_tensor,
        torch.tensor([0, 1, 2], dtype=torch.int32),
    )
    assert torch.equal(
        attn_metadata.prefill_state_indices,
        torch.tensor([1, 2], dtype=torch.int32),
    )

    prefill_metadata = getattr(attn_metadata, "non_spec_prefill_metadata", None)
    assert prefill_metadata is not None
    decode_metadata = getattr(attn_metadata, "non_spec_decode_metadata", None)
    assert decode_metadata is not None
    assert torch.equal(
        decode_metadata.actual_seq_lengths,
        torch.tensor([0, 1], dtype=torch.int32),
    )
    conv1d_meta = prefill_metadata.causal_conv1d
    assert torch.equal(conv1d_meta.query_start_loc, torch.tensor([0, 1, 9, 13], dtype=torch.int32))
    assert torch.equal(_cache_index_first_column(conv1d_meta.cache_indices), torch.tensor([0, 1, 2], dtype=torch.int32))
    assert torch.equal(conv1d_meta.initial_state_mode, torch.tensor([True, True, True]))
    _assert_chunk_meta_matches_runtime(
        builder,
        prefill_metadata.chunk,
        attn_metadata.prefill_query_start_loc,
    )


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY])
@pytest.mark.parametrize("cache_mode,expected_slots", [("none", [12, 20]), ("align", [15, 23])])
@pytest.mark.parametrize("draft_count", [0, 3])
def test_spec_rows_preserve_previous_accepted_state(builder_cls, graph_mode, cache_mode, expected_slots, draft_count):
    query_len = draft_count + 1
    common = create_common_attn_metadata(BatchSpec([64, 64], [query_len, query_len]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.tensor([list(range(10, 18)), list(range(20, 28))], dtype=torch.int32)
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        mamba_cache_mode=cache_mode,
        enable_adaptive_verification=True,
        num_speculative_blocks=3,
        cudagraph_mode=graph_mode,
        builder_cls=builder_cls,
    )
    # Include one-token capture rows, before any draft tokens are admitted.
    captured = builder.build_for_cudagraph_capture(common)
    assert AscendGDNAttentionBackend.supports_device_cpu_query_lens_mismatch()
    assert builder.get_varlen_cudagraph_max_query_len(builder.vllm_config, builder.kv_cache_spec) == 4
    assert captured.num_spec_decodes == 2
    assert captured.num_decodes == 0

    accepted = torch.tensor([3, 1], dtype=torch.int32)
    with patch.object(
        ascend_gdn_attn_builder,
        "_build_actual_seq_lengths",
        side_effect=AssertionError("adaptive recurrent consumes device query boundaries directly"),
    ):
        metadata = builder.build(0, common, accepted, torch.full((2,), draft_count, dtype=torch.int32))
    assert metadata.num_spec_decodes == 2
    assert metadata.num_decodes == 0
    assert metadata.non_spec_state_indices_tensor is None
    assert metadata.num_accepted_tokens.tolist() == [3, 1]
    slots = metadata.spec_state_indices_tensor
    assert slots[torch.arange(2), accepted - 1].tolist() == expected_slots
    assert metadata.spec_decode_metadata.actual_seq_lengths is None
    assert metadata.spec_decode_metadata.use_upstream_recurrent
    assert metadata.spec_decode_metadata.use_upstream_conv
    assert metadata.spec_decode_metadata.spec_causal_conv1d.query_start_loc.tolist() == [0, query_len, 2 * query_len]
    if graph_mode == CUDAGraphMode.NONE:
        # Pure speculative rows reuse views rather than materializing a gather.
        assert metadata.num_accepted_tokens.data_ptr() == accepted.data_ptr()
        if cache_mode == "none":
            assert slots.data_ptr() == common.block_table_tensor.data_ptr()


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY])
@pytest.mark.parametrize(
    "query_lens,draft_counts,expected_mask",
    [
        ([1, 4, 0], [0, 3, -1], [True, True, False]),
        ([1, 1], [0, 0], [True, True]),
    ],
)
def test_static_trimmed_drafts_preserve_accepted_state(
    builder_cls, graph_mode, query_lens, draft_counts, expected_mask
):
    num_reqs = len(query_lens)
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        cudagraph_mode=graph_mode,
        builder_cls=builder_cls,
    )
    common = create_common_attn_metadata(BatchSpec([64] * num_reqs, query_lens), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(num_reqs * 8, dtype=torch.int32).view(num_reqs, 8) + 10
    accepted = torch.tensor([4, 2, 1][:num_reqs], dtype=torch.int32)

    metadata = builder.build(
        0,
        common,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=torch.tensor(draft_counts, dtype=torch.int32),
        num_actual_reqs=num_reqs,
    )

    assert metadata.num_spec_decodes == sum(expected_mask)
    assert metadata.spec_sequence_masks[:num_reqs].tolist() == expected_mask
    assert (
        metadata.num_accepted_tokens[: metadata.num_spec_decodes].tolist()
        == accepted[torch.tensor(expected_mask)].tolist()
    )


@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY])
@pytest.mark.parametrize("query_lens", [[4, 4], [4, 2], [1, 1]])
def test_short_spec_query_preserves_previous_accepted_state_with_native_2d(graph_mode, query_lens):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        cudagraph_mode=graph_mode,
    )
    common = create_common_attn_metadata(BatchSpec([64, 64], query_lens), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(16, dtype=torch.int32).reshape(2, 8) + 10
    accepted = torch.tensor([1, 3], dtype=torch.int32)

    metadata = builder.build(
        0,
        common,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=torch.tensor(query_lens, dtype=torch.int32) - 1,
    )

    spec = metadata.spec_decode_metadata
    assert spec.use_native_2d_state_indices is True
    assert spec.use_upstream_recurrent is False
    assert metadata.spec_state_indices_tensor.shape == (2, 4)
    assert metadata.spec_state_indices_tensor[1, accepted[1] - 1] == 20
    assert spec.actual_seq_lengths.tolist() == [0, *query_lens]


def test_native_spec_graph_capture_and_cached_replay_keep_index_abi():
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        num_speculative_blocks=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    for step, lengths in enumerate(([4, 4], [4, 2], [4, 2], [1, 1])):
        common = create_common_attn_metadata(BatchSpec([64, 64], lengths), 16, torch.device("cpu"))
        common.block_table_tensor = torch.arange(16, dtype=torch.int32).reshape(2, 8) + step * 20
        common.is_prefilling.zero_()
        metadata = builder.build(
            0, common, torch.tensor([1, 3], dtype=torch.int32), torch.tensor(lengths, dtype=torch.int32) - 1
        )
        spec = metadata.spec_decode_metadata
        assert spec.use_native_2d_state_indices is True
        assert spec.use_upstream_recurrent is False
        assert metadata.spec_state_indices_tensor[1, 2] == 10 + step * 20
        assert metadata.num_accepted_tokens.tolist() == [1, 3]


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize(
    "draft_count,host_lens,device_queries,expected_queries,expected_lens",
    [
        (9, [5, 5, 2], [0, 1, 10, 12], [0, 1, 10, 10], [0, 1, 9, 0]),
        (0, [1, 1, 2], [0, 1, 2, 4], [0, 1, 2, 2], [0, 1, 1, 0]),
    ],
)
def test_adaptive_gdn_padding_preserves_device_query_boundaries(
    builder_cls, draft_count, host_lens, device_queries, expected_queries, expected_lens
):
    common = create_common_attn_metadata(BatchSpec([64, 64, 0], host_lens), 16, torch.device("cpu"))
    common.query_start_loc = torch.tensor(device_queries, dtype=torch.int32)
    common.block_table_tensor = torch.arange(30, dtype=torch.int32).reshape(3, 10)
    original_queries = common.query_start_loc.clone()
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=9,
        enable_adaptive_verification=True,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        builder_cls=builder_cls,
    )
    metadata = builder.build(
        0,
        common,
        num_accepted_tokens=torch.tensor([2, 3, 1], dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([draft_count, draft_count, -1], dtype=torch.int32),
        num_actual_reqs=2,
    )
    # The host's [5, 5] split must not replace the admitted [1, 9] split.
    assert metadata.spec_query_start_loc.tolist() == expected_queries
    assert metadata.spec_decode_metadata.actual_seq_lengths is None
    assert ascend_gdn_attn_builder._build_actual_seq_lengths(metadata.spec_query_start_loc, 3).tolist() == expected_lens
    assert metadata.num_accepted_tokens.tolist() == [2, 3, 1]
    assert metadata.num_spec_decode_tokens == expected_queries[-1]
    assert torch.equal(common.query_start_loc, original_queries)


@pytest.mark.parametrize("num_actual_reqs,shares_device_boundaries", [(2, True), (None, False)])
def test_adaptive_gdn_padding_reuses_device_boundaries_when_suffix_is_unpadded(
    num_actual_reqs, shares_device_boundaries
):
    common = create_common_attn_metadata(BatchSpec([64, 64, 0], [5, 5, 2]), 16, torch.device("cpu"))
    common.query_start_loc = torch.tensor([0, 1, 10, 12], dtype=torch.int32)
    original = common.query_start_loc.clone()

    result = ascend_gdn_attn_builder._remove_spec_graph_padding_queries(
        common,
        torch.tensor([9, 9, -1], dtype=torch.int32),
        num_actual_reqs=num_actual_reqs,
    )

    assert (result.query_start_loc.data_ptr() == common.query_start_loc.data_ptr()) is shares_device_boundaries
    assert result.query_start_loc_cpu[-1] == 10
    torch.testing.assert_close(common.query_start_loc, original)


def test_310p_does_not_advertise_adaptive_recurrent_graphs():
    assert not AscendGDNAttentionBackend310.supports_device_cpu_query_lens_mismatch()
    assert GDNAttentionMetadataBuilder310.get_varlen_cudagraph_max_query_len(None, None) is None


@pytest.mark.parametrize(
    "backend_cls", [AscendGDNAttentionBackend, AscendGDNFusedAttentionBackend, AscendGDNAttentionBackend310]
)
@pytest.mark.parametrize("host_metadata", [False, True])
@pytest.mark.parametrize("num_steps", [3, 9])
def test_adaptive_gdn_real_initialization_gate(monkeypatch, backend_cls, host_metadata, num_steps):
    """Exercise both upstream capability gates, even before vLLM #60229."""
    # New vLLM versions supply these hooks on the parent classes. Simulate
    # the PR's pinned revision so inheritance cannot conceal a missing hook.
    monkeypatch.setattr(GDNAttentionBackend, "supports_device_cpu_query_lens_mismatch", classmethod(lambda cls: False))
    monkeypatch.setattr(
        GDNAttentionMetadataBuilder, "get_varlen_cudagraph_max_query_len", classmethod(lambda cls, config, spec: None)
    )
    monkeypatch.setattr(ascend_gdn_attn_builder, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(AscendGatedDeltaNetAttention, "_supports_host_metadata_prefill", lambda: host_metadata)
    builder_cls = backend_cls.get_builder_cls()
    config = _make_vllm_config(num_speculative_tokens=num_steps, enable_adaptive_verification=True)
    config.max_concurrent_batches = 2
    group = AttentionGroup(
        backend=backend_cls,
        layer_names=["layer0"],
        kv_cache_spec=Mock(spec=MambaSpec),
        kv_cache_group_id=0,
        metadata_builders=[builder_cls.__new__(builder_cls)],
    )
    kwargs = dict(
        enable_adaptive_verification=True,
        attn_groups=[[group]],
        req_states=SimpleNamespace(num_speculative_steps=num_steps),
        query_start_loc=torch.zeros(3, dtype=torch.int32),
        num_bonus_tokens=1,
        max_total_logits=32,
        vllm_config=config,
    )
    # Only manager construction is stubbed; the initializer and both capability
    # checks run unchanged against the real Ascend backend and builder.
    with patch.object(adaptive_verification, "AdaptiveVerificationManager") as manager:
        if backend_cls is AscendGDNAttentionBackend310:
            with pytest.raises(ValueError, match="trims verification requests on device"):
                adaptive_verification.maybe_create_adaptive_verification_manager(**kwargs)
            manager.assert_not_called()
            return
        assert adaptive_verification.maybe_create_adaptive_verification_manager(**kwargs) is manager.return_value
        manager.assert_called_once()
        assert builder_cls.get_varlen_cudagraph_max_query_len(config, group.kv_cache_spec) == num_steps + 1
        kwargs["req_states"].num_speculative_steps += 1
        with pytest.raises(ValueError, match="per-request query lengths vary"):
            adaptive_verification.maybe_create_adaptive_verification_manager(**kwargs)
        assert manager.call_count == 1


@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
def test_varlen_graph_capability_requires_adaptive_recurrent_path(builder_cls, adaptive):
    config = _make_vllm_config(num_speculative_tokens=3, enable_adaptive_verification=adaptive)
    # The supported bound follows Ascend's state-table width, including when
    # a caller asks before MRV2 configuration validation has completed.
    config.speculative_config.parallel_drafting = True
    assert builder_cls.get_varlen_cudagraph_max_query_len(config, None) == (4 if adaptive else None)


def test_gdn_verification_width_on_prefill_only_node():
    config = _make_vllm_config(num_speculative_tokens=3, enable_adaptive_verification=True)
    config.num_spec_tokens_for_verification = 0
    width = AscendGDNAttentionMetadataBuilder.get_varlen_cudagraph_max_query_len(config, None)
    assert width == 1


def test_adaptive_mixed_batch_rejects_cpu_fused_layout():
    builder = AscendGDNHostMetadataBuilder.__new__(AscendGDNHostMetadataBuilder)
    builder._spec_conv_indices = torch.empty(3, dtype=torch.int32)
    builder.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, mamba_cache_mode="align")
    )
    builder.kv_cache_spec = SimpleNamespace(num_speculative_blocks=3)
    builder.num_speculative_blocks = 3
    builder.num_spec = 3
    builder.speculative_config = SimpleNamespace(enable_adaptive_verification=True)
    with patch.object(ascend_gdn_attn_builder, "prepare_gdn", side_effect=AssertionError("CPU layout is unsafe")):
        assert (
            builder._build_fused_metadata(SimpleNamespace(num_reqs=3), None, None, 2, 3, (0, 0, 0, 0, 0, None)) is None
        )


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("query_len", [1, 4])
def test_static_capture_keeps_runtime_recurrent_route(builder_cls, query_len):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        builder_cls=builder_cls,
    )
    common = create_common_attn_metadata(BatchSpec([64, 64], [query_len, query_len]), 16, torch.device("cpu"))
    captured = builder.build_for_cudagraph_capture(common)
    runtime = builder.build(
        0,
        common,
        torch.tensor([1, 3], dtype=torch.int32),
        torch.full((2,), query_len - 1, dtype=torch.int32),
        num_actual_reqs=2,
    )
    for metadata in (captured, runtime):
        assert metadata.num_spec_decodes == 2
        assert metadata.num_decodes == 0
        assert metadata.spec_decode_metadata.use_upstream_recurrent is False
        assert metadata.spec_decode_metadata.use_native_2d_state_indices is True


def test_spec_conv1d_args_use_device_cache_and_accepted_tokens():
    batch_spec = BatchSpec(
        seq_lens=[4, 4],
        query_lens=[4, 4],
        name="spec_only_device_args",
    )
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=batch_spec,
        block_size=16,
        device=torch.device("cpu"),
    )
    common_attn_metadata.block_table_tensor = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23]],
        dtype=torch.int32,
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
    )
    num_accepted_tokens = torch.tensor([2, 4], dtype=torch.int32)

    attn_metadata = builder.build(
        0,
        common_attn_metadata,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=torch.tensor([3, 3], dtype=torch.int32),
    )

    spec_conv1d_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
    query_start_loc = spec_conv1d_meta.query_start_loc
    assert torch.equal(query_start_loc, torch.tensor([0, 4, 8], dtype=torch.int32))
    assert torch.equal(
        spec_conv1d_meta.cache_indices,
        torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]], dtype=torch.int32),
    )
    assert torch.equal(spec_conv1d_meta.num_accepted_tokens, num_accepted_tokens)
    assert torch.equal(
        attn_metadata.spec_decode_metadata.actual_seq_lengths,
        torch.tensor([0, 4, 4], dtype=torch.int32),
    )


def test_full_graph_spec_conv1d_args_keep_request_granularity():
    batch_spec = BatchSpec(
        seq_lens=[4, 4, 4],
        query_lens=[4, 4, 4],
        name="full_graph_spec_only_device_args",
    )
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=batch_spec,
        block_size=16,
        device=torch.device("cpu"),
    )
    common_attn_metadata.block_table_tensor = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]],
        dtype=torch.int32,
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    num_accepted_tokens = torch.tensor([2, 4, 3], dtype=torch.int32)

    attn_metadata = builder.build(
        0,
        common_attn_metadata,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=torch.tensor([3, 3, 3], dtype=torch.int32),
    )

    spec_conv1d_meta = attn_metadata.spec_decode_metadata.spec_causal_conv1d
    query_start_loc = spec_conv1d_meta.query_start_loc
    assert torch.equal(query_start_loc, torch.tensor([0, 4, 8, 12], dtype=torch.int32))
    assert query_start_loc.numel() == batch_spec.batch_size + 1
    assert spec_conv1d_meta.cache_indices.shape == (batch_spec.batch_size, 4)
    assert torch.equal(spec_conv1d_meta.cache_indices[:, 0], torch.tensor([10, 20, 30], dtype=torch.int32))
    assert torch.equal(spec_conv1d_meta.num_accepted_tokens, num_accepted_tokens)
    assert torch.equal(
        attn_metadata.spec_decode_metadata.actual_seq_lengths,
        torch.tensor([0, 4, 4, 4], dtype=torch.int32),
    )


def test_full_graph_spec_actual_seq_lengths_use_padded_builder_buffer():
    batch_spec = BatchSpec(
        seq_lens=[4, 4],
        query_lens=[4, 4],
        name="full_graph_padded_spec_actual_seq_lengths",
    )
    # Mirror the runner: every common request-level array has the graph size,
    # even though only the first two rows describe real requests.
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=BatchSpec(seq_lens=batch_spec.seq_lens + [0, 0], query_lens=batch_spec.query_lens + [0, 0]),
        block_size=16,
        device=torch.device("cpu"),
    )
    common_attn_metadata.block_table_tensor = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23], [NULL_BLOCK_ID] * 4, [NULL_BLOCK_ID] * 4],
        dtype=torch.int32,
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )

    attn_metadata = builder.build(
        0,
        common_attn_metadata,
        num_accepted_tokens=torch.tensor([2, 4, 99, 99], dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([3, 3, -1, -1], dtype=torch.int32),
        num_actual_reqs=batch_spec.batch_size,
    )

    assert torch.equal(
        attn_metadata.spec_query_start_loc,
        torch.tensor([0, 4, 8, 8, 8], dtype=torch.int32),
    )
    assert (
        attn_metadata.spec_decode_metadata.actual_seq_lengths.data_ptr() == builder.spec_actual_seq_lengths.data_ptr()
    )
    assert torch.equal(
        attn_metadata.spec_decode_metadata.actual_seq_lengths,
        torch.tensor([0, 4, 4, 0, 0], dtype=torch.int32),
    )
    assert torch.equal(
        attn_metadata.spec_state_indices_tensor[2:],
        torch.full((2, 4), NULL_BLOCK_ID, dtype=torch.int32),
    )
    assert torch.equal(
        attn_metadata.num_accepted_tokens,
        torch.tensor([2, 4, 1, 1], dtype=torch.int32),
    )


def test_full_graph_non_spec_actual_seq_lengths_use_padded_builder_buffer():
    batch_spec = BatchSpec(
        seq_lens=[1, 1],
        query_lens=[1, 1],
        name="full_graph_padded_non_spec_actual_seq_lengths",
    )
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=batch_spec,
        block_size=16,
        device=torch.device("cpu"),
    )
    common_attn_metadata.num_reqs = 4
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    builder.spec_state_indices_tensor.fill_(77)

    attn_metadata = builder.build(
        0,
        common_attn_metadata,
        num_accepted_tokens=torch.ones(4, dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.full((4,), -1, dtype=torch.int32),
        num_actual_reqs=batch_spec.batch_size,
    )

    assert torch.equal(
        attn_metadata.non_spec_query_start_loc,
        torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
    )
    assert (
        attn_metadata.non_spec_decode_metadata.actual_seq_lengths.data_ptr()
        == builder.non_spec_actual_seq_lengths.data_ptr()
    )
    assert torch.equal(
        attn_metadata.non_spec_decode_metadata.actual_seq_lengths,
        torch.tensor([0, 1, 1, 0, 0], dtype=torch.int32),
    )
    assert attn_metadata.num_actual_tokens == 2
    assert attn_metadata.num_decodes == batch_spec.batch_size
    assert torch.equal(
        attn_metadata.non_spec_state_indices_tensor,
        torch.tensor([0, 1, NULL_BLOCK_ID, NULL_BLOCK_ID], dtype=torch.int32),
    )
    assert torch.all(builder.spec_state_indices_tensor[:4] == PAD_SLOT_ID)


def test_causal_conv1d_cache_indices_use_device_block_table(monkeypatch: pytest.MonkeyPatch):
    _patch_missing_runtime_cdiv(monkeypatch)
    batch_spec = BatchSpec(
        seq_lens=[4, 4],
        query_lens=[4, 4],
        name="device_block_table_source",
    )
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=batch_spec,
        block_size=16,
        device=torch.device("cpu"),
    )
    common_attn_metadata.block_table_tensor = torch.tensor(
        [[40], [41]],
        dtype=torch.int32,
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=0,
    )

    attn_metadata = builder.build(0, common_attn_metadata)

    assert torch.equal(
        attn_metadata.non_spec_state_indices_tensor,
        torch.tensor([40, 41], dtype=torch.int32),
    )
    conv1d_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
    assert torch.equal(conv1d_meta.query_start_loc, torch.tensor([0, 4, 8], dtype=torch.int32))
    assert torch.equal(_cache_index_first_column(conv1d_meta.cache_indices), torch.tensor([40, 41], dtype=torch.int32))
    assert torch.equal(conv1d_meta.initial_state_mode, torch.tensor([False, False]))


def test_mamba_align_cache_indices_follow_device_seq_lens(monkeypatch: pytest.MonkeyPatch):
    _patch_missing_runtime_cdiv(monkeypatch)
    batch_spec = BatchSpec(
        seq_lens=[1, 9],
        query_lens=[1, 1],
        name="align_device_seq_lens",
    )
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=batch_spec,
        block_size=4,
        device=torch.device("cpu"),
    )
    common_attn_metadata.block_table_tensor = torch.arange(20, dtype=torch.int32).view(2, 10)
    common_attn_metadata._seq_lens_cpu = torch.tensor([5, 13], dtype=torch.int32)
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=0,
        mamba_cache_mode="align",
        block_size=4,
        num_speculative_blocks=2,
    )

    attn_metadata = builder.build(0, common_attn_metadata)

    conv1d_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
    assert torch.equal(
        _cache_index_first_column(conv1d_meta.cache_indices),
        torch.tensor([0, 12], dtype=torch.int32),
    )


def test_mamba_align_with_padded_block_table_rows(monkeypatch: pytest.MonkeyPatch):
    """vLLM #58737 derives num_reqs from the block table and asserts it equals
    seq_lens. Ascend's ``unpadded()`` keeps the graph-padded block-table rows, so
    the GDN builder must hand the helper only the real request rows."""
    _patch_missing_runtime_cdiv(monkeypatch)
    batch_spec = BatchSpec(
        seq_lens=[16, 16, 16, 16],
        query_lens=[1, 1, 0, 0],
        name="align_padded_block_table",
    )
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=batch_spec,
        block_size=4,
        device=torch.device("cpu"),
    )
    common_attn_metadata.is_prefilling.zero_()
    # Graph-sized block table (4 rows) with only 2 real requests.
    common_attn_metadata.block_table_tensor = torch.arange(32, dtype=torch.int32).view(4, 8)
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=0,
        mamba_cache_mode="align",
        block_size=4,
        num_speculative_blocks=2,
    )

    attn_metadata = builder.build(0, common_attn_metadata, num_actual_reqs=2)

    conv1d_meta = attn_metadata.non_spec_decode_metadata.causal_conv1d
    assert conv1d_meta.cache_indices.shape[0] == 2


def test_builder_builds_prebuilt_chunk_metadata_with_prefill_query_start_loc(monkeypatch):
    _patch_missing_runtime_cdiv(monkeypatch)
    batch_spec = BatchSpec(
        seq_lens=[8, 4, 0, 12],
        query_lens=[4, 4, 0, 8],
        name="mixed_spec_non_spec_with_padding",
    )
    builder, common_attn_metadata, _ = _build_attn_metadata(
        batch_spec,
        num_speculative_tokens=3,
        num_decode_draft_tokens_cpu=torch.tensor([-1, 3, -1, -1], dtype=torch.int32),
    )

    attn_metadata = builder.build(
        0,
        common_attn_metadata,
        num_accepted_tokens=torch.ones(batch_spec.batch_size, dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([-1, 3, -1, -1], dtype=torch.int32),
    )

    chunk_meta = attn_metadata.non_spec_prefill_metadata.chunk
    assert chunk_meta.chunk_indices_chunk64 is attn_metadata.chunk_indices
    assert chunk_meta.chunk_offsets_chunk64 is attn_metadata.chunk_offsets
    _assert_chunk_meta_matches_runtime(
        builder,
        chunk_meta,
        attn_metadata.prefill_query_start_loc,
    )
    assert chunk_meta.cu_seqlens_host == tuple(attn_metadata.prefill_query_start_loc.to(torch.int64).tolist())
    expected_chunk_indices = runtime_prepare_chunk_indices(
        attn_metadata.prefill_query_start_loc,
        ascend_gdn_attn_builder._GDN_CHUNK_SIZE,
    )
    assert chunk_meta.chunk_indices_chunk64_host == tuple(expected_chunk_indices.to(torch.int64).reshape(-1).tolist())


@pytest.mark.parametrize(
    "batch_spec",
    [
        BatchSpec(seq_lens=[1, 1, 1], query_lens=[1, 1, 1], name="decode_only"),
        BatchSpec(seq_lens=[4, 4], query_lens=[4, 4], name="spec_only"),
    ],
)
def test_builder_skips_prebuilt_meta_without_non_spec_prefill(batch_spec: BatchSpec):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3 if batch_spec.name == "spec_only" else 0,
    )
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=batch_spec,
        block_size=16,
        device=torch.device("cpu"),
    )

    num_accepted_tokens = None
    num_decode_draft_tokens_cpu = None
    if batch_spec.name == "spec_only":
        num_accepted_tokens = torch.ones(
            batch_spec.batch_size,
            dtype=torch.int32,
        )
        num_decode_draft_tokens_cpu = torch.full(
            (batch_spec.batch_size,),
            3,
            dtype=torch.int32,
        )

    attn_metadata = builder.build(
        0,
        common_attn_metadata,
        num_accepted_tokens=num_accepted_tokens,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
    )

    assert getattr(attn_metadata, "non_spec_prefill_metadata", None) is None
    if batch_spec.name == "decode_only":
        decode_metadata = getattr(attn_metadata, "non_spec_decode_metadata", None)
        assert decode_metadata is not None
        assert torch.equal(
            decode_metadata.actual_seq_lengths,
            torch.tensor([0, 1, 1, 1], dtype=torch.int32),
        )
    else:
        spec_decode_metadata = getattr(attn_metadata, "spec_decode_metadata", None)
        assert spec_decode_metadata is not None
        assert torch.equal(
            spec_decode_metadata.actual_seq_lengths,
            torch.tensor([0, 4, 4], dtype=torch.int32),
        )


def test_mixed_spec_prefill_chunk_metadata_preserves_single_token_count(
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_missing_runtime_cdiv(monkeypatch)
    batch_spec = BatchSpec(
        seq_lens=[1, 4, 8],
        query_lens=[1, 4, 8],
        name="mixed_spec_prefill_with_single_token_non_spec",
    )
    builder, _, attn_metadata = _build_attn_metadata(
        batch_spec,
        num_speculative_tokens=3,
        num_decode_draft_tokens_cpu=torch.tensor([-1, 3, -1], dtype=torch.int32),
    )

    assert attn_metadata.num_decodes == 0
    assert attn_metadata.num_prefills == 2
    assert torch.equal(
        attn_metadata.prefill_query_start_loc,
        torch.tensor([0, 1, 9], dtype=torch.int32),
    )
    chunk_metadata = attn_metadata.non_spec_prefill_metadata.chunk
    _assert_chunk_meta_matches_runtime(
        builder,
        chunk_metadata,
        attn_metadata.prefill_query_start_loc,
    )


@pytest.mark.parametrize(
    ("seq_len", "expected_decodes", "expected_prefills"),
    [
        pytest.param(1, 0, 1, id="first_token_stays_prefill"),
        pytest.param(17, 1, 0, id="block-size-plus-one-becomes-decode"),
    ],
)
def test_one_token_prefill_selection_respects_recurrent_state(
    monkeypatch: pytest.MonkeyPatch,
    seq_len: int,
    expected_decodes: int,
    expected_prefills: int,
):
    _patch_missing_runtime_cdiv(monkeypatch)
    common_attn_metadata = create_common_attn_metadata(
        BatchSpec(seq_lens=[seq_len], query_lens=[1]),
        block_size=16,
        device=torch.device("cpu"),
    )
    # Model a prompt chunk explicitly. The helper normally classifies a
    # one-token row as decode when synthesizing test metadata.
    common_attn_metadata.is_prefilling = torch.tensor([True])
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=0,
    )

    attn_metadata = builder.build(0, common_attn_metadata)

    assert common_attn_metadata.is_prefilling.tolist() == [True]
    assert attn_metadata.num_decodes == expected_decodes
    assert attn_metadata.num_prefills == expected_prefills


@pytest.mark.parametrize(
    "dcp_size,num_spec,context_len,mixed_spec,graph_mode",
    [
        (1, 3, 0, False, CUDAGraphMode.NONE),
        (1, 3, 384, False, CUDAGraphMode.NONE),
        (1, 5, 384, True, CUDAGraphMode.FULL_DECODE_ONLY),
        (16, 5, 0, False, CUDAGraphMode.NONE),
        (16, 5, 384, False, CUDAGraphMode.NONE),
        (16, 5, 384, False, CUDAGraphMode.FULL_DECODE_ONLY),
        (16, 5, 384, True, CUDAGraphMode.NONE),
        (16, 5, 384, True, CUDAGraphMode.FULL_DECODE_ONLY),
    ],
)
@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, GDNAttentionMetadataBuilder310])
def test_spec_width_prompt_chunk_retains_prefill_metadata(
    monkeypatch: pytest.MonkeyPatch,
    builder_cls,
    dcp_size: int,
    num_spec: int,
    context_len: int,
    mixed_spec: bool,
    graph_mode: CUDAGraphMode,
):
    _patch_missing_runtime_cdiv(monkeypatch)
    width = num_spec + 1
    query_lens = [width, width] if mixed_spec else [width]
    seq_lens = [768 + width, context_len + width] if mixed_spec else [context_len + width]
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        block_size=384,
        device=torch.device("cpu"),
    )
    common.is_prefilling = torch.tensor([False, True] if mixed_spec else [True])
    common.block_table_tensor = torch.arange(len(query_lens) * 10, dtype=torch.int32).view(-1, 10)
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=num_spec,
        builder_cls=builder_cls,
        mamba_cache_mode="align",
        block_size=384,
        num_speculative_blocks=num_spec,
        cudagraph_mode=graph_mode,
    )
    builder.vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    accepted = torch.tensor([2, 1] if mixed_spec else [1], dtype=torch.int32)
    metadata = builder.build(
        0,
        common,
        num_accepted_tokens=accepted,
        num_decode_draft_tokens_cpu=torch.tensor([num_spec, -1] if mixed_spec else [-1], dtype=torch.int32),
    )

    assert accepted.tolist() == ([2, 1] if mixed_spec else [1])
    # Prompt chunks stay prefills on every device/graph configuration.
    assert metadata.num_prefills == 1
    assert metadata.num_prefill_tokens == width
    assert metadata.num_spec_decodes == int(mixed_spec)
    assert metadata.prefill_has_initial_state.tolist() == [context_len > 0]
    expected_slot = (10 if mixed_spec else 0) + (seq_lens[-1] - 1) // 384
    assert metadata.prefill_state_indices.tolist() == [expected_slot]
    if mixed_spec:
        assert metadata.spec_sequence_masks.tolist() == [True, False]
        assert metadata.num_accepted_tokens.tolist() == [2]
    else:
        assert metadata.spec_sequence_masks is None
        assert metadata.num_accepted_tokens is None


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
def test_full_graph_without_runtime_spec_resets_captured_spec_inputs(builder_cls):
    capture_common_metadata = create_common_attn_metadata(
        batch_spec=BatchSpec(
            seq_lens=[4, 4],
            query_lens=[4, 4],
            name="full_graph_spec_capture",
        ),
        block_size=16,
        device=torch.device("cpu"),
    )
    capture_common_metadata.num_reqs = 4
    capture_common_metadata.block_table_tensor = torch.tensor(
        [[10, 11, 12, 13], [20, 21, 22, 23]],
        dtype=torch.int32,
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        builder_cls=builder_cls,
    )
    if builder_cls is AscendGDNHostMetadataBuilder:
        builder.vllm_config.model_config.dtype = torch.bfloat16
        builder.compilation_config.static_forward_context = {
            "layer0": SimpleNamespace(
                use_contiguous_conv_indices=True,
                use_shared_conv_output=True,
                local_projection_size=8,
            ),
        }
    captured_metadata = builder.build(
        0,
        capture_common_metadata,
        num_accepted_tokens=torch.tensor([2, 4], dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([3, 3], dtype=torch.int32),
    )
    captured_spec_metadata = captured_metadata.spec_decode_metadata
    captured_conv1d_metadata = captured_spec_metadata.spec_causal_conv1d

    if builder_cls is AscendGDNHostMetadataBuilder:
        assert captured_conv1d_metadata.cache_indices.is_contiguous()
        assert captured_conv1d_metadata.cache_indices.tolist() == [10, 20, NULL_BLOCK_ID, NULL_BLOCK_ID]
        captured_output = captured_conv1d_metadata.output_buffer
        assert captured_output is not None
        captured_output.fill_(float("nan"))
    assert torch.count_nonzero(captured_conv1d_metadata.query_start_loc) > 0
    assert torch.count_nonzero(captured_spec_metadata.actual_seq_lengths) > 0

    replay_common_metadata = create_common_attn_metadata(
        batch_spec=BatchSpec(
            seq_lens=[1, 1, 0, 0],
            query_lens=[1, 1, 0, 0],
            name="full_graph_replay_without_spec",
        ),
        block_size=16,
        device=torch.device("cpu"),
    )
    replay_metadata = builder.build(
        0,
        replay_common_metadata,
        num_accepted_tokens=torch.ones(4, dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.full((4,), -1, dtype=torch.int32),
    )

    assert replay_metadata.spec_sequence_masks is None
    assert replay_metadata.spec_decode_metadata is None
    expected_shape = (4,) if builder_cls is AscendGDNHostMetadataBuilder else (4, 4)
    assert torch.equal(
        captured_conv1d_metadata.cache_indices,
        torch.full(expected_shape, PAD_SLOT_ID, dtype=torch.int32),
    )
    assert torch.count_nonzero(captured_conv1d_metadata.query_start_loc) == 0
    assert torch.count_nonzero(captured_conv1d_metadata.num_accepted_tokens) == 0
    assert torch.count_nonzero(captured_spec_metadata.actual_seq_lengths) == 0
    if builder_cls is AscendGDNHostMetadataBuilder:
        assert torch.count_nonzero(captured_output) == 0
        assert replay_metadata.non_spec_decode_metadata.causal_conv1d.output_buffer is captured_output


@pytest.mark.parametrize("num_actual_reqs", [None, 0])
@pytest.mark.parametrize("adaptive", [False, True])
def test_full_graph_idle_dummy_uses_zero_length_recurrent_metadata(num_actual_reqs, adaptive):
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=BatchSpec(
            seq_lens=[8, 8, 8, 8],
            query_lens=[0, 0, 0, 0],
            name="full_graph_idle_dummy",
        ),
        block_size=16,
        device=torch.device("cpu"),
    )
    common_attn_metadata.block_table_tensor[:, 0] = torch.tensor(
        [10, 11, 98, 99],
        dtype=torch.int32,
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        enable_adaptive_verification=adaptive,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    builder.spec_state_indices_tensor.fill_(77)
    builder.spec_query_start_loc.fill_(77)
    builder.non_spec_state_indices_tensor.fill_(77)
    builder.non_spec_query_start_loc.fill_(77)

    attn_metadata = builder.build(0, common_attn_metadata, num_actual_reqs=num_actual_reqs)

    assert attn_metadata.num_actual_tokens == 0
    assert attn_metadata.num_decode_tokens == 0
    assert torch.count_nonzero(attn_metadata.non_spec_query_start_loc) == 0
    assert torch.all(attn_metadata.non_spec_state_indices_tensor == NULL_BLOCK_ID)
    assert torch.count_nonzero(builder.spec_query_start_loc[:5]) == 0
    assert torch.all(builder.spec_state_indices_tensor[:4] == PAD_SLOT_ID)


@pytest.mark.parametrize(
    ("num_speculative_tokens", "num_decode_draft_tokens_cpu"),
    [
        pytest.param(0, None, id="without_spec_decode"),
        pytest.param(
            3,
            torch.full((4,), -1, dtype=torch.int32),
            id="spec_decode_without_runtime_spec_requests",
        ),
    ],
)
def test_full_graph_non_spec_metadata_nulls_padded_state_indices(
    num_speculative_tokens: int,
    num_decode_draft_tokens_cpu: torch.Tensor | None,
):
    common_attn_metadata = create_common_attn_metadata(
        batch_spec=BatchSpec(
            seq_lens=[1, 1, 0, 0],
            query_lens=[1, 1, 0, 0],
            name="full_graph_padded_non_spec_actual_seq_lengths",
        ),
        block_size=16,
        device=torch.device("cpu"),
    )
    common_attn_metadata.block_table_tensor[:, 0] = torch.tensor([10, 11, 98, 99])
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=num_speculative_tokens,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    builder.non_spec_state_indices_tensor.fill_(77)
    builder.non_spec_query_start_loc.fill_(77)
    builder.non_spec_actual_seq_lengths.fill_(77)

    attn_metadata = builder.build(
        0,
        common_attn_metadata,
        num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
    )

    assert attn_metadata.num_decodes == 4
    assert attn_metadata.num_decode_tokens == 2
    assert torch.equal(
        attn_metadata.non_spec_query_start_loc,
        torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
    )
    assert torch.equal(
        attn_metadata.non_spec_state_indices_tensor,
        torch.tensor(
            [10, 11, NULL_BLOCK_ID, NULL_BLOCK_ID],
            dtype=torch.int32,
        ),
    )
    decode_metadata = attn_metadata.non_spec_decode_metadata
    conv1d_metadata = decode_metadata.causal_conv1d
    assert conv1d_metadata.query_start_loc.data_ptr() == attn_metadata.non_spec_query_start_loc.data_ptr()
    assert conv1d_metadata.cache_indices.data_ptr() == attn_metadata.non_spec_state_indices_tensor.data_ptr()
    assert decode_metadata.actual_seq_lengths.data_ptr() == builder.non_spec_actual_seq_lengths.data_ptr()
    assert torch.equal(
        decode_metadata.actual_seq_lengths,
        torch.tensor([0, 1, 1, 0, 0], dtype=torch.int32),
    )


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, GDNAttentionMetadataBuilder310])
@pytest.mark.parametrize("spec", [False, True])
def test_graph_attaches_once_after_padding_and_reuses_final_buffers(builder_cls, spec):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        builder_cls=builder_cls,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    is_common = builder_cls is ascend_gdn_attn_builder.AscendGDNAttentionMetadataBuilder
    assert (builder.spec_actual_seq_lengths is not None) == is_common
    assert (builder.non_spec_actual_seq_lengths is not None) == is_common
    pointers = []
    # Grow, shrink, and grow the logical batch while retaining the graph size.
    for count in (2, 1, 3, 2):
        width = 4 if spec else 1
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[16] * 4, query_lens=[width] * count + [0] * (4 - count)),
            block_size=16,
            device=torch.device("cpu"),
        )
        common.is_prefilling.zero_()
        common.block_table_tensor = torch.arange(16, dtype=torch.int32).view(4, 4) + 10
        with (
            patch.object(
                builder, "_attach_spec_decode_metadata", wraps=builder._attach_spec_decode_metadata
            ) as attach_spec,
            patch.object(
                builder, "_attach_non_spec_decode_metadata", wraps=builder._attach_non_spec_decode_metadata
            ) as attach_decode,
            patch.object(
                ascend_gdn_attn_builder,
                "_build_actual_seq_lengths",
                wraps=ascend_gdn_attn_builder._build_actual_seq_lengths,
            ) as lengths,
            patch.object(
                CommonAttentionMetadata,
                "compute_num_computed_tokens",
                side_effect=AssertionError("decode must not compute prefill context"),
            ),
        ):
            metadata = builder.build(
                0,
                common,
                num_actual_reqs=count,
                num_accepted_tokens=torch.tensor([2] * count + [99] * (4 - count), dtype=torch.int32),
                num_decode_draft_tokens_cpu=torch.tensor(
                    [3 if spec else -1] * count + [99] * (4 - count), dtype=torch.int32
                ),
            )
        assert attach_spec.call_count == attach_decode.call_count == 1
        assert lengths.call_count == int(is_common)
        if spec:
            conv = metadata.spec_decode_metadata.spec_causal_conv1d
            state_buffer = builder.spec_state_indices_tensor
            query_buffer = builder.spec_query_start_loc
            assert conv.num_accepted_tokens.tolist() == [2] * count + [1] * (4 - count)
            assert conv.num_accepted_tokens.data_ptr() == builder.num_accepted_tokens.data_ptr()
            actual_lengths = metadata.spec_decode_metadata.actual_seq_lengths
        else:
            state_buffer = builder.non_spec_state_indices_tensor
            query_buffer = builder.non_spec_query_start_loc
            if not is_common:
                assert metadata.non_spec_decode_metadata is None
                assert metadata.non_spec_query_start_loc.data_ptr() == query_buffer.data_ptr()
                assert metadata.non_spec_state_indices_tensor.data_ptr() == state_buffer.data_ptr()
                continue
            conv = metadata.non_spec_decode_metadata.causal_conv1d
            actual_lengths = metadata.non_spec_decode_metadata.actual_seq_lengths
        assert conv.cache_indices.data_ptr() == state_buffer.data_ptr()
        assert conv.query_start_loc.data_ptr() == query_buffer.data_ptr()
        assert conv.query_start_loc.tolist() == [i * width for i in range(count + 1)] + [count * width] * (4 - count)
        pointers.append((conv.cache_indices.data_ptr(), conv.query_start_loc.data_ptr()))
        if is_common:
            assert actual_lengths.tolist() == [0] + [width] * count + [0] * (4 - count)
        else:
            assert actual_lengths is None
    assert len(set(pointers)) <= 1


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, GDNAttentionMetadataBuilder310])
@pytest.mark.parametrize("mixed_spec", [False, True])
def test_prefill_builds_only_consumed_kernel_metadata(builder_cls, mixed_spec):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        builder_cls=builder_cls,
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[12, 3, 9] if mixed_spec else [3, 9], query_lens=[4, 3, 5] if mixed_spec else [3, 5]),
        block_size=16,
        device=torch.device("cpu"),
    )
    common.block_table_tensor = torch.arange(common.num_reqs * 4, dtype=torch.int32).view(-1, 4)
    common.is_prefilling = torch.tensor([False, True, True] if mixed_spec else [True, True])
    with (
        patch.object(
            ascend_gdn_attn_builder,
            "_build_non_spec_chunked_prefill_metadata",
            wraps=ascend_gdn_attn_builder._build_non_spec_chunked_prefill_metadata,
        ) as chunks,
        patch.object(
            ascend_gdn_attn_builder,
            "_build_actual_seq_lengths",
            wraps=ascend_gdn_attn_builder._build_actual_seq_lengths,
        ) as lengths,
    ):
        metadata = builder.build(
            0,
            common,
            num_accepted_tokens=torch.tensor([2, 1, 1]) if mixed_spec else None,
            num_decode_draft_tokens_cpu=torch.tensor([3, -1, -1]) if mixed_spec else None,
        )
    assert metadata.has_initial_state.tolist() == [False, True]
    assert metadata.prefill_has_initial_state.tolist() == [False, True]
    assert metadata.nums_dict is None
    assert metadata.batch_ptr is None
    assert metadata.token_chunk_offset_ptr is None
    assert metadata.num_decodes == 0
    assert metadata.non_spec_decode_metadata is None
    assert lengths.call_count == int(
        mixed_spec and builder_cls is ascend_gdn_attn_builder.AscendGDNAttentionMetadataBuilder
    )
    if builder_cls is GDNAttentionMetadataBuilder310:
        assert chunks.call_count == 0
        assert metadata.chunk_indices is None and metadata.chunk_offsets is None
        assert metadata.non_spec_prefill_metadata is None
        assert metadata.non_spec_decode_metadata is None
        if mixed_spec:
            assert metadata.spec_decode_metadata.spec_causal_conv1d.num_accepted_tokens.tolist() == [2]
            assert metadata.spec_decode_metadata.actual_seq_lengths is None
    else:
        assert chunks.call_count == 1
        assert metadata.non_spec_prefill_metadata.chunk is not None


@pytest.mark.parametrize("live_requests", [1, 2])
@pytest.mark.parametrize("explicit_request_count", [False, True])
def test_spec_graph_fia_padding_refreshes_captured_buffers(live_requests, explicit_request_count):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=7,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    capture = create_common_attn_metadata(BatchSpec([8, 8], [8, 8]), 16, torch.device("cpu"))
    capture.block_table_tensor = torch.arange(16, dtype=torch.int32).view(2, 8) + 10
    captured = builder.build(0, capture, torch.ones(2, dtype=torch.int32), torch.tensor([7, 7]))
    stable = captured.spec_decode_metadata.spec_causal_conv1d
    pointers = [
        stable.query_start_loc.data_ptr(),
        stable.cache_indices.data_ptr(),
        stable.num_accepted_tokens.data_ptr(),
    ]

    lengths = [71, 34] if live_requests == 2 else [71, 0]
    replay = create_common_attn_metadata(BatchSpec(lengths, [8, 8]), 16, torch.device("cpu"))
    replay.block_table_tensor = torch.arange(16, dtype=torch.int32).view(2, 8) + 30
    drafts = torch.tensor([7, 7 if live_requests == 2 else -1])
    runtime = builder.build(
        0,
        replay,
        torch.tensor([1, 1], dtype=torch.int32),
        drafts,
        num_actual_reqs=live_requests if explicit_request_count else None,
    )

    assert runtime.num_prefills == 0
    assert runtime.num_spec_decodes == live_requests
    assert runtime.num_actual_tokens == 8 * live_requests
    actual = runtime.spec_decode_metadata.spec_causal_conv1d
    assert pointers == [
        actual.query_start_loc.data_ptr(),
        actual.cache_indices.data_ptr(),
        actual.num_accepted_tokens.data_ptr(),
    ]
    assert stable.query_start_loc.tolist() == [0, 8, 8 * live_requests]
    assert stable.cache_indices[0].tolist() == list(range(30, 38))
    if live_requests == 1:
        assert torch.all(stable.cache_indices[1] == NULL_BLOCK_ID)
    assert replay.query_start_loc_cpu.tolist() == [0, 8, 16]
    assert replay.num_actual_tokens == 16


def test_spec_graph_real_prefill_is_not_treated_as_padding():
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=7,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    common = create_common_attn_metadata(BatchSpec([71, 8], [8, 8]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(16, dtype=torch.int32).view(2, 8) + 10

    runtime = builder.build(0, common, torch.ones(2, dtype=torch.int32), torch.tensor([7, -1]))

    assert runtime.num_spec_decodes == 1
    assert runtime.num_prefills == 1


def test_host_conv_indices_are_shared_and_refreshed(monkeypatch):
    _patch_missing_runtime_cdiv(monkeypatch)
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=0,
        builder_cls=AscendGDNHostMetadataBuilder,
    )
    common = create_common_attn_metadata(BatchSpec([5, 12], [1, 8]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
    unmarked = builder.build(0, common).non_spec_prefill_metadata.causal_conv1d.cache_indices
    assert unmarked.data_ptr() == common.block_table_tensor.data_ptr()
    builder.compilation_config.static_forward_context = {
        "layer0": SimpleNamespace(use_contiguous_conv_indices=True),
    }
    metadata = builder.build(0, common)
    indices = metadata.non_spec_prefill_metadata.causal_conv1d.cache_indices
    assert indices.is_contiguous()
    assert indices.tolist() == [10, 20]
    assert indices.data_ptr() == metadata.non_spec_decode_metadata.causal_conv1d.cache_indices.data_ptr()
    common.block_table_tensor.add_(30)
    refreshed = builder.build(0, common).non_spec_prefill_metadata.causal_conv1d.cache_indices
    assert refreshed.data_ptr() == indices.data_ptr()
    assert indices.tolist() == [40, 50]


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("num_speculative_tokens", [7, 8, 9])
@pytest.mark.parametrize("fallback_min_query_len", [None, 9])
def test_long_fixed_drafts_use_strided_recurrent_route(
    monkeypatch, builder_cls, device_type, num_speculative_tokens, fallback_min_query_len
):
    profile = replace(
        get_hardware_profile(device_type),
        gdn_fixed_spec_recurrent_fallback_min_query_len=fallback_min_query_len,
    )
    monkeypatch.setattr(ascend_gdn_attn_builder, "get_current_hardware_profile", lambda: profile)
    expected_fallback = fallback_min_query_len is not None and num_speculative_tokens + 1 >= fallback_min_query_len
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=num_speculative_tokens,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        builder_cls=builder_cls,
    )
    query_len = num_speculative_tokens + 1
    common = create_common_attn_metadata(BatchSpec([64, 64], [query_len, query_len]), 16, torch.device("cpu"))
    # The generic fixture has only ceil(64 / 16) == 4 cache columns.
    # Speculative GDN needs one state slot per verification token; retain
    # a wider physical row to exercise the strided state-table view too.
    state_slots = torch.arange(1, 2 * (query_len + 2) + 1, dtype=torch.int32).view(2, query_len + 2)
    common.block_table_tensor = state_slots
    metadata = builder.build_for_cudagraph_capture(common)
    assert metadata.num_spec_decodes == 2
    torch.testing.assert_close(metadata.spec_state_indices_tensor, state_slots[:, :query_len])
    assert metadata.spec_decode_metadata.use_upstream_recurrent is expected_fallback
    assert metadata.spec_decode_metadata.use_native_2d_state_indices is not expected_fallback
    assert not metadata.spec_decode_metadata.use_upstream_conv
    assert (metadata.spec_decode_metadata.actual_seq_lengths is None) is expected_fallback


@pytest.mark.parametrize("builder_cls", [AscendGDNAttentionMetadataBuilder, AscendGDNHostMetadataBuilder])
@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("query_len", [1, 9])
def test_adaptive_recurrent_route_is_hardware_independent(monkeypatch, builder_cls, device_type, query_len):
    monkeypatch.setattr(
        ascend_gdn_attn_builder, "get_current_hardware_profile", lambda: get_hardware_profile(device_type)
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=8,
        enable_adaptive_verification=True,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        builder_cls=builder_cls,
    )
    common = create_common_attn_metadata(BatchSpec([64, 64], [query_len, query_len]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(1, 23, dtype=torch.int32).view(2, 11)
    metadata = builder.build(
        0,
        common,
        torch.tensor([9, 9], dtype=torch.int32),
        torch.full((2,), query_len - 1, dtype=torch.int32),
    )
    spec = metadata.spec_decode_metadata
    assert spec.use_upstream_recurrent and spec.use_upstream_conv
    assert not spec.use_native_2d_state_indices
    assert spec.actual_seq_lengths is None
    assert spec.spec_causal_conv1d.num_accepted_tokens.tolist() == [9, 9]
    torch.testing.assert_close(metadata.spec_state_indices_tensor, common.block_table_tensor[:, :9])


@pytest.mark.parametrize("adaptive", [False, True])
def test_310p_never_selects_common_strided_recurrent_workaround(monkeypatch, adaptive):
    monkeypatch.setattr(
        ascend_gdn_attn_builder,
        "get_current_hardware_profile",
        Mock(side_effect=AssertionError("310P must not query the common recurrent workaround")),
    )
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=8,
        enable_adaptive_verification=adaptive,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        builder_cls=GDNAttentionMetadataBuilder310,
    )
    common = create_common_attn_metadata(BatchSpec([64, 64], [9, 9]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(1, 23, dtype=torch.int32).view(2, 11)
    spec = builder.build_for_cudagraph_capture(common).spec_decode_metadata
    assert not spec.use_upstream_recurrent
    assert not spec.use_upstream_conv
    assert not spec.use_native_2d_state_indices


@pytest.mark.parametrize(
    "builder_cls,adaptive,expect_conv,expect_upstream,expect_native,expect_lengths",
    [
        (AscendGDNAttentionMetadataBuilder, False, False, False, True, True),
        (AscendGDNAttentionMetadataBuilder, True, True, True, False, False),
        (GDNAttentionMetadataBuilder310, True, False, False, False, False),
    ],
)
def test_fp16_fused_descriptors_keep_builder_route(
    builder_cls, adaptive, expect_conv, expect_upstream, expect_native, expect_lengths
):
    """FP16 keeps the distinct route and prepared lengths of each builder."""
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=8,
        enable_adaptive_verification=adaptive,
        builder_cls=builder_cls,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    builder.vllm_config.model_config.dtype = torch.float16
    metadata = SimpleNamespace(
        spec_sequence_masks=torch.tensor([True, False]),
        spec_query_start_loc=torch.tensor([0, 9, 9], dtype=torch.int32),
        spec_state_indices_tensor=torch.arange(18, dtype=torch.int32).reshape(2, 9),
        num_accepted_tokens=torch.tensor([9, 1], dtype=torch.int32),
        num_spec_decodes=1,
        num_prefills=0,
        num_decodes=0,
    )
    prepared_conv_indices = torch.tensor([1, 0], dtype=torch.int32)
    native_lengths = torch.tensor([0, 9, 0], dtype=torch.int32)

    profile = replace(get_hardware_profile(AscendDeviceType.A3), gdn_fixed_spec_recurrent_fallback_min_query_len=None)
    with patch.object(ascend_gdn_attn_builder, "get_current_hardware_profile", return_value=profile):
        builder._attach_spec_decode_metadata(metadata, native_lengths, prepared_conv_indices)

    spec = metadata.spec_decode_metadata
    assert spec.use_upstream_conv is expect_conv
    assert spec.use_upstream_recurrent is expect_upstream
    assert spec.use_native_2d_state_indices is expect_native
    if expect_lengths:
        assert spec.actual_seq_lengths.data_ptr() == native_lengths.data_ptr()
        assert spec.actual_seq_lengths.tolist() == [0, 9, 0]
    else:
        assert spec.actual_seq_lengths is None
    assert spec.spec_causal_conv1d.cache_indices.data_ptr() == prepared_conv_indices.data_ptr()
    assert spec.spec_causal_conv1d.query_start_loc is metadata.spec_query_start_loc
    assert spec.spec_causal_conv1d.num_accepted_tokens.tolist() == [9, 1]


@pytest.mark.parametrize("creates_checkpoint", [False, True])
@pytest.mark.parametrize(
    "device_type,has_api,has_host_map,use_replayssm,backend",
    [
        (AscendDeviceType.A3, False, False, True, "triton"),
        (AscendDeviceType.A5, True, False, False, "triton"),
        (AscendDeviceType.A3, True, True, False, "chunk64"),
        (AscendDeviceType.A5, True, True, False, "chunk32"),
    ],
)
def test_forward_core_checkpoint_prefill(
    monkeypatch, creates_checkpoint, device_type, has_api, has_host_map, use_replayssm, backend
):
    """Cold and cache-hit prefill must agree on recurrence and beta handling."""
    from vllm_ascend.ops import gdn_checkpoint

    builder = _make_builder(device=torch.device("cpu"), num_heads=1, num_speculative_tokens=0)
    common = create_common_attn_metadata(BatchSpec(seq_lens=[4], query_lens=[4]), 16, torch.device("cpu"))
    metadata = builder.build(0, common, num_actual_reqs=1)
    metadata.checkpoint = SimpleNamespace(checkpoint_offsets=torch.tensor([0])) if creates_checkpoint else None
    qkv = torch.randn(4, 384, dtype=torch.bfloat16)
    q = torch.randn(1, 4, 1, 128, dtype=torch.bfloat16)
    initial = torch.zeros(1, 1, 128, 128)
    expected_output = torch.ones_like(q)
    expected_state = torch.ones_like(initial)
    kv_cache: tuple = (torch.empty(2, 3, 384), torch.zeros(2, 1, 128, 128, dtype=torch.bfloat16))
    if use_replayssm:
        kv_cache += (torch.zeros(2, 2, dtype=torch.int32),)
    layer = SimpleNamespace(
        prefix="gdn",
        _ascend_internal_checkpoint_enabled=True,
        _exports_checkpoints=True,
        head_k_dim=128,
        head_v_dim=128,
        num_k_heads=1,
        num_v_heads=1,
        tp_size=1,
        activation=True,
        use_replayssm=use_replayssm,
        conv1d=SimpleNamespace(bias=None),
        kv_cache=kv_cache,
        _ascend_checkpoint_workspace=torch.empty_like(initial),
        _checkpoint_exporter=Mock(),
        A_log=torch.empty(1),
        dt_bias=torch.empty(1),
    )
    monkeypatch.setattr(ascend_gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"gdn": metadata}))
    monkeypatch.setattr(ascend_gdn, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    for name in (
        "ensure_gdn_checkpoint_workspace",
        "wait_for_kv_layer_from_connector",
        "maybe_save_kv_layer_to_connector",
    ):
        monkeypatch.setattr(ascend_gdn, name, Mock())
    monkeypatch.setattr(ascend_gdn, "_get_packed_conv_weights", lambda _: torch.empty(4, 384))
    monkeypatch.setattr(ascend_gdn, "causal_conv1d_fn", lambda x, *args, **kwargs: x.clone())
    monkeypatch.setattr(ascend_gdn, "_split_head_first_conv_output", lambda *args: (q, q, q))
    gating = Mock(return_value=(torch.zeros(1, 4, 1), torch.ones(1, 4, 1)))
    monkeypatch.setattr(ascend_gdn.DeviceOperator, "fused_gdn_gating", gating)
    monkeypatch.setattr(ascend_gdn, "gather_ssm_states", lambda *args: initial)
    scatter = Mock()
    monkeypatch.setattr(ascend_gdn, "scatter_ssm_states_", scatter)
    monkeypatch.setattr(ascend_gdn, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    host_map = SimpleNamespace(mamba_prefill_checkpoints=None)
    monkeypatch.setattr(ascend_gdn, "CommonAttentionMetadata", host_map if has_host_map else SimpleNamespace)
    monkeypatch.setattr(ascend_gdn, "_get_fla_gdn_prefill_op", lambda: sentinel.fla if has_api else None)
    triton = Mock(return_value=(expected_output, expected_state))
    fla = Mock(return_value=(expected_output, expected_state))
    split = Mock(return_value=(expected_output, expected_state.bfloat16()))
    monkeypatch.setattr(gdn_checkpoint, "chunk_gated_delta_rule_checkpoint", triton)
    monkeypatch.setattr(ascend_gdn.DeviceOperator, "fla_gdn_prefill", fla)
    monkeypatch.setattr(ascend_gdn, "run_fla_checkpoint_prefill", split)
    output = torch.empty_like(q.squeeze(0))
    AscendGatedDeltaNetAttention._forward_core(cast(Any, layer), qkv, torch.empty(4, 1), torch.empty(4, 1), output)

    torch.testing.assert_close(output, expected_output.squeeze(0))
    gating.assert_called_once()
    scatter.assert_called_once()
    state = scatter.call_args.args[2]
    assert gating.call_args.kwargs["output_raw_beta"] is (backend == "chunk32")
    if backend == "triton":
        triton.assert_called_once()
        fla.assert_not_called()
        split.assert_not_called()
        export = layer._checkpoint_exporter.export
        assert export.call_count == int(creates_checkpoint)
        if creates_checkpoint:
            raw = export.call_args.kwargs["raw_qkv"]
            assert raw.data_ptr() == qkv.data_ptr()
            torch.testing.assert_close(raw, qkv)
    elif creates_checkpoint:
        triton.assert_not_called()
        fla.assert_not_called()
        split.assert_called_once()
        assert state is split.return_value[1]
    else:
        triton.assert_not_called()
        split.assert_not_called()
        fla.assert_called_once()
        assert fla.call_args.kwargs["fused_fwd"] is sentinel.fla
        torch.testing.assert_close(state, expected_state.bfloat16())


@pytest.mark.parametrize("speculative", [False, True])
def test_checkpoint_rows_match_non_spec_prefill_inputs(speculative):
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3 if speculative else 0,
    )
    builder._ascend_gdn_checkpoints = True
    builder.checkpoint_builder = SimpleNamespace(build=Mock(return_value=None))
    lengths = [1, 4, 130] if speculative else [1, 130]
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=lengths, query_lens=lengths),
        block_size=16,
        device=torch.device("cpu"),
    )
    if speculative:
        metadata = builder.build(
            0,
            common,
            torch.ones(3, dtype=torch.int32),
            torch.tensor([-1, 3, -1], dtype=torch.int32),
            num_actual_reqs=3,
        )
    else:
        metadata = builder.build(0, common, num_actual_reqs=2)
    # With speculative requests, ordinary one-token rows also execute through
    # the non-spec prefill branch and must retain their planner row.
    expected_rows = [0, 2] if speculative else [1]
    expected_starts = [0, 1, 131] if speculative else [0, 130]
    builder.checkpoint_builder.build.assert_called_once_with(common, expected_rows)
    assert metadata.num_decodes == (0 if speculative else 1)
    assert metadata.num_prefills == len(expected_rows)
    assert metadata.prefill_state_indices.numel() == len(expected_rows)
    assert metadata.prefill_query_start_loc.tolist() == expected_starts


def test_spec_padding_keeps_existing_token_limit() -> None:
    builder = object.__new__(AscendGDNAttentionMetadataBuilder)
    builder.decode_cudagraph_max_bs = 4
    assert builder._can_pad_spec_decode(4, 4)
    assert not builder._can_pad_spec_decode(4, 16)


def test_mixed_batch_build_partitions_tokens_on_cpu_without_argsort() -> None:
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[2, 4, 3], query_lens=[2, 4, 3]),
        block_size=16,
        device=torch.device("cpu"),
    )
    with (
        patch.object(ascend_gdn_attn_builder.torch, "argsort") as argsort_mock,
        patch.object(
            ascend_gdn_attn_builder.torch,
            "repeat_interleave",
            wraps=torch.repeat_interleave,
        ) as repeat_mock,
        patch.object(
            ascend_gdn_attn_builder.torch,
            "nonzero",
            wraps=torch.nonzero,
        ) as nonzero_mock,
    ):
        metadata = builder.build(
            0,
            common,
            torch.ones(3, dtype=torch.int32),
            torch.tensor([-1, 3, -1], dtype=torch.int32),
        )

    argsort_mock.assert_not_called()
    repeat_mock.assert_called_once()
    assert repeat_mock.call_args.args[0].device.type == "cpu"
    assert repeat_mock.call_args.args[1].device.type == "cpu"
    assert nonzero_mock.call_count >= 2
    assert all(call.args[0].device.type == "cpu" for call in nonzero_mock.call_args_list)
    assert metadata.non_spec_token_indx is not None
    assert metadata.spec_token_indx is not None
    assert metadata.non_spec_token_indx.tolist() == [0, 1, 6, 7, 8]
    assert metadata.spec_token_indx.tolist() == [2, 3, 4, 5]


@pytest.mark.parametrize("queue_indices", [True, False])
def test_glm_hisparse_finalizes_follower_conv_after_state_writes(queue_indices):
    config = _make_vllm_config(max_num_seqs=8, num_speculative_tokens=3, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    config.attention_config = SimpleNamespace(hisparse_config=SimpleNamespace())
    config.cache_config.mamba_cache_mode = "none"
    config.model_config.dtype = torch.bfloat16
    names = ("layer0", "layer1", "layer2")
    config.compilation_config.static_forward_context = {
        n: SimpleNamespace(use_contiguous_conv_indices=True, use_shared_conv_output=True, local_projection_size=8)
        for n in names
    }
    spec = MambaSpec(block_size=16, shapes=((1,), (1,)), dtypes=(torch.float32,))
    leader = Glm5NextGDNHostMetadataBuilder(spec, ["layer0"], config, torch.device("cpu"))
    followers = [Glm5NextGDNHostMetadataBuilder(spec, [n], config, torch.device("cpu")) for n in names[1:]]
    common = create_common_attn_metadata(BatchSpec([24, 48, 0, 0], [4, 4, 4, 4]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(64, dtype=torch.int32).view(4, 16) + 1
    source = leader.build(
        0, common, torch.ones(4, dtype=torch.int32), torch.full((4,), 3, dtype=torch.int32), num_actual_reqs=2
    )

    updates: list = []
    tables = [common.block_table_tensor + 1000 * i for i in range(1, len(names))]
    conv_indices: list | None = [] if queue_indices else None
    results = [
        f.update_block_table(
            source, tbl, graph_state_updates=updates, conv_index_updates=conv_indices, defer_finalize=True
        )
        for f, tbl in zip(followers, tables)
    ]
    updates.append(lambda: leader.finalize_followers(list(zip(followers, results))))
    for f in followers:
        assert f._conv_output_buffer is not None
        assert f._spec_conv_indices is not None
        f.spec_state_indices_tensor.fill_(-99)
        f._conv_output_buffer.fill_(7)
        f._spec_conv_indices.fill_(-1)
    with patch.object(torch, "_foreach_zero_", wraps=torch._foreach_zero_) as batch_zero:
        leader.graph_state_updater.apply(updates)
    batch_zero.assert_called_once()
    for f, res, tbl in zip(followers, results, tables):
        assert f._conv_output_buffer is not None
        assert f._spec_conv_indices is not None
        conv = res.spec_decode_metadata.spec_causal_conv1d
        assert conv.output_buffer is f._conv_output_buffer and torch.count_nonzero(f._conv_output_buffer) == 0
        assert conv.cache_indices.data_ptr() == f._spec_conv_indices.data_ptr()
        assert conv.cache_indices.tolist() == [tbl[0, 0].item(), tbl[1, 0].item(), NULL_BLOCK_ID, NULL_BLOCK_ID]


def test_fixed_window_native_lengths_are_built_for_fp16():
    builder = _make_builder(
        device=torch.device("cpu"),
        num_heads=32,
        num_speculative_tokens=3,
        cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
    )
    builder.vllm_config.model_config.dtype = torch.float16
    common = create_common_attn_metadata(BatchSpec([64, 64], [4, 4]), 16, torch.device("cpu"))
    common.block_table_tensor = torch.arange(1, 13, dtype=torch.int32).view(2, 6)
    profile = replace(get_hardware_profile(AscendDeviceType.A3), gdn_fixed_spec_recurrent_fallback_min_query_len=None)
    with (
        patch.object(ascend_gdn_attn_builder, "get_current_hardware_profile", return_value=profile),
        patch.object(
            ascend_gdn_attn_builder,
            "_build_actual_seq_lengths",
            wraps=ascend_gdn_attn_builder._build_actual_seq_lengths,
        ) as build_lengths,
    ):
        meta = builder.build_for_cudagraph_capture(common)
    spec = meta.spec_decode_metadata
    assert spec.spec_causal_conv1d.query_start_loc.tolist() == [0, 4, 8]
    assert not spec.use_upstream_conv
    torch.testing.assert_close(meta.spec_state_indices_tensor, common.block_table_tensor[:, :4])
    build_lengths.assert_called_once()
    assert not spec.use_upstream_recurrent and spec.use_native_2d_state_indices
    assert spec.actual_seq_lengths.tolist() == [0, 4, 4]


@pytest.mark.parametrize("speculative", [False, True])
def test_split_checkpoint_compacts_padding_and_masks_missing_pages(monkeypatch, speculative):
    _patch_missing_runtime_cdiv(monkeypatch)
    profile = get_hardware_profile(AscendDeviceType.A5)
    monkeypatch.setattr(ascend_gdn_attn_builder, "get_current_hardware_profile", lambda: profile)
    builder = _make_builder(device=torch.device("cpu"), num_heads=32, num_speculative_tokens=3 if speculative else 0)
    builder._ascend_gdn_checkpoints = True
    builder._fla_checkpoint_prefill = True
    lengths = [4 if speculative else 1, 145, 65, 257, 0]
    common = create_common_attn_metadata(BatchSpec(lengths, lengths), 128, torch.device("cpu"))
    common.mamba_prefill_checkpoints = {1: (128, 3), 2: (64, NULL_BLOCK_ID), 3: (64, 1), 4: (128, 2)}
    cp = MambaPrefillCheckpointMetadata(
        query_lens=lengths[1:4],
        offsets=[128, 64, 64],
        checkpoint_offsets=torch.tensor([128, 64, 64]),
        state_indices=torch.tensor([3, NULL_BLOCK_ID, 1]),
    )
    builder.checkpoint_builder = SimpleNamespace(build=Mock(return_value=cp))
    args = (torch.ones(5, dtype=torch.int32), torch.tensor([3, -1, -1, -1, -1])) if speculative else ()
    meta = builder.build(0, common, *args, num_actual_reqs=4)
    builder.checkpoint_builder.build.assert_called_once()
    live, rows = builder.checkpoint_builder.build.call_args.args
    assert rows == [1, 2, 3]
    assert 4 not in live.mamba_prefill_checkpoints
    assert 4 in common.mamba_prefill_checkpoints
    assert meta.checkpoint.offsets == meta.checkpoint.checkpoint_offsets.tolist() == [128, 0, 64]
    plan = meta.non_spec_prefill_metadata.fla_checkpoint_plan
    assert plan.first.cu_seqlens_host == (0, 128, 193, 257)
    assert plan.second.cu_seqlens_host == (0, 17, 210)
    assert plan.tail_rows.tolist() == [0, 2]
    assert sorted(plan.pack.tolist()) == list(range(467))
    assert plan.pack[257:].tolist() == list(range(128, 145)) + list(range(274, 467))


@pytest.mark.parametrize(
    "offsets,expected",
    [
        ([64, 64, 0], slice(0, 2)),
        ([0, 64, 64], slice(1, 3)),
        ([0, 64, 0], slice(1, 2)),
        ([64, 64, 64], None),
        ([0, 0, 0], None),
    ],
)
def test_split_fla_uses_state_views_for_contiguous_tails(monkeypatch, offsets, expected):
    _patch_missing_runtime_cdiv(monkeypatch)
    plan = ascend_gdn_attn_builder.plan_fla_checkpoints(None, [65, 129, 145], offsets, torch.device("cpu"))
    if not any(offsets):
        assert plan is None
    else:
        assert plan is not None
        assert plan.tail_rows == expected
