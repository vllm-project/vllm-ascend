# mypy: disable-error-code="annotation-unchecked, assignment, method-assign, union-attr"
# SPDX-License-Identifier: Apache-2.0
"""CPU metadata contracts for MLA DCP producers and graph updates."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode import speculator as upstream_speculator
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.context_parallel import mla_cp
from vllm_ascend.attention.context_parallel.mla_cp import AscendMLADCPDecodeMetadata, AscendMlaDCPMetadataBuilder
from vllm_ascend.attention.mla_v1 import AscendMLABackend, AscendMLAMetadata
from vllm_ascend.compilation.updatable_graph import GraphUpdateTask, UpdatableGraph
from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.worker import dcp_utils
from vllm_ascend.worker.dcp_utils import DCPManager
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar import aclgraph
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


def _local_lengths(lengths, size, rank, interleave):
    # Independent oracle: count the token positions owned by this rank.
    return [sum((pos // interleave) % size == rank for pos in range(length)) for length in lengths]


def _manager(size, rank, interleave):
    config = SimpleNamespace(parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=interleave))
    return DCPManager(size, rank, config)


@pytest.mark.parametrize("size,interleave", [(2, 1), (8, 4), (16, 128)])
def test_cpu_lengths_cover_all_ranks_and_preserve_global(size, interleave):
    cycle = size * interleave
    expected_global = [0, 1, interleave - 1, interleave, interleave + 1, cycle - 1, cycle, cycle + 1]
    lengths = torch.tensor(expected_global, dtype=torch.int32)
    if size == 2:
        lengths = lengths.view(2, 4)
    rank_lengths = []
    for rank in range(size):
        local = _manager(size, rank, interleave).prepare_dcp_local_seq_lens_cpu(lengths)
        assert local.shape == lengths.shape
        assert local.flatten().tolist() == _local_lengths(expected_global, size, rank, interleave)
        rank_lengths.append(local)
        assert lengths.flatten().tolist() == expected_global
    assert torch.equal(torch.stack(rank_lengths).sum(0), lengths)


def _attention_groups(builders):
    spec = AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    cache = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec([name], spec) for name in ("layer0", "layer1")],
    )
    groups = [
        [
            AttentionGroup(
                backend=AscendMLABackend,
                layer_names=[name],
                kv_cache_spec=spec,
                kv_cache_group_id=group_id,
                metadata_builders=[builders[group_id]],
            )
        ]
        for group_id, name in enumerate(("layer0", "layer1"))
    ]
    return groups, cache


def _build_groups(builders, lengths, device_local, for_capture, *, causal=True):
    groups, cache = _attention_groups(builders)
    return attn_utils.build_attn_metadata(
        attn_groups=groups,
        num_reqs=4,
        num_actual_reqs=2,
        num_tokens=4,
        query_start_loc_gpu=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
        max_query_len=1,
        seq_lens=lengths,
        seq_lens_np=lengths.numpy(),
        max_seq_len=4096,
        block_tables=[torch.zeros((4, 2), dtype=torch.int32)] * 2,
        slot_mappings=torch.zeros((2, 4), dtype=torch.int64),
        kv_cache_config=cache,
        dcp_local_seq_lens=device_local,
        is_prefilling=torch.zeros(4, dtype=torch.bool),
        for_cudagraph_capture=for_capture,
        causal=causal,
    )


@pytest.mark.parametrize("for_capture", [False, True])
def test_v2_common_metadata_only_forwards_device_lengths(for_capture):
    class Builder:
        def build(self, common_prefix_len, common_attn_metadata):
            return common_attn_metadata

        def build_for_cudagraph_capture(self, common_attn_metadata):
            return common_attn_metadata

    lengths = torch.tensor([37, 128, 0, 0], dtype=torch.int32)
    device_local = torch.tensor([5, 16, 0, 0], dtype=torch.int32)
    result = _build_groups([Builder(), Builder()], lengths, device_local, for_capture)
    for common in result.values():
        assert common.dcp_local_seq_lens is device_local
        assert getattr(common, "dcp_local_seq_lens_cpu", None) is None
        torch.testing.assert_close(common.seq_lens_cpu, lengths)
        torch.testing.assert_close(common.unpadded(2, 2).dcp_local_seq_lens, device_local[:2])


def _fia_builder(rank, interleave):
    builder = object.__new__(AscendMlaDCPMetadataBuilder)
    builder.use_dcp = True
    builder.dcp_size = 8
    builder.dcp_rank = rank
    builder.cp_local_block_size = interleave
    builder.flashmla_state = None
    builder.use_pcp = builder.use_mla_rope = False
    builder.nope_zero_rope_cache = None
    builder.decode_threshold = builder.reorder_batch_threshold = 1
    builder.attn_mask_builder = Mock()
    builder.model_config = SimpleNamespace(get_head_size=lambda: 16)
    builder.vllm_config = SimpleNamespace(kv_transfer_config=None)
    builder.metadata_cls = AscendMLAMetadata
    return builder


@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize("use_dcp,flashmla_state", [(False, None), (True, object())], ids=["no-dcp", "flashmla"])
def test_mla_groups_skip_unneeded_fia_cache(for_capture, use_dcp, flashmla_state):
    fia = _fia_builder(1, 4)
    other = _fia_builder(1, 4)
    other.use_dcp = use_dcp
    other.flashmla_state = flashmla_state
    assert fia.needs_dcp_lens_cache
    assert not other.needs_dcp_lens_cache
    lengths = torch.tensor([37, 128, 0, 0], dtype=torch.int32)

    # A preceding FIA group already populated the cache for this layout.
    method = "build_for_cudagraph_capture" if for_capture else "build"
    with patch.object(other, method) as build:
        result = _build_groups([fia, other], lengths, None, for_capture)
    assert result["layer0"].decode.cp_seq_len == _local_lengths(lengths.tolist(), 8, 1, 4)
    assert "dcp_lens_cache" not in build.call_args.kwargs


@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize("second_layout", [(1, 4), (0, 4), (1, 1)], ids=["shared", "other-rank", "other-interleave"])
def test_fia_shares_local_lengths_only_within_batch_and_layout(for_capture, second_layout):
    layouts = [(1, 4), second_layout]
    builders = [_fia_builder(*layout) for layout in layouts]
    lengths = torch.tensor([37, 128, 0, 0], dtype=torch.int32)
    # Reuse the same input storage to catch stale results on the next step.
    for first in (37, 38):
        lengths[0] = first
        # A replicated draft may not supply device lengths to its target DCP builders.
        device_local = None
        if layouts[0] == layouts[1]:
            device_local = torch.tensor(_local_lengths(lengths.tolist(), 8, 1, 4), dtype=torch.int32)
        with patch.object(mla_cp, "get_dcp_local_seq_lens", wraps=mla_cp.get_dcp_local_seq_lens) as partition:
            result = _build_groups(builders, lengths, device_local, for_capture)
        assert partition.call_count == len(set(layouts))
        for i, (rank, interleave) in enumerate(layouts):
            decode = result[f"layer{i}"].decode
            assert decode.cp_seq_len == _local_lengths(lengths.tolist(), 8, rank, interleave)
            assert decode.cp_history_seq_len == _local_lengths([first - 1, 127, 0, 0], 8, rank, interleave)


def test_mixed_causality_keeps_history_for_target_verification():
    lengths = torch.tensor([37, 128, 0, 0], dtype=torch.int32)
    result = _build_groups([_fia_builder(1, 4), _fia_builder(1, 4)], lengths, None, False, causal={0: False, 1: True})
    noncausal, target = result["layer0"].decode, result["layer1"].decode
    assert noncausal.cp_seq_len == target.cp_seq_len == [5, 16, 0, 0]
    assert noncausal.cp_history_seq_len is None
    assert target.cp_history_seq_len == [4, 16, 0, 0]


@pytest.mark.parametrize("size,rank,interleave", [(2, 0, 4), (2, 1, 4), (8, 7, 1)])
def test_full_draft_steps_refresh_local_lengths_without_aliasing(size, rank, interleave):
    speculator = object.__new__(AscendTargetDependentARSpeculator)
    speculator.attn_architecture = "MLA"
    speculator.use_dcp = True
    # vLLM main exposes max_model_len as a read-only view of vllm_config.
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
    speculator.dcp_manager = _manager(size, rank, interleave)
    speculator.draft_vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=size, cp_kv_cache_interleave_size=interleave)
    )
    target = torch.tensor([7, 127, 0, 0], dtype=torch.int32)
    speculator.target_input_buffers = AscendInputBuffers(4, 4, torch.device("cpu"))
    speculator.target_input_buffers.seq_lens_cpu[:4].copy_(target)
    metadata_steps = []
    for step in (1, 2, 3):
        decode = AscendMLADCPDecodeMetadata(
            input_positions=torch.arange(4),
            block_table=torch.zeros((4, 1), dtype=torch.int32),
            seq_lens=target.clone(),
            max_seq_lens=128,
            seq_lens_list=target.tolist(),
        )
        metadata = SimpleNamespace(decode=decode, seq_lens_cpu=torch.zeros_like(target))
        with patch.object(
            speculator.dcp_manager,
            "prepare_dcp_local_seq_lens_cpu",
            wraps=speculator.dcp_manager.prepare_dcp_local_seq_lens_cpu,
        ) as partition:
            speculator._update_decode_attn_metadata({"layer0": metadata, "layer1": metadata}, step, num_reqs=2)
        partition.assert_called_once()
        metadata_steps.append(metadata)

    for step, metadata in enumerate(metadata_steps, start=1):
        lengths = [7 + step, 128, 0, 0]
        assert metadata.seq_lens_cpu.tolist() == lengths
        assert metadata.decode.cp_seq_len == _local_lengths(lengths, size, rank, interleave)
        assert metadata.decode.cp_history_seq_len is None
    torch.testing.assert_close(speculator.target_input_buffers.seq_lens_cpu[:4], target)


@pytest.mark.parametrize("steps,num_fia", [(1, 2), (3, 2), (3, 1), (3, 0)])
def test_dcp_fullgraph_partitions_once_per_draft_step(monkeypatch, steps, num_fia):
    """Include the uniform builder, each step and graph parameter resolution."""
    spec = object.__new__(AscendTargetDependentARSpeculator)
    spec.attn_architecture = "MLA"
    spec.use_dcp = True
    spec.dcp_size = 8
    spec.dcp_manager = _manager(8, 1, 4)
    spec.supports_decode_metadata_update = False
    spec.num_speculative_steps = steps + 1
    spec.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=128))
    spec.draft_max_seq_len = spec.max_model_len
    spec.model_state = SimpleNamespace(attn_metadata={})
    spec._sparse_kv_offload_metadata = SimpleNamespace(build_kwargs=lambda *args: None)
    spec.draft_attn_layer_names = {"layer0", "layer1"}
    builders = [_fia_builder(1, 4), _fia_builder(1, 4)]
    # Put FlashMLA first so using the first arbitrary group's host lengths fails.
    sentinel = torch.full((4,), -77, dtype=torch.int32)

    def build_flash(*args, **kwargs):
        return SimpleNamespace(decode=object(), external_flashmla=object(), seq_lens_cpu=sentinel)

    for builder in builders[: 2 - num_fia]:
        builder.flashmla_state = object()
        monkeypatch.setattr(builder, "_build_external_flashmla", build_flash)
    spec.attn_groups, spec.kv_cache_config = _attention_groups(builders)
    spec.target_input_buffers = AscendInputBuffers(4, 4, torch.device("cpu"))
    target = spec.target_input_buffers.seq_lens_cpu[:4]
    target.copy_(torch.tensor([35, 127, 99, 99]))
    # Only two of the four target rows were prepared for this draft graph.
    spec.input_batch = SimpleNamespace(
        num_reqs=4,
        is_prefilling_np=np.zeros(4, dtype=bool),
        seq_lens_cpu_upper_bound=target,
        seq_lens_np=target.numpy(),
    )
    spec.arange_np = np.arange(5, dtype=np.int32)
    spec.draft_is_prefilling = torch.zeros(4, dtype=torch.bool)
    spec.input_buffers = SimpleNamespace(
        positions=torch.arange(4),
        seq_lens=target.clone(),
        dcp_local_seq_lens=torch.zeros_like(target),
        query_start_loc=torch.tensor([0, 1, 2, 2, 2], dtype=torch.int32),
    )
    spec.block_tables = SimpleNamespace(
        cp_size=8,
        cp_rank=1,
        cp_interleave=4,
        input_block_tables=[torch.zeros(4, 4, dtype=torch.int32)] * 2,
        slot_mappings=torch.zeros((2, 4), dtype=torch.long),
    )
    prepare = (
        "maybe_prepare_dcp_local_seq_lens"
        if hasattr(upstream_speculator, "maybe_prepare_dcp_local_seq_lens")
        else "prepare_dcp_local_seq_lens"
    )
    monkeypatch.setattr(upstream_speculator, prepare, lambda out, *_: out)
    desc = BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=4, num_reqs=4)
    manager = object.__new__(aclgraph.AutoRegressiveAclGraphManager)
    manager.speculator = spec
    manager.is_draft_model_prefill = False
    spec.decode_cudagraph_manager = manager
    manager.update_stream = Mock()
    graph = Mock(spec=UpdatableGraph)
    providers = [mla_cp.MLADCPParamProvider(f"layer{i}", mla_cp.CPKVScope.FULL, 4) for i in range(2 - num_fia, 2)]
    graph.provider_sizes = dict.fromkeys(providers, steps)
    graph.tasks = [
        GraphUpdateTask(Mock(), {"actual_seq_kvlen": []}, provider, step, None, None)
        for step in range(steps)
        for provider in providers
    ]
    graph.resolve_tasks.side_effect = lambda source: UpdatableGraph.resolve_tasks(graph, source)
    manager.graphs = {desc: graph}
    partition = Mock(wraps=mla_cp.get_dcp_local_seq_lens)
    monkeypatch.setattr(mla_cp, "get_dcp_local_seq_lens", partition)
    monkeypatch.setattr(dcp_utils, "get_dcp_local_seq_lens", partition)
    with (
        attn_utils.build_attn_metadata_wrapper(),
        patch.object(aclgraph.SpeculatorCudaGraphManager, "run_fullgraph"),
        patch.object(torch.npu, "current_stream"),
    ):
        for first in (35, 36):
            target[0] = first
            partition.reset_mock()
            spec._multi_step_decode(2, False, desc, None, target)
            assert target.tolist() == [first, 127, 99, 99]
            for i in range(2 - num_fia):
                assert spec.draft_graph_replay_metadata[f"layer{i}"].seq_lens_cpu is sentinel
                assert sentinel.tolist() == [-77] * 4
            if not num_fia:
                partition.assert_not_called()
                graph.update.assert_not_called()
                continue
            assert partition.call_count == steps
            tasks = graph.update.call_args.args[1]
            assert len(tasks) == steps * len(providers)
            for i, call in enumerate(partition.call_args_list):
                full = [first + i + 1, 128, 0, 0]
                assert call.args[0].tolist() == full
                expected = _local_lengths(full, 8, 1, 4)
                for task in tasks[num_fia * i : num_fia * (i + 1)]:
                    assert task.kwargs["actual_seq_kvlen"] == expected
                    if i == 0:
                        cached = spec.draft_graph_replay_metadata[task.provider.metadata_layer_name]
                        assert task.kwargs["actual_seq_kvlen"] is cached.decode.cp_seq_len


def test_draft_factory_forwards_global_lengths_without_config(monkeypatch):
    module = SimpleNamespace(build_attn_metadata=lambda **kwargs: kwargs)
    original = module.build_attn_metadata
    monkeypatch.setattr(attn_utils, "_BUILD_ATTN_METADATA_MODULE", module)
    lengths = torch.tensor([32, 128, 0, 0], dtype=torch.int32)
    with attn_utils.build_attn_metadata_factory(
        torch.arange(8),
        4,
        torch.zeros(4, dtype=torch.bool),
        seq_lens_cpu=lengths,
    ):
        forwarded = module.build_attn_metadata()
    assert module.build_attn_metadata is original
    assert "parallel_config" not in forwarded
    assert forwarded["seq_lens_np"].tolist() == [32, 128, 0, 0]
    assert forwarded["positions"].tolist() == [0, 1, 2, 3]
