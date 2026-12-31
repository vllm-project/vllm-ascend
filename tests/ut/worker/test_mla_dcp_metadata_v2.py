# mypy: disable-error-code="annotation-unchecked, assignment, method-assign, union-attr"
# SPDX-License-Identifier: Apache-2.0
"""CPU metadata contracts for MLA DCP producers and graph updates."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.context_parallel.mla_cp import AscendMLADCPDecodeMetadata
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.worker.dcp_utils import DCPManager
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.input_batch import AscendInputBuffers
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


@pytest.mark.parametrize("for_capture", [False, True])
@pytest.mark.parametrize("use_dcp", [False, True])
@pytest.mark.parametrize("config_source", ["argument", "builder", "context"])
def test_v2_common_lengths_are_shared_by_groups(monkeypatch, for_capture, use_dcp, config_source):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=8 if use_dcp else 1, cp_kv_cache_interleave_size=4)
    )
    monkeypatch.setattr(attn_utils, "get_dcp_group", lambda: SimpleNamespace(rank_in_group=1))
    monkeypatch.setattr(
        attn_utils, "get_current_vllm_config_or_none", lambda: config if config_source == "context" else None
    )

    class Builder:
        def __init__(self):
            self.vllm_config = config if config_source == "builder" else None

        def build(self, common_prefix_len, common_attn_metadata):
            return common_attn_metadata

        def build_for_cudagraph_capture(self, common_attn_metadata):
            return common_attn_metadata

    spec = AscendMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16)
    cache = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({name: FullAttentionManager.layer_config(spec)}) for name in ("layer0", "layer1")
        ],
    )
    groups = [
        [
            AttentionGroup(
                backend=AscendMLABackend,
                layer_names=[name],
                kv_cache_spec=spec,
                kv_cache_group_id=group_id,
                metadata_builders=[Builder()],
            )
        ]
        for group_id, name in enumerate(("layer0", "layer1"))
    ]
    lengths = torch.tensor([37, 128, 0, 0], dtype=torch.int32)
    device_local = torch.tensor([5, 16, 0, 0], dtype=torch.int32) if use_dcp else None
    result = attn_utils.build_attn_metadata(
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
        parallel_config=config.parallel_config if config_source == "argument" else None,
        for_cudagraph_capture=for_capture,
    )
    common0, common1 = result["layer0"], result["layer1"]
    assert common0.dcp_local_seq_lens is device_local
    assert common0.dcp_local_seq_lens_cpu is common1.dcp_local_seq_lens_cpu
    if use_dcp:
        assert common0.dcp_local_seq_lens_cpu.tolist() == [5, 16, 0, 0]
    else:
        assert common0.dcp_local_seq_lens_cpu is None
    assert common0.seq_lens_cpu.tolist() == lengths.tolist()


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
        assert metadata.decode.cp_history_seq_len == _local_lengths([6 + step, 127, 0, 0], size, rank, interleave)
    torch.testing.assert_close(speculator.target_input_buffers.seq_lens_cpu[:4], target)


def test_draft_factory_forwards_cpu_lengths_and_explicit_config(monkeypatch):
    module = SimpleNamespace(build_attn_metadata=lambda **kwargs: kwargs)
    original = module.build_attn_metadata
    monkeypatch.setattr(attn_utils, "_BUILD_ATTN_METADATA_MODULE", module)
    lengths = torch.tensor([32, 128, 0, 0], dtype=torch.int32)
    config = SimpleNamespace(decode_context_parallel_size=8, cp_kv_cache_interleave_size=4)
    with attn_utils.build_attn_metadata_factory(
        torch.arange(8),
        4,
        torch.zeros(4, dtype=torch.bool),
        seq_lens_cpu=lengths,
        parallel_config=config,
    ):
        forwarded = module.build_attn_metadata()
    assert module.build_attn_metadata is original
    assert forwarded["parallel_config"] is config
    assert forwarded["seq_lens_np"].tolist() == [32, 128, 0, 0]
    assert forwarded["positions"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("context_config", [None, SimpleNamespace(parallel_config=None)])
def test_v2_dcp_metadata_requires_explicit_or_context_parallel_config(monkeypatch, context_config):
    monkeypatch.setattr(attn_utils, "get_current_vllm_config_or_none", lambda: context_config)
    lengths = torch.tensor([1], dtype=torch.int32)
    offsets = torch.tensor([0, 1], dtype=torch.int32)
    with pytest.raises(AssertionError, match="DCP metadata requires"):
        attn_utils.build_attn_metadata(
            attn_groups=[],
            num_reqs=1,
            num_tokens=1,
            query_start_loc_gpu=offsets,
            query_start_loc_cpu=offsets,
            max_query_len=1,
            seq_lens=lengths,
            seq_lens_np=lengths.numpy(),
            max_seq_len=16,
            block_tables=[],
            slot_mappings=torch.zeros((0, 1), dtype=torch.int64),
            kv_cache_config=KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[]),
            dcp_local_seq_lens=lengths,
        )
