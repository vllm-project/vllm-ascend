# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.worker.utils import AttentionGroup

from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention.context_parallel.common_cp import DCPMetadataBuilderMixin
from vllm_ascend.attention.context_parallel.generic_dcp import _validate_initial_dcp_kv_interleave
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPMetadataBuilder
from vllm_ascend.attention.context_parallel.sfa_dcp_utils import (
    build_sfa_dcp_replicated_block_table,
    get_sfa_dcp_local_block_table,
)
from vllm_ascend.attention.indexer import AscendSFAIndexerMetadataBuilder
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.utils import enable_sfa_dcp_sharded_indexer


def _config(max_len, interleave):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=8,
            max_dcp_size=8,
            prefill_context_parallel_size=1,
            pcp_shard_decode_requests=False,
            tensor_parallel_size=8,
            cp_kv_cache_interleave_size=interleave,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=30, max_num_batched_tokens=120),
        model_config=SimpleNamespace(max_model_len=max_len, hf_text_config=SimpleNamespace(index_topk=2048)),
        speculative_config=SimpleNamespace(num_speculative_tokens=3),
    )


def _create_attention_group(spec, config):
    # Exercise the real upstream factory, including its kernel-size spec copy.
    indexer = isinstance(spec, AscendSFAIndexerCacheSpec)
    cls = AscendSFAIndexerMetadataBuilder if indexer else AscendSFADCPMetadataBuilder
    backend = SimpleNamespace(
        get_builder_cls=lambda: cls,
        get_supported_kernel_block_sizes=lambda _spec: [128],
        get_supported_kernel_block_sizes_for_layers=lambda _spec, _names: [128],
    )
    group = AttentionGroup(backend=backend, layer_names=["layer"], kv_cache_spec=spec, kv_cache_group_id=0)

    def init_base(self, *args, **kwargs):
        self.dcp_size = 8
        self.kernel_block_size = 128
        self.nope = False

    with (
        patch.object(DCPMetadataBuilderMixin, "__init__", init_base),
        patch("vllm_ascend.attention.context_parallel.sfa_cp.is_dcp_enabled", return_value=True),
    ):
        kv_cache_group = KVCacheGroup.from_layers(make_layer_cache_configs({"layer": spec}))
        group.create_metadata_builders(
            config, torch.device("cpu"), kernel_block_size=128, kv_cache_group=kv_cache_group
        )
    return group


@pytest.mark.parametrize("physical_size", [128, 768, 1536])
@pytest.mark.parametrize("max_len", [135807, 135808, 135809, 135811, 140000])
def test_dcp_factory_preserves_complete_physical_pages(physical_size, max_len):
    config = _config(max_len, physical_size)
    spec = AscendMLAAttentionSpec(block_size=physical_size, num_kv_heads=1, head_size=128, dtype=torch.uint8)
    group = _create_attention_group(spec, config)
    builder = group.get_metadata_builder()
    physical_cols = spec.max_num_blocks_per_req(config, max_len)
    split = physical_size // 128
    assert builder.blocks_per_phys_block == split
    assert builder.max_local_block_table_cols == physical_cols * split

    # Distinct non-consecutive physical pages expose both lost tail columns and
    # accidental reads from the next request. Include the last batch row.
    manager_table = torch.tensor(
        [[1 + 2 * col + row * physical_cols * 3 for col in range(physical_cols)] for row in range(30)],
        dtype=torch.int32,
    )
    kernel_table = group.map_to_kernel_block_table(manager_table)
    local = get_sfa_dcp_local_block_table(kernel_table, 30, builder.max_local_block_table_cols)
    assert local.is_contiguous()
    assert local.shape == (30, physical_cols * split)

    # Independently assign every token to a rank, rather than checking against
    # a second copy of the capacity formula.
    global_tokens = torch.arange(max_len)
    for rank in range(8):
        owned = global_tokens[(global_tokens // physical_size) % 8 == rank]
        local_indices = torch.arange(owned.numel())
        assert local_indices.numel() <= local.shape[1] * 128
        if local_indices.numel():
            last = int(local_indices[-1])
            for row in (0, 28, 29):
                page = 1 + 2 * (last // physical_size) + row * physical_cols * 3
                slot = int(local[row, last // 128]) * 128 + last % 128
                assert slot == page * physical_size + last % physical_size


@pytest.mark.parametrize("physical_size", [128, 768, 1536])
def test_indexer_builder_uses_owner_local_pages(physical_size):
    config = _config(140000, physical_size)
    spec = AscendSFAIndexerCacheSpec(block_size=physical_size, num_kv_heads=1, head_size=128, dtype=torch.uint8)
    group = _create_attention_group(spec, config)
    builder = group.get_metadata_builder()
    assert builder.use_sharded_dcp
    assert builder.kernel_block_size == 128
    blocks = group.map_to_kernel_block_table(torch.tensor([[2]], dtype=torch.int32))
    split = physical_size // 128
    assert blocks.tolist() == [list(range(2 * split, 3 * split))]


@pytest.mark.parametrize("spec_cls", [AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec])
def test_kernel_spec_copy_keeps_manager_size_without_mutating_original(spec_cls):
    spec = spec_cls(block_size=768, num_kv_heads=1, head_size=128, dtype=torch.uint8)
    kernel_spec = spec.copy_with_new_block_size(128)
    assert spec.block_size == 768
    assert spec.block_table_block_size is None
    assert kernel_spec.block_size == 128
    assert kernel_spec.block_table_block_size == 768
    assert kernel_spec.copy_with_new_block_size(128).block_table_block_size == 768


def test_report_boundary_and_attention_prefill_view_addresses():
    config = _config(140000, 768)
    spec = AscendMLAAttentionSpec(block_size=768, num_kv_heads=1, head_size=128, dtype=torch.uint8)
    builder = _create_attention_group(spec, config).get_metadata_builder()
    assert builder.max_local_block_table_cols == 138
    # 135807 + four verify tokens crosses local token 17536 (column 137).
    local = torch.arange(138, dtype=torch.int32).view(1, -1) + 6
    output = torch.empty(1, 138 * 8, dtype=torch.int32)
    build_sfa_dcp_replicated_block_table(local, torch.tensor([135811]), output, torch.arange(138 * 8), 8, 6)
    for token in range(135807, 135811):
        owner = (token // 768) % 8
        local_token = (token // (768 * 8)) * 768 + token % 768
        local_block = int(local[0, local_token // 128])
        expected = ((local_block // 6) * 8 + owner) * 768 + local_token % 768
        actual = int(output[0, token // 128]) * 128 + token % 128
        assert actual == expected
    assert local[0, 17536 // 128] == 143


def test_insufficient_table_is_rejected_before_indexing():
    with pytest.raises(ValueError, match="needs 138 columns"):
        get_sfa_dcp_local_block_table(torch.zeros(30, 137, dtype=torch.int32), 30, 138)


def test_wider_table_is_packed_with_operator_row_stride():
    table = torch.arange(30 * 144, dtype=torch.int32).reshape(30, 144)
    local = get_sfa_dcp_local_block_table(table, 30, 138)
    assert local.stride() == (138, 1)
    torch.testing.assert_close(local, table[:, :138])
    assert local.flatten()[29 * 138] == table[29, 0]


def test_dcp_builder_refreshes_captured_local_block_table():
    config = _config(140000, 768)
    spec = AscendMLAAttentionSpec(block_size=768, num_kv_heads=1, head_size=128, dtype=torch.uint8)
    builder = _create_attention_group(spec, config).get_metadata_builder()
    backing = torch.arange(2 * 144, dtype=torch.int32).reshape(2, 144)
    captured = builder._get_dcp_local_block_table(backing, 2)
    other = backing.clone()
    independent = builder._get_dcp_local_block_table(other, 2)

    backing.add_(1000)
    current = builder._get_dcp_local_block_table(backing, 2)
    assert current.data_ptr() == captured.data_ptr()
    torch.testing.assert_close(captured, backing[:, :138])
    torch.testing.assert_close(independent, other[:, :138])
    assert current.stride() == (138, 1)


@pytest.mark.parametrize(
    "dcp,features,sharded",
    [
        (1, {"index_topk": 2048}, False),
        (2, {"index_topk": 2048}, True),
        (4, {"index_topk": 2048, "index_kpool": 8}, False),
        (4, {"index_topk": 2048, "compress_ratios": [4]}, False),
        (4, {}, False),
    ],
)
def test_dcp_shards_only_lightning_indexer(dcp, features, sharded):
    config = _config(140000, 768)
    config.parallel_config.decode_context_parallel_size = dcp
    config.model_config.hf_text_config = SimpleNamespace(**features)
    assert enable_sfa_dcp_sharded_indexer(config) is sharded


@pytest.mark.parametrize("interleave", [1, 128, 768])
def test_kimi_k31_dcp_uses_final_physical_interleave(interleave):
    config = _config(140000, interleave)
    config.model_config.architecture = "KimiK31ForConditionalGeneration"
    config.model_config.hf_text_config = SimpleNamespace(model_type="kimi_k31", index_topk=2048)
    config.cache_config = SimpleNamespace(block_size=768, cache_dtype="fp8")
    config.kv_transfer_config = None
    _validate_initial_dcp_kv_interleave(config)
    assert config.parallel_config.cp_kv_cache_interleave_size == 768
    assert enable_sfa_dcp_sharded_indexer(config)
    spec = AscendMLAAttentionSpec(block_size=768, num_kv_heads=1, head_size=128, dtype=torch.uint8)
    builder = _create_attention_group(spec, config).get_metadata_builder()
    assert builder.cp_kv_cache_interleave_size == 768
    assert builder.max_local_block_table_cols == 138
