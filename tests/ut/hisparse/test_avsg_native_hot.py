"""AVSG native page binding, shared Plan geometry, and contiguous Copy aliases."""
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.hisparse.avsg import kv, runner


def layer(group, leader, table, backing, stride, offset):
    width, page = 656, 128
    handle = runner.DirectLayer(group, leader, 2, 512, width, torch.int8, backing.device, page)
    handle.bind_hot_cache(backing, byte_offset=offset * width, block_stride=stride * width,
                          num_blocks=4, block_size=page, block_table=table)
    handle.source_block_table = torch.zeros((2, 8), dtype=torch.int32)
    return handle


@pytest.mark.parametrize("stride,tile", [(256, 128), (536, 8)])
def test_copy_aliases_preserve_layer_offset_and_use_common_tile(stride, tile):
    width, page, offset = 656, 128, 128
    backing = torch.zeros((4 * stride * width,), dtype=torch.uint8)
    table = torch.ones((2, 4), dtype=torch.int32)
    handle = layer(object(), True, table, backing, stride, offset)
    plan = kv.AVSGPlanGroup(table, page, stride)
    host = torch.zeros((8 * page, width), dtype=torch.int8)
    registration = object()
    with patch.object(kv, "mapped_source", return_value=host.view(-1, page, width)):
        b = kv.ReceivedKV(host, registration, handle.hot, plan)

    assert handle.hot_block_table is plan.table is table
    assert b.copy_hot.data_ptr() == handle.hot.data_ptr()
    assert b.copy_source.data_ptr() == host.data_ptr()
    assert b.copy_hot.is_contiguous() and b.copy_source.is_contiguous()
    assert b.copy_hot.shape == ((3 * stride + page) // tile, tile, width)
    assert b.copy_source.shape == (8 * page // tile, tile, width)
    assert b.empty_dst.shape == (*b.copy_hot.shape[:2], 0)
    assert b.empty_src.shape == (*b.copy_source.shape[:2], 0)
    b.copy_hot.view(-1, width)[2 * stride + 17].fill_(89)
    assert (handle.hot[2, 17] == 89).all()
    assert backing.count_nonzero() == width


@pytest.mark.parametrize("mismatch", ["none", "table", "stride", "columns"])
def test_group_checks_native_page_geometry_at_configuration(mismatch):
    gid = object()
    native = torch.zeros((2, 4), dtype=torch.int32)
    other = native.clone() if mismatch == "table" else native
    if mismatch == "columns":
        other = torch.zeros((2, 8), dtype=torch.int32)
    backing = torch.empty((4 * 536 * 656,), dtype=torch.uint8)
    h1 = layer(gid, True, native, backing, 536, 0)
    h2 = layer(gid, False, other, backing, 528 if mismatch == "stride" else 536, 128)
    config = NS(speculative_config=None, model_config=NS(enforce_eager=True),
                parallel_config=NS(tensor_parallel_size=1), compilation_config=NS())
    impl = NS(enable_sparse_sfa_c8=True, preprocess_type=runner.PreprocessType.PROLOG_V3,
              pcp_enabled=False, topk=128)
    with patch.object(runner, "max_decode_query_len", return_value=4):
        if mismatch == "none":
            runtime = runner.configure_direct([h1, h2], [impl, impl], config)
            assert h1.runtime is h2.runtime is runtime
        else:
            with pytest.raises(ValueError, match="Hot table"):
                runner.configure_direct([h1, h2], [impl, impl], config)
