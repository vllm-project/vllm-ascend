"""AVSG native page binding and shared Plan geometry."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.hisparse.avsg import kv, runner


def layer(group, leader, table, backing, stride, offset):
    width, page = 656, 128
    handle = runner.DirectLayer(group, leader, 2, 512, width, torch.int8)
    handle.bind_hot_cache(
        backing,
        byte_offset=offset * width,
        block_stride=stride * width,
        num_blocks=4,
        block_size=page,
        block_table=table,
    )
    handle.source_block_table = torch.zeros((2, 8), dtype=torch.int32)
    return handle


def test_copy_uses_native_hot_pages_at_layer_offset():
    width, page, offset = 656, 128, 128
    backing = torch.zeros((5 * page * width,), dtype=torch.uint8)
    table = torch.ones((2, 4), dtype=torch.int32)
    handle = layer(object(), True, table, backing, page, offset)
    host = torch.zeros((8 * page, width), dtype=torch.int8)
    handle.runtime = runner.DirectRuntime(table.new_zeros(2))
    handle.host_pool = NS(registered=NS(_hisparse_registration=None))
    handle.bind_source_cache(host, registered_host_pool=None)
    with (
        patch.object(kv, "mapped_source", return_value=host.view(-1, page, width)),
        patch.object(torch.ops, "load_library"),
        patch.object(runner, "get_tp_group", return_value=NS(world_size=1, rank_in_group=0)),
    ):
        binding = runner.bind(handle)

    assert handle.hot_block_table is binding.group.table is table
    assert binding.source.data_ptr() == host.data_ptr()
    assert binding.empty_dst.shape == (*handle.hot.shape[:2], 0)
    assert binding.empty_src.shape == (*binding.source.shape[:2], 0)
    binding.hot[2, 17].fill_(89)
    assert (backing.view(-1, width)[offset + 2 * page + 17] == 89).all()
    assert backing.count_nonzero() == width


def test_rebind_replaces_device_views_and_preserves_shared_plan():
    page, width = 128, 656
    table = torch.ones((2, 4), dtype=torch.int32)
    raw = torch.zeros(5 * page * width, dtype=torch.uint8)
    handle = layer(object(), True, table, raw, page, 0)
    handle.runtime = runner.DirectRuntime(table.new_zeros(2))
    entries = [object(), object()]
    hosts = [torch.full((4 * page, width), i, dtype=torch.int8) for i in (3, 7)]
    with (
        patch.object(torch.ops, "load_library"),
        patch.object(runner, "get_tp_group", return_value=NS(world_size=1, rank_in_group=0)),
        patch.object(kv, "mapped_source", side_effect=lambda rows, _, p: rows.view(-1, p, width)),
    ):
        handle.host_pool = NS(registered=NS(_hisparse_registration=entries[0]))
        handle.bind_source_cache(hosts[0], registered_host_pool=None)
        plan = runner.bind(handle).group
        new_raw = torch.zeros_like(raw)
        handle.bind_hot_cache(
            new_raw, block_table=table, byte_offset=0, block_stride=page * width, num_blocks=4, block_size=page
        )
        assert handle.source is None and handle.registration is None
        runner.bind(handle)
        assert handle.group is plan and handle.empty_dst.untyped_storage().data_ptr() == new_raw.data_ptr()
        handle.host_pool.registered._hisparse_registration = entries[1]
        handle.bind_source_cache(hosts[1], registered_host_pool=None)
        runner.bind(handle)
        assert handle.registration is entries[1] and handle.source.data_ptr() == hosts[1].data_ptr()
        assert handle.empty_src.untyped_storage().data_ptr() == hosts[1].data_ptr()
        assert handle.group is plan


@pytest.mark.parametrize("mismatch", ["none", "table", "stride", "columns"])
def test_group_checks_native_page_geometry_at_configuration(mismatch):
    gid = object()
    native = torch.zeros((2, 4), dtype=torch.int32)
    other = native.clone() if mismatch == "table" else native
    if mismatch == "columns":
        other = torch.zeros((2, 8), dtype=torch.int32)
    backing = torch.empty((8 * 128 * 656,), dtype=torch.uint8)
    h1 = layer(gid, True, native, backing, 128, 0)
    h2 = layer(gid, False, other, backing, 256 if mismatch == "stride" else 128, 128)
    config = NS(
        speculative_config=None,
        model_config=NS(enforce_eager=True),
        parallel_config=NS(tensor_parallel_size=1),
        compilation_config=NS(),
    )
    impl = NS(enable_sparse_sfa_c8=True, preprocess_type=runner.PreprocessType.PROLOG_V3, pcp_enabled=False, topk=128)
    with patch.object(runner, "max_decode_query_len", return_value=4):
        if mismatch == "none":
            runtime = runner.configure_direct([h1, h2], [impl, impl], config)
            assert h1.runtime is h2.runtime is runtime
        else:
            with pytest.raises(ValueError, match="contiguous Hot pages" if mismatch == "stride" else "Hot table"):
                runner.configure_direct([h1, h2], [impl, impl], config)
