# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for AVSG HiSparse swap-in."""

import sys
from importlib.machinery import EXTENSION_SUFFIXES
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.hisparse import cache_ops
from vllm_ascend.hisparse import worker as adapter
from vllm_ascend.hisparse.cache_ops import AVSGOps
from vllm_ascend.hisparse.connector import HiSparseConnector
from vllm_ascend.hisparse.host_pool import avsg_enabled


def test_avsg_enabled_defaults_false_and_reads_connector_config():
    assert not avsg_enabled(None)
    assert not avsg_enabled(
        NS(kv_transfer_config=NS(kv_connector="HiSparseConnector", kv_connector_extra_config={"enable_avsg": "false"}))
    )
    assert not avsg_enabled(NS(attention_config=NS(hisparse_config=NS()), kv_transfer_config=None))
    assert avsg_enabled(
        NS(kv_transfer_config=NS(kv_connector="HiSparseConnector", kv_connector_extra_config={"enable_avsg": True}))
    )
    assert not avsg_enabled(
        NS(kv_transfer_config=NS(kv_connector="MooncakeConnectorV2", kv_connector_extra_config={"enable_avsg": True}))
    )
    cfg_conn = NS(
        attention_config=NS(hisparse_config=NS()),
        kv_transfer_config=NS(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "HiSparseConnector", "kv_connector_extra_config": {"enable_avsg": True}},
                    {"kv_connector": "MooncakeConnectorV2", "kv_connector_extra_config": {}},
                ]
            },
        ),
    )
    assert avsg_enabled(cfg_conn)
    extra = cfg_conn.kv_transfer_config.kv_connector_extra_config
    extra["enable_avsg"] = True
    extra["connectors"][0]["kv_connector_extra_config"]["enable_avsg"] = False
    assert not avsg_enabled(cfg_conn)


def test_admission_resets_only_the_reused_state_across_all_groups():
    connector = object.__new__(HiSparseConnector)
    worker = object.__new__(adapter.AVSGConnectorWorker)
    connector.connector_worker = worker
    worker.status = torch.arange(3 * 4 * 512, dtype=torch.int32).reshape(3, 4, 512)
    expected = worker.status.clone()

    def load(ids, states, new):
        worker.request_state_indices = torch.tensor(states, dtype=torch.int32)
        scheduled = NS(scheduled_new_reqs=[NS(req_id=rid) for rid in new])
        with patch("vllm_ascend.hisparse.connector.CoreHiSparseConnector.start_load_kv"):
            connector.start_load_kv(None, scheduler_output=scheduled, request_ids=ids)

    load(["b", "a"], [3, 1], [])
    load(["a", "b"], [1, 3], [])
    assert torch.equal(worker.status, expected)
    # A resumed request can reuse the very same ID, state index and pages.
    load(["a", "b"], [1, 3], ["b"])
    expected[:, 3].fill_(-1)
    assert torch.equal(worker.status, expected)
    worker.reset_hot_state()
    assert (worker.status == -1).all()
    assert worker.finish_forward.__func__ == adapter.AscendHiSparseConnectorWorker.finish_forward


def test_prefetch_copies_use_one_plan_and_current_slab():
    def ids(*shape):
        return torch.ones(shape, dtype=torch.int32)

    group = NS(status=ids(4, 32))
    ops = [AVSGOps(None, group, attention_block_stride=16) for _ in range(2)]
    owners = [torch.zeros(4, 4, 1) for _ in ops]
    slabs = [torch.zeros(4, 4, 1) for _ in ops]
    args = dict(
        valid_counts=None,
        source_block_size=4,
        resident_block_size=4,
        hot_block_table=ids(1, 4),
        source_block_table=ids(1, 8),
        resident_block_table=ids(1, 8).zero_(),
        request_ids=ids(1).zero_(),
        request_state_indices=ids(1).zero_(),
        num_valid_rows=ids(1),
        global_indices=ids(1, 8),
        attention_indices=ids(1, 8),
    )
    ops[0].decode_lengths = (ids(1) * 4, ids(1), 1)
    group.match = Mock(return_value=(ids(1), object(), ids(1)))
    opset = NS(npu_avsg_copy=Mock())
    with patch.object(torch.ops, "custom", opset):
        ops[0]._resolve(group, args)
        for op, source, slab in zip(ops, owners, slabs, strict=True):
            op.source, op.empty_source = source, source[:, :, :0]
            op.hisparse_gather_compact(None, slab, None, None, None)
    assert group.query_end.data_ptr() == group.step[0][-1:].data_ptr()
    group.match.assert_called_once()
    inputs = group.match.call_args.args
    assert inputs[2].data_ptr() == args["attention_indices"].data_ptr()
    assert inputs[2].shape == (1, 1, 8)
    assert inputs[6] is args["global_indices"] and inputs[7] is args["resident_block_table"]
    assert inputs[1] is group.status and inputs[8] is args["request_state_indices"]
    assert inputs[9] is args["num_valid_rows"] and inputs[-2:] == (16, 4)
    assert opset.npu_avsg_copy.call_count == 2
    for i, call in enumerate(opset.npu_avsg_copy.call_args_list):
        assert call.args[1] is slabs[i] and call.args[3] is owners[i] and call.args[4:] == group.step


def test_bind_rollback_and_replacement_with_interleaved_hot():
    from vllm_ascend.hisparse import cache_ops as avsg

    g = NS(max_topk=128, max_union_rows=512)
    reg = NS(device=torch.device("cpu"), address_of=lambda x: x.data_ptr())
    ops = AVSGOps(reg, g, attention_block_stride=536)
    hot = torch.empty((16, 536, 656), dtype=torch.int8)[:, :128]
    old = torch.zeros((10 * 128, 656), dtype=torch.int8)
    new = torch.ones_like(old)
    table = torch.ones((2, 4), dtype=torch.int32)
    status = table.new_full((2, 1024), -1)
    rt = NS(
        kv_dtype=torch.int8,
        hot=NS(cache=hot, block_size=128),
        is_group_leader=True,
        hot_block_table=table,
        max_num_reqs=2,
        region_stride=512,
        host_cache=old,
        row_width=656,
    )
    handle = NS(runtime=rt, source_block_table=table.new_ones((2, 6)))
    with (
        patch.object(torch.ops, "custom", NS(npu_avsg_match=NS(resident=Mock()), npu_avsg_copy=Mock())),
        patch.object(
            avsg.torch_npu._C,
            "_construct_storage_from_data_pointer",
            side_effect=[RuntimeError("registration"), old.untyped_storage(), new.untyped_storage()],
        ),
    ):
        with pytest.raises(RuntimeError, match="registration"):
            ops.bind(handle, status)
        assert not hasattr(ops, "source")
        ops.bind(handle, status)
        assert g.match is torch.ops.custom.npu_avsg_match.resident
        assert ops.source.data_ptr() == old.data_ptr()
        g.status.zero_()
        rt.host_cache = new
        ops.bind(handle, torch.full_like(status, -1))
        assert g.status.data_ptr() != status.data_ptr()
        assert ops.source.data_ptr() == new.data_ptr()
        assert (g.status == -1).all()
        assert g.status.shape == (2, 2 * rt.region_stride)


@pytest.mark.parametrize(
    ("dtype", "size", "width", "queries", "cause"),
    [
        (torch.bfloat16, 512, 128, 4, "INT8"),
        (torch.int8, 512, 128, 5, "MTP0-3"),
        (torch.int8, 512, 32, 4, "aligned"),
        (torch.int8, 2048, 192, 4, "divisible"),
        (torch.int8, 768, 128, 4, "power-of-two"),
    ],
)
def test_invalid_config_fails_before_any_host_mapping(dtype, size, width, queries, cause):
    ops = AVSGOps(None, NS(max_topk=width, max_union_rows=queries * width), attention_block_stride=256)
    rt = NS(
        kv_dtype=dtype,
        region_stride=size,
        hot=NS(block_size=128),
        is_group_leader=True,
        hot_block_table=torch.zeros((2, size // 128), dtype=torch.int32),
    )
    with pytest.raises(ValueError, match=cause):
        ops.bind(NS(runtime=rt), None)


@pytest.mark.parametrize("avsg", [False, True])
def test_c8_decode_length_uses_plan_end_only_with_avsg(avsg):
    from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl

    ends = torch.tensor([4, 8, 12, 12], dtype=torch.int32)
    cap = torch.tensor([81920], dtype=torch.int32)
    workspace = NS(query_end=ends[-1:])
    ops = NS(attention_lengths=(torch.arange(17, dtype=torch.int32), cap), attention_capacity=81920)
    if avsg:
        ops.uses_avsg = True
        ops.workspace = workspace
    q = torch.zeros((16, 8, 512))
    meta = NS(
        num_prefills=0,
        num_decode_tokens=16,
        num_decodes=4,
        req_id_per_token=torch.zeros(16),
        query_start_loc=torch.tensor([0, 4, 8, 12, 16]),
        seq_lens=torch.tensor([124, 156, 92, 0]),
        cum_query_lens=ends,
        block_size=128,
    )
    table = torch.zeros((4, 2), dtype=torch.int32)
    indices = torch.zeros((16, 128), dtype=torch.int32)
    cache = NS(
        runtime=NS(cache_ops=ops, is_group_leader=True), source_block_table=table, swap_in=Mock(return_value=indices)
    )
    impl = NS(
        hisparse_cache=cache,
        index_group=Mock(),
        index_group_index=0,
        enable_sparse_sfa_c8=True,
        _attention_physical=Mock(return_value=q),
    )
    for leader in (True, False):
        cache.runtime.is_group_leader = leader
        AscendHiSparseImpl._execute_sparse_flash_attention_process(impl, q, None, None, indices, meta, None, None)
        actual_q, actual_k = impl._attention_physical.call_args.kwargs["lengths"]
        assert actual_q.tolist() == ([12] if avsg else [16])
        assert actual_k is cap
        if avsg:
            assert actual_q.data_ptr() == ends[-1:].data_ptr()


def test_load_extension_preserves_native_bindings(tmp_path, monkeypatch):
    pkg = tmp_path / "custom_ops"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("raise AssertionError('would replace torch_npu operators')")
    ext = pkg / ("custom_ops_lib" + EXTENSION_SUFFIXES[0])
    ext.touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "custom_ops", raising=False)
    packet = NS()

    def install(path):
        assert path == str(ext)
        packet.npu_avsg_match = NS(resident=Mock())
        packet.npu_avsg_copy = Mock()

    with (
        patch.object(torch.ops, "custom", packet),
        patch.object(torch.ops, "load_library", side_effect=install) as loader,
    ):
        assert cache_ops._load_avsg() is packet.npu_avsg_match.resident
        assert cache_ops._load_avsg() is packet.npu_avsg_match.resident
        loader.assert_called_once_with(str(ext))


def test_reject_old_avsg_extension():
    with (
        patch.object(torch.ops, "custom", NS(npu_avsg_copy=Mock(), npu_avsg_match=NS(default=Mock()))),
        patch.object(cache_ops, "find_spec", return_value=None),
        pytest.raises(RuntimeError, match="npu_avsg_match.resident"),
    ):
        cache_ops._load_avsg()
