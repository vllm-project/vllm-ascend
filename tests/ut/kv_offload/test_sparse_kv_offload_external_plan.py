from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zlib import adler32

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("torch_npu")
pytest.importorskip("memfabric_hybrid")

from vllm.config import CUDAGraphMode  # noqa: E402

from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl  # noqa: E402
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import (  # noqa: E402
    sparse_kv_offload_manager as manager_module,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.request_identity import (  # noqa: E402
    RequestIdentityRegistry,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (  # noqa: E402
    FSA_EXTERNAL_PLAN_READY_MARKER,
    FSA_PAIRED_SELECTION_COPY_MARKER,
    FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
    FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT,
    FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT,
    SparseKVOffloadManager,
    update_sparse_kv_offload_metadata,
)


@pytest.mark.parametrize(
    ("capturing", "runtime_mode", "expected"),
    [
        (False, CUDAGraphMode.NONE, False),
        (True, CUDAGraphMode.NONE, True),
        (False, CUDAGraphMode.FULL, True),
    ],
)
def test_v2_offload_graph_detection_uses_extra_context(capturing, runtime_mode, expected):
    forward_context = SimpleNamespace(cudagraph_runtime_mode=runtime_mode)
    with (
        patch("vllm_ascend.attention.sfa_kv_offload.is_forward_context_available", return_value=True),
        patch("vllm_ascend.attention.sfa_kv_offload.get_forward_context", return_value=forward_context),
        patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=capturing)),
    ):
        assert AscendSFAKVOffloadImpl._in_graph_runtime() is expected


def test_v2_sparse_offload_metadata_accepts_numpy_query_boundaries():
    copied = []
    req_ids = SimpleNamespace(
        np=np.full(4, -1, dtype=np.int64),
        copy_to_gpu=lambda count: copied.append(("req_ids", count)),
    )
    token_to_req = SimpleNamespace(
        np=np.full(8, -1, dtype=np.int32),
        copy_to_gpu=lambda count: copied.append(("token_to_req", count)),
    )
    request_identity = RequestIdentityRegistry()

    update_sparse_kv_offload_metadata(
        num_tokens=3,
        num_reqs=2,
        num_tokens_padded=6,
        num_reqs_padded=4,
        req_ids=["first", "second"],
        query_start_loc=np.array([0, 2, 3], dtype=np.int32),
        offload_req_ids_tensor=req_ids,
        offload_token_to_req=token_to_req,
        request_identity=request_identity,
    )

    assert req_ids.np.tolist() == [
        request_identity.get_or_create("first"),
        request_identity.get_or_create("second"),
        0,
        0,
    ]
    assert token_to_req.np[:6].tolist() == [0, 0, 1, 0, 0, 0]
    assert copied == [("req_ids", 4), ("token_to_req", 6)]


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize(
    "next_request_id",
    ["234054828099429543", "471754017250656876", "304399536143223879"],
)
def test_fallback_owner_change_invalidates_colliding_and_reincarnated_requests(capturing, next_request_id):
    first_request_id = "234054828099429543"
    assert adler32(first_request_id.encode()) == adler32(next_request_id.encode())
    registry = RequestIdentityRegistry()
    first_owner = registry.get_or_create(first_request_id)
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    topk = 4
    status = torch.tensor([[[0, 1, 2, 3, 64]]], dtype=torch.int32)
    membership = torch.zeros((1, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT), dtype=torch.int16)
    control = membership[
        :,
        FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
        + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
    ]
    control.fill_(123)
    last_req_ids = torch.tensor([first_owner], dtype=torch.int64)
    metadata = SimpleNamespace(
        req_ids_tensor=torch.tensor([first_owner], dtype=torch.int64),
        token_to_req=torch.tensor([0], dtype=torch.int32),
    )

    def invalidate(seq_len, query_len):
        impl._invalidate_fused_overlap_selection_rows(
            status,
            membership,
            last_req_ids,
            metadata,
            num_tokens=1,
            num_reqs=1,
            topk_count=topk,
            seq_lens=torch.tensor([seq_len], dtype=torch.int32),
            cum_query_lens=torch.tensor([query_len], dtype=torch.int32),
        )

    with patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=capturing)):
        # Same-owner decode preserves resident history and its membership data.
        invalidate(seq_len=64, query_len=1)
        assert status.tolist() == [[[0, 1, 2, 3, 64]]]
        assert bool((control == 123).all())

        # Same-owner MTP rejects only the rewritten suffix, keeping its prefix.
        invalidate(seq_len=4, query_len=2)
        assert status.tolist() == [[[0, 1, -1, -1, 64]]]
        assert bool((control == -1).all())

        status.copy_(torch.tensor([[[0, 1, 2, 3, 64]]], dtype=torch.int32))
        control.fill_(123)
        registry.remove(first_request_id)
        next_owner = registry.get_or_create(next_request_id)
        assert next_owner != first_owner
        metadata.req_ids_tensor[0] = next_owner
        invalidate(seq_len=64, query_len=1)

    assert status.tolist() == [[[-1, -1, -1, -1, -1]]]
    assert bool((control == -1).all())
    assert last_req_ids.tolist() == [next_owner]


@pytest.mark.parametrize("device_block_table", [False, True])
def test_fused_dense_fill_accepts_v1_cpu_or_v2_tensor_block_table(device_block_table):
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.topk_buffers_k = [torch.empty((1, 512, 4), dtype=torch.int8)]
    manager.topk_buffers_v = [torch.empty((1, 512, 4), dtype=torch.int8)]
    manager.copy_sfa_host_bases = [torch.tensor([[1000], [2000]], dtype=torch.int64)]
    manager.copy_sfa_device_bases = [torch.tensor([[3000], [4000]], dtype=torch.int64)]
    manager.copy_sfa_kv = MagicMock()
    block_table = torch.tensor([[1, 3]], dtype=torch.int32)
    if not device_block_table:
        block_table = block_table.numpy()

    manager.dense_fill_copy_sfa_rows({0: (0, 200)}, block_size=128, block_table=block_table)

    sources, destinations, lengths, count = manager.copy_sfa_kv.call_args.args
    assert sources.tolist() == [1512, 2536, 2512, 3536]
    assert destinations.tolist() == [3000, 3512, 4000, 4512]
    assert lengths.tolist() == [512, 288, 512, 288]
    assert count.tolist() == [4]


def test_fused_dense_fill_tensor_block_table_promotes_offsets_without_to():
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.topk_buffers_k = [torch.empty((1, 512, 4), dtype=torch.int8)]
    manager.topk_buffers_v = [torch.empty((1, 512, 4), dtype=torch.int8)]
    manager.copy_sfa_host_bases = [torch.tensor([[1000], [2000]], dtype=torch.int64)]
    manager.copy_sfa_device_bases = [torch.tensor([[3000], [4000]], dtype=torch.int64)]
    manager.copy_sfa_kv = MagicMock()
    block_table = torch.tensor([[17_000_000]], dtype=torch.int32)

    original_to = torch.Tensor.to

    def to_without_block_table_copy(tensor, *args, **kwargs):
        # Reject casts/transfers of the table and its views, while allowing
        # the copy operator's lengths to be converted to int32.
        assert tensor.untyped_storage().data_ptr() != block_table.untyped_storage().data_ptr()
        return original_to(tensor, *args, **kwargs)

    with patch.object(torch.Tensor, "to", new=to_without_block_table_copy):
        manager.dense_fill_copy_sfa_rows({0: (0, 128)}, block_size=128, block_table=block_table)

    sources, destinations, lengths, count = manager.copy_sfa_kv.call_args.args
    assert sources.dtype == torch.int64
    assert sources.tolist() == [8_704_001_000, 8_704_002_000]
    assert destinations.dtype == torch.int64
    assert destinations.tolist() == [3000, 4000]
    assert lengths.dtype == torch.int32
    assert lengths.tolist() == [512, 512]
    assert count.dtype == torch.int32
    assert count.tolist() == [2]


def test_fused_dense_fill_rejects_tensor_block_table_on_another_device():
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.topk_buffers_k = [torch.empty((1, 512, 4), dtype=torch.int8)]
    manager.topk_buffers_v = [torch.empty((1, 512, 4), dtype=torch.int8)]
    block_table = torch.empty((1, 1), dtype=torch.int32, device="meta")

    with pytest.raises(ValueError, match="same device"):
        manager.dense_fill_copy_sfa_rows({0: (0, 128)}, block_size=128, block_table=block_table)


def _make_sparse_kv_ops():
    return SimpleNamespace(
        sparse_kv_warmup_lru_resident_threads=MagicMock(return_value=8),
        sparse_kv_lru_resident_compact_with_plan_stable_rows=MagicMock(),
        sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows=MagicMock(),
    )


def _make_plan_manager():
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.use_fused_overlap = True
    manager.tp_rank = 0
    manager.topk = 4
    manager.topk_buffer_size = 8
    manager.max_model_len = 64
    manager.max_num_topk_rows = 4
    manager.lru_workspace_threads = 2
    manager.layer_name_to_offload_id = {
        "layer.0": 0,
        "layer.1": 1,
        "layer.2": 2,
        "layer.3": 3,
        "layer.4": 4,
    }
    manager.lru_req_ids_cpu = torch.empty(4, dtype=torch.int64)
    manager.lru_topk_indices_cpu = torch.empty((4, 4), dtype=torch.int32)
    manager.lru_stable_prefix_lens_cpu = torch.empty(4, dtype=torch.int32)
    manager.lru_visible_seq_lens_cpu = torch.empty(4, dtype=torch.int32)
    manager.lru_physical_row_workspace = torch.arange(12, dtype=torch.int32)
    manager.fused_plan_metadata_npu = torch.zeros(5, dtype=torch.int32)
    manager.fused_plan_status_npu = manager.fused_plan_metadata_npu[:1]
    manager.fused_plan_current_linear_slots_npu = manager.fused_plan_metadata_npu[1:]
    manager.current_kv_by_layer = {}
    manager.producer_writeback_layers = set()
    manager.fused_overlap_membership_map = None
    manager.fused_overlap_membership_map_rows = 0
    manager.fused_overlap_plan_owner_layer_id = None
    manager.fused_overlap_plan_topk = None
    manager.fused_overlap_plan_num_tokens = 0
    manager.fused_overlap_plan_membership_map = None
    pointer_names = (
        "lru_req_ids_ptr",
        "lru_topk_indices_ptr",
        "lru_stable_prefix_lens_ptr",
        "lru_visible_seq_lens_ptr",
        "lru_current_slots_ptr",
        "lru_token_mark_workspace_ptr",
        "lru_token_pos_workspace_ptr",
        "lru_slot_workspace_ptr",
        "lru_miss_position_workspace_ptr",
        "lru_epochs_ptr",
        "lru_physical_row_workspace_ptr",
    )
    for pointer, name in enumerate(pointer_names, start=101):
        setattr(manager, name, pointer)
    manager.lru_last_req_ids_ptrs = [201 + layer for layer in range(5)]
    manager.lru_slot_to_token_ptrs = [211 + layer for layer in range(5)]
    manager.lru_slots_ptrs = [221 + layer for layer in range(5)]
    manager.lru_miss_count_ptrs = [231 + layer for layer in range(5)]
    manager.lru_miss_tokens_ptrs = [241 + layer for layer in range(5)]
    manager.lru_miss_slots_ptrs = [251 + layer for layer in range(5)]
    manager.tp_group = MagicMock()
    return manager


def test_external_lru_planner_thread_warmup_runs_on_tp0():
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.use_fused_overlap = True
    manager.tp_rank = 0
    manager.lru_workspace_threads = 8
    sparse_kv_ops = _make_sparse_kv_ops()

    with patch.object(manager_module, "_sparse_kv_ops", return_value=sparse_kv_ops):
        assert manager._warmup_external_lru_planner_threads() == 8

    sparse_kv_ops.sparse_kv_warmup_lru_resident_threads.assert_called_once_with(8)


@pytest.mark.parametrize(
    ("use_fused_overlap", "tp_rank"),
    [(False, 0), (True, 1)],
)
def test_external_lru_planner_thread_warmup_is_gated(
    use_fused_overlap,
    tp_rank,
):
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.use_fused_overlap = use_fused_overlap
    manager.tp_rank = tp_rank
    manager.lru_workspace_threads = 8
    sparse_kv_ops = _make_sparse_kv_ops()

    with patch.object(manager_module, "_sparse_kv_ops", return_value=sparse_kv_ops):
        assert manager._warmup_external_lru_planner_threads() == 0

    sparse_kv_ops.sparse_kv_warmup_lru_resident_threads.assert_not_called()


def test_mapped_membership_allocation_initializes_external_plan_control():
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.use_fused_overlap = True
    manager.topk = 2048
    manager.tp_rank = 0
    manager.tp_group = MagicMock()
    real_zeros = torch.zeros

    def cpu_zeros(*args, **kwargs):
        kwargs["device"] = "cpu"
        return real_zeros(*args, **kwargs)

    with (
        patch.object(manager_module.torch, "zeros", side_effect=cpu_zeros),
        patch.object(
            manager_module.offload,
            "empty",
            side_effect=lambda shape, dtype, pin_memory: torch.empty(shape, dtype=dtype),
        ),
    ):
        membership = manager.allocate_fused_overlap_membership_map(3)
        membership_again = manager.allocate_fused_overlap_membership_map(3)

    assert membership.shape == (3, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT)
    assert membership_again.data_ptr() == membership.data_ptr()
    assert membership.dtype == torch.int16
    control = membership[
        :,
        FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
        + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
    ]
    assert control[:, 0].tolist() == [-1, -1, -1]
    assert control[:, 1].tolist() == [FSA_EXTERNAL_PLAN_READY_MARKER] * 3
    assert control[:, 2].tolist() == [2048] * 3
    assert control[:, 3].tolist() == [14336] * 3
    assert control[:, 7].tolist() == [FSA_PAIRED_SELECTION_COPY_MARKER] * 3
    manager.tp_group.broadcast.assert_called_once()
    manager.tp_group.barrier.assert_called_once_with()


def test_external_lru_plan_is_reused_by_three_skip_layers_and_replanned_at_owner():
    manager = _make_plan_manager()
    sparse_kv_ops = _make_sparse_kv_ops()
    membership = torch.full(
        (4, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
        -1,
        dtype=torch.int16,
    )
    topk = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    req_ids = torch.tensor([101], dtype=torch.int64)
    stable_prefix_lens = torch.tensor([10], dtype=torch.int32)
    visible_seq_lens = torch.tensor([11], dtype=torch.int32)

    common_args = dict(
        num_tokens=1,
        topk_indices_npu=topk,
        req_ids_npu=req_ids,
        stable_prefix_lens_npu=stable_prefix_lens,
        visible_seq_lens_npu=visible_seq_lens,
        selection_membership_map=membership,
        capturing=False,
    )
    with patch.object(manager_module, "_sparse_kv_ops", return_value=sparse_kv_ops):
        assert manager.prepare_fused_overlap_external_plan(layer_name="layer.0", skip_topk=False, **common_args)
        for layer_id in range(1, 4):
            assert manager.prepare_fused_overlap_external_plan(
                layer_name=f"layer.{layer_id}", skip_topk=True, **common_args
            )

        planner = sparse_kv_ops.sparse_kv_lru_resident_compact_with_plan_stable_rows
        assert planner.call_count == 1
        manager.tp_group.broadcast.assert_called_once_with(manager.fused_plan_metadata_npu, src=0)
        assert manager.fused_overlap_plan_owner_layer_id == 0

        assert manager.prepare_fused_overlap_external_plan(layer_name="layer.4", skip_topk=False, **common_args)
        assert planner.call_count == 2
        assert planner.call_args_list[-1].args[4] == manager.lru_slot_to_token_ptrs[4]
        assert manager.fused_overlap_plan_owner_layer_id == 4


def test_eager_external_plan_copies_inputs_and_preserves_cpp_argument_order():
    manager = _make_plan_manager()
    sparse_kv_ops = _make_sparse_kv_ops()
    membership = torch.full(
        (4, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
        -1,
        dtype=torch.int16,
    )
    topk = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], dtype=torch.int32)
    req_ids = torch.tensor([101, 202], dtype=torch.int64)
    stable_prefix_lens = torch.tensor([10, 20], dtype=torch.int32)
    visible_seq_lens = torch.tensor([11, 21], dtype=torch.int32)

    with patch.object(manager_module, "_sparse_kv_ops", return_value=sparse_kv_ops):
        assert manager.prepare_fused_overlap_external_plan(
            layer_name="layer.0",
            num_tokens=2,
            topk_indices_npu=topk,
            req_ids_npu=req_ids,
            stable_prefix_lens_npu=stable_prefix_lens,
            visible_seq_lens_npu=visible_seq_lens,
            selection_membership_map=membership,
            capturing=False,
        )

    torch.testing.assert_close(manager.lru_topk_indices_cpu[:2], topk)
    torch.testing.assert_close(manager.lru_req_ids_cpu[:2], req_ids)
    torch.testing.assert_close(manager.lru_stable_prefix_lens_cpu[:2], stable_prefix_lens)
    torch.testing.assert_close(manager.lru_visible_seq_lens_cpu[:2], visible_seq_lens)
    plan_start = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - manager.topk
    planner = sparse_kv_ops.sparse_kv_lru_resident_compact_with_plan_stable_rows
    planner.assert_called_once_with(
        manager.lru_req_ids_ptr,
        manager.lru_last_req_ids_ptrs[0],
        manager.lru_topk_indices_ptr,
        manager.lru_stable_prefix_lens_ptr,
        manager.lru_slot_to_token_ptrs[0],
        manager.lru_slots_ptrs[0],
        manager.lru_current_slots_ptr,
        manager.lru_miss_count_ptrs[0],
        manager.lru_miss_tokens_ptrs[0],
        manager.lru_miss_slots_ptrs[0],
        manager.lru_token_mark_workspace_ptr,
        manager.lru_token_pos_workspace_ptr,
        manager.lru_slot_workspace_ptr,
        manager.lru_miss_position_workspace_ptr,
        manager.lru_epochs_ptr,
        manager.lru_physical_row_workspace_ptr,
        manager.max_num_topk_rows,
        membership[:, plan_start:].data_ptr(),
        membership.stride(0),
        2,
        manager.topk,
        manager.topk_buffer_size,
        manager.max_model_len,
        manager.lru_workspace_threads,
        manager.lru_workspace_threads,
        manager.lru_visible_seq_lens_ptr,
    )
    manager.tp_group.broadcast.assert_called_once_with(manager.fused_plan_metadata_npu, src=0)


def test_capture_external_plan_and_current_kv_use_separate_side_streams():
    manager = _make_plan_manager()
    sparse_kv_ops = _make_sparse_kv_ops()
    manager.current_kv_save_stream = MagicMock()
    manager.fused_plan_stream = MagicMock()
    current_stream = MagicMock()
    input_event = object()
    current_stream.record_event.return_value = input_event
    membership = torch.full(
        (4, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
        -1,
        dtype=torch.int16,
    )
    topk = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    req_ids = torch.tensor([101], dtype=torch.int64)
    stable_prefix_lens = torch.tensor([10], dtype=torch.int32)
    visible_seq_lens = torch.tensor([11], dtype=torch.int32)
    manager._offload_new_kv_on_current_stream = MagicMock()

    with (
        patch.object(manager_module.torch_npu.npu, "current_stream", return_value=current_stream),
        patch.object(
            manager_module.torch_npu.npu,
            "stream",
            side_effect=lambda _: nullcontext(),
        ),
        patch.object(manager_module, "_sparse_kv_ops", return_value=sparse_kv_ops),
    ):
        manager.offload_new_kv(
            layer_name="layer.0",
            slot_mapping=torch.tensor([0]),
            k_cache_cpu=torch.empty(1),
            v_cache_cpu=torch.empty(1),
            k_cache_npu=None,
            v_cache_npu=None,
            k=torch.empty(1),
            v=torch.empty(1),
            capturing=True,
        )
        assert manager.prepare_fused_overlap_external_plan(
            layer_name="layer.0",
            num_tokens=1,
            topk_indices_npu=topk,
            req_ids_npu=req_ids,
            stable_prefix_lens_npu=stable_prefix_lens,
            visible_seq_lens_npu=visible_seq_lens,
            selection_membership_map=membership,
            capturing=True,
        )
        manager.inject_current_kv_into_selection = MagicMock()
        manager.wait_for_current_kv_writeback(capturing=True)

    assert current_stream.record_event.call_count == 2
    manager.current_kv_save_stream.wait_event.assert_called_once_with(input_event)
    manager.fused_plan_stream.wait_event.assert_called_once_with(input_event)
    sparse_kv_ops.sparse_kv_enqueue_lru_resident_compact_with_plan_stable_rows.assert_called_once()
    manager.tp_group.broadcast.assert_called_once_with(manager.fused_plan_metadata_npu, src=0)
    current_stream.wait_stream.assert_called_once_with(manager.current_kv_save_stream)
    assert manager.current_kv_by_layer[0][0].numel() == 1
    assert manager.current_kv_by_layer[0][1].numel() == 1


def test_capture_without_fused_overlap_stays_on_current_stream():
    manager = _make_plan_manager()
    manager.use_fused_overlap = False
    manager.current_kv_save_stream = MagicMock()
    manager.fused_plan_stream = MagicMock()
    current_stream = MagicMock()
    manager._offload_new_kv_on_current_stream = MagicMock()

    with patch.object(
        manager_module.torch_npu.npu,
        "current_stream",
        return_value=current_stream,
    ):
        manager.offload_new_kv(
            layer_name="layer.0",
            slot_mapping=torch.tensor([0]),
            k_cache_cpu=torch.empty(1),
            v_cache_cpu=torch.empty(1),
            k_cache_npu=None,
            v_cache_npu=None,
            k=torch.empty(1),
            v=torch.empty(1),
            capturing=True,
        )
        manager.wait_for_current_kv_writeback(capturing=True)

    manager._offload_new_kv_on_current_stream.assert_called_once()
    current_stream.record_event.assert_not_called()
    current_stream.wait_stream.assert_not_called()
    manager.current_kv_save_stream.wait_event.assert_not_called()
    manager.fused_plan_stream.wait_event.assert_not_called()


@pytest.mark.parametrize("producer_writeback", [False, True])
def test_current_kv_injection_uses_planner_linear_slots_and_sentinel(producer_writeback):
    manager = _make_plan_manager()
    manager.topk_buffer_size = 4
    k, rope = (
        torch.tensor([[10.0, 11.0], [20.0, 21.0]]),
        torch.tensor([[30.0], [40.0]]),
    )
    manager.tp_size = 2
    manager.fused_overlap_plan_owner_layer_id = 1
    manager._offload_new_kv_on_current_stream = MagicMock()
    manager.offload_new_kv(
        "layer.0", torch.tensor([0, 1]), None, None, None, None, k, rope, writeback_in_producer=producer_writeback
    )
    assert manager._offload_new_kv_on_current_stream.call_count == int(not producer_writeback)
    manager.fused_plan_current_linear_slots_npu[:2].copy_(torch.tensor([6, 3]))
    selection_kv = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    selection_rope = torch.arange(8, dtype=torch.float32).reshape(8, 1)

    def scatter(destination, indices, updates):
        destination.index_copy_(0, indices.reshape(-1).to(torch.int64), updates)

    with patch.object(
        manager_module.torch_npu, "npu_scatter_nd_update_", side_effect=scatter, create=True
    ) as scatter_op:
        manager.inject_current_kv_into_selection(
            layer_name="layer.0",
            num_tokens=2,
            selection_kv_cache=selection_kv,
            selection_k_rope=selection_rope,
            capturing=False,
        )

    torch.testing.assert_close(selection_kv[6], torch.tensor([10.0, 11.0]))
    torch.testing.assert_close(selection_rope[6], torch.tensor([30.0]))
    torch.testing.assert_close(selection_kv[3], torch.tensor([20.0, 21.0]))
    torch.testing.assert_close(selection_rope[3], torch.tensor([40.0]))
    torch.testing.assert_close(selection_kv[0], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(selection_rope[0], torch.tensor([0.0]))
    assert scatter_op.call_count == 2
    if producer_writeback:
        manager.tp_group.broadcast.assert_called_once_with(manager.fused_plan_status_npu, src=0)
    else:
        manager.tp_group.broadcast.assert_not_called()


def test_producer_writeback_skips_current_kv_save_stream_in_capture():
    manager = _make_plan_manager()
    manager.current_kv_save_stream = MagicMock()
    current_stream = MagicMock()
    input_event = object()
    current_stream.record_event.return_value = input_event
    manager._offload_new_kv_on_current_stream = MagicMock()
    k = torch.ones((2, 4), dtype=torch.bfloat16)
    rope = torch.ones((2, 2), dtype=torch.bfloat16)

    with (
        patch.object(manager_module.torch_npu.npu, "current_stream", return_value=current_stream),
        patch.object(manager_module.torch_npu.npu, "stream", side_effect=lambda _: nullcontext()),
    ):
        manager.offload_new_kv(
            layer_name="layer.0",
            slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
            k_cache_cpu=None,
            v_cache_cpu=None,
            k_cache_npu=None,
            v_cache_npu=None,
            k=k,
            v=rope,
            capturing=True,
            writeback_in_producer=True,
        )
        manager.wait_for_current_kv_writeback(capturing=True, layer_name="layer.0")

        current_stream.record_event.assert_not_called()
        manager.current_kv_save_stream.wait_event.assert_not_called()
        current_stream.wait_stream.assert_not_called()
        manager._offload_new_kv_on_current_stream.assert_not_called()
        assert 0 in manager.producer_writeback_layers
        assert manager.current_kv_by_layer[0] == (k, rope)

        # The next layer writes back on the save stream and waits for completion.
        manager.offload_new_kv(
            layer_name="layer.1",
            slot_mapping=torch.tensor([0, 1], dtype=torch.int32),
            k_cache_cpu=torch.empty(1),
            v_cache_cpu=torch.empty(1),
            k_cache_npu=None,
            v_cache_npu=None,
            k=k,
            v=rope,
            capturing=True,
            writeback_in_producer=False,
        )
        manager.wait_for_current_kv_writeback(capturing=True, layer_name="layer.1")

    current_stream.record_event.assert_called_once()
    manager.current_kv_save_stream.wait_event.assert_called_once_with(input_event)
    current_stream.wait_stream.assert_called_once_with(manager.current_kv_save_stream)
    assert 1 not in manager.producer_writeback_layers


def test_register_kv_caches_validates_fused_overlap_cpu_pools_and_caches_capacity():
    def _make_manager() -> SparseKVOffloadManager:
        manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
        manager.use_fused_overlap = True
        manager.use_fused_copy_sfa = False
        manager.tp_rank = 0
        manager.block_size = 4
        manager.topk_buffer_size = 8
        manager.max_num_tokens = 4
        manager.max_num_topk_rows = 4
        manager.kv_cache_config = SimpleNamespace(num_blocks=2)
        manager.tp_group = MagicMock()

        def _register_offload_layers(caches) -> None:
            manager.offload_layer_names = list(caches)
            manager.layer_name_to_offload_id = {name: layer_id for layer_id, name in enumerate(caches)}
            manager.num_layers = len(caches)

        manager._register_offload_layers = _register_offload_layers
        manager._init_fused_overlap_planner = MagicMock()
        return manager

    real_zeros = torch.zeros
    real_tensor = torch.tensor

    def _cpu_zeros(*args, **kwargs):
        kwargs["device"] = "cpu"
        return real_zeros(*args, **kwargs)

    def _cpu_tensor(*args, **kwargs):
        kwargs["device"] = "cpu"
        return real_tensor(*args, **kwargs)

    topk_k = torch.empty((1, 8, 1, 4), dtype=torch.bfloat16)
    topk_v = torch.empty((1, 8, 1, 2), dtype=torch.bfloat16)
    k_cpu = torch.empty((2, 4, 1, 4), dtype=torch.bfloat16)
    v_cpu = torch.empty((2, 4, 1, 2), dtype=torch.bfloat16)

    manager = _make_manager()
    with (
        patch.object(manager_module.torch, "zeros", side_effect=_cpu_zeros),
        patch.object(manager_module.torch, "tensor", side_effect=_cpu_tensor),
        patch.object(manager_module.torch_npu.npu, "Stream", return_value=MagicMock()),
    ):
        manager.register_kv_caches({"layer.0": (None, None, k_cpu, v_cpu, topk_k, topk_v)})

    assert manager.cpu_kv_token_capacities == [8]
    assert manager.gvas_k_bases == [k_cpu.data_ptr()]
    assert manager.gvas_v_bases == [v_cpu.data_ptr()]

    # Non-contiguous CPU pool, mismatched K/V capacities, and wrong width must fail.
    non_contig_k = torch.empty((2, 4, 1, 8), dtype=torch.bfloat16)[..., ::2]
    mismatched_v = torch.empty((3, 4, 1, 2), dtype=torch.bfloat16)
    wrong_width_k = torch.empty((2, 4, 1, 8), dtype=torch.bfloat16)
    for bad_k, bad_v in ((non_contig_k, v_cpu), (k_cpu, mismatched_v), (wrong_width_k, v_cpu)):
        with pytest.raises(ValueError, match="CPU KV"):
            _make_manager().register_kv_caches({"layer.0": (None, None, bad_k, bad_v, topk_k, topk_v)})
