# SPDX-License-Identifier: Apache-2.0
# FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-runnable unit tests for ``offload_shared_indexer_only``.

Covers the pure pieces of the shared-indexer-only offload mode rebuilt on the
fused_overlap pipeline:

1. ``SparseKVOffloadConfig`` validation (requires ``use_fused_overlap`` -
   this branch has no fused Copy-SFA path, so the requirement is the inverse
   of the newer branch's rule);
2. the manager layer split (offloaded shared layers vs device-resident full
   layers), the shared-indexer group runtime (side-stream state, per-member
   pre-copy dispatch through ``npu_lim_copy_descriptors``) and the early
   external-plan launch at owner time;
3. ``AscendSFAKVOffloadImpl`` gating: resident layers never take the offload
   exec_kv path and drive the group onboarding; SP-padded resident attention;
4. the PD read thread's per-rank destination behavior (full layers pull the
   whole block list into rank-local HBM, shared layers keep the D-TP split).

NPU streams and events are monkeypatched so no memfabric or NPU runtime is
needed.
"""

import os
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
pytest.importorskip("torch_npu")
pytest.importorskip("memfabric_hybrid")

from vllm_ascend.ascend_config import SparseKVOffloadConfig  # noqa: E402
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import (  # noqa: E402
    sparse_kv_offload_manager as manager_module,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (  # noqa: E402
    FS_GROUP_KV_DIM_MAX,
    FS_GROUP_ROPE_DIM_MAX,
    SparseKVOffloadManager,
)

BLOCK = 128
ROWS = 8
TOPK = 4
CAPACITY = 8

_MANAGER_MODULE = "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager"
_IMPL_MODULE = "vllm_ascend.attention.sfa_kv_offload"
# Heavy import chains (attention impl, v1 model runner) resolve only against
# a real vllm install; skip them in the local CPU stub bootstrap.
_SKIP_HEAVY = pytest.mark.skipif(
    os.environ.get("FSA_CPU_STUB_RUN") == "1",
    reason="heavy vllm import chain; run in CI with a real vllm install",
)


class _RecordingEvent:
    def __init__(self):
        self.recorded = 0
        self.waited = 0

    def record(self):
        self.recorded += 1

    def wait(self):
        self.waited += 1


class _RecordingStream:
    def __init__(self, device=None):
        self.device = device
        self.recorded_events = []
        self.waited_events = []
        self.waited_streams = []

    def record_event(self, event=None):
        self.recorded_events.append(event)
        if event is not None and hasattr(event, "record"):
            event.record()
        return event

    def wait_event(self, event):
        self.waited_events.append(event)

    def wait_stream(self, other):
        self.waited_streams.append(other)

    def synchronize(self):
        pass


class _nullstream:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@contextmanager
def _npu_stubs():
    """Stub the torch_npu stream/event surface used by the group runtime."""
    with (
        patch(
            f"{_MANAGER_MODULE}.torch_npu.npu.Stream",
            side_effect=lambda device=None: _RecordingStream(device),
        ),
        patch(
            f"{_MANAGER_MODULE}.torch_npu.npu.Event",
            side_effect=lambda: _RecordingEvent(),
        ),
        patch(
            f"{_MANAGER_MODULE}.torch_npu.npu.current_stream",
            side_effect=lambda: _RecordingStream(),
        ),
        patch(f"{_MANAGER_MODULE}.torch_npu.npu.stream", side_effect=lambda s: _nullstream()),
        patch("torch.Tensor.record_stream", lambda self, stream: None),
    ):
        yield


@contextmanager
def _forward_context(ctx: Any):
    with (
        patch(f"{_MANAGER_MODULE}.get_forward_context", return_value=ctx),
        patch(f"{_MANAGER_MODULE}.is_forward_context_available", return_value=True),
    ):
        yield


def _shared_only_vllm_config():
    model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(index_topk=TOPK),
        max_model_len=4096,
    )
    parallel_config = SimpleNamespace(
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_index=0,
    )
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=parallel_config,
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False),
        use_v2_model_runner=False,
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        speculative_config=None,
    )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def test_shared_indexer_only_requires_fused_overlap_pipeline():
    # This branch's only fused decode pipeline is the fused_overlap
    # operator, so offload_shared_indexer_only is expressed as a requirement
    # on use_fused_overlap (inverse of the newer branch's Copy-SFA rule).
    with pytest.raises(ValueError, match="offload_shared_indexer_only requires"):
        SparseKVOffloadConfig(_shared_only_vllm_config(), {"enabled": True, "offload_shared_indexer_only": True})
    with pytest.raises(ValueError, match="miss_onboard_mode"):
        SparseKVOffloadConfig(_shared_only_vllm_config(), {"enabled": True, "miss_onboard_mode": "bogus"})
    with pytest.raises(ValueError, match="miss_onboard_mode=side_stream requires"):
        SparseKVOffloadConfig(_shared_only_vllm_config(), {"enabled": True, "miss_onboard_mode": "side_stream"})


def test_shared_indexer_only_accepts_fused_overlap_pipeline():
    config = SparseKVOffloadConfig(
        _shared_only_vllm_config(),
        {
            "enabled": True,
            "use_fused_overlap": True,
            "offload_shared_indexer_only": True,
            "topk_buffer_size": 4096,
            "dram_size_per_dp_GB": 256,
        },
    )
    assert config.offload_shared_indexer_only
    assert config.use_fused_overlap
    assert not config.use_side_stream_onboard
    config_side = SparseKVOffloadConfig(
        _shared_only_vllm_config(),
        {
            "enabled": True,
            "use_fused_overlap": True,
            "offload_shared_indexer_only": True,
            "miss_onboard_mode": "side_stream",
            "topk_buffer_size": 4096,
            "dram_size_per_dp_GB": 256,
        },
    )
    assert config_side.use_side_stream_onboard


def test_shared_indexer_only_defaults_off():
    config = SparseKVOffloadConfig(_shared_only_vllm_config(), {"enabled": True})
    assert not config.offload_shared_indexer_only
    assert config.miss_onboard_mode == "inline"
    assert not config.use_side_stream_onboard


# ---------------------------------------------------------------------------
# Manager: layer split
# ---------------------------------------------------------------------------
def _kv_caches_for_split():
    shared = [f"model.layers.{i}.self_attn" for i in (1, 2, 4)]
    full = [f"model.layers.{i}.self_attn" for i in (0, 3)]
    cache = torch.empty(64, dtype=torch.int8)
    caches = {name: (cache, cache, cache, cache, cache, cache) for name in shared}
    full_k = torch.empty(48, dtype=torch.int8)
    full_v = torch.empty(32, dtype=torch.int8)
    for name in full:
        caches[name] = (full_k, full_v)
    caches["model.indexer.0"] = (cache,)
    return caches, shared, full, full_k, full_v


def test_register_splits_full_resident_layers():
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.num_target_layers = 5
    manager.tp_rank = 0
    manager.kv_cache_config = SimpleNamespace(num_blocks=16)
    caches, shared, full, full_k, full_v = _kv_caches_for_split()
    with patch.object(SparseKVOffloadManager, "_as_cache_tuple", staticmethod(lambda x: x)):
        manager._register_offload_layers(caches, full_resident_layer_names=full)
    assert manager.offload_layer_names == shared
    assert manager.full_resident_layer_names == full
    assert manager.layer_name_to_offload_id == {name: idx for idx, name in enumerate(shared)}
    assert manager.full_resident_k_bases == [full_k.data_ptr(), full_k.data_ptr()]
    assert manager.full_resident_v_bases == [full_v.data_ptr(), full_v.data_ptr()]
    assert manager.full_resident_block_lens == [(48 // 16, 32 // 16)] * 2


def test_register_without_resident_layers_keeps_legacy_order():
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.num_target_layers = 3
    manager.tp_rank = 0
    manager.kv_cache_config = SimpleNamespace(num_blocks=16)
    caches, shared, _, _, _ = _kv_caches_for_split()
    caches.pop("model.layers.0.self_attn")
    caches.pop("model.layers.3.self_attn")
    with patch.object(SparseKVOffloadManager, "_as_cache_tuple", staticmethod(lambda x: x)):
        manager._register_offload_layers(caches)
    assert manager.offload_layer_names == [name for name in caches if "indexer" not in name]
    assert manager.full_resident_layer_names == []


# ---------------------------------------------------------------------------
# Manager: shared-indexer group runtime
# ---------------------------------------------------------------------------
def _make_group_manager():
    manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
    manager.block_size = BLOCK
    manager.topk_buffer_size = CAPACITY
    manager.topk = TOPK
    manager.max_num_topk_rows = ROWS
    manager.max_model_len = 4096
    manager.tp_rank = 0
    manager.tp_size = 1
    manager.use_fused_overlap = True
    manager.fs_head_dim_k = 512
    manager.fs_head_dim_v = 64
    manager._fs_group_states = {}
    manager._fs_group_by_member = {}
    manager._fs_group_side_stream = None
    manager._fs_group_params = None
    manager._fs_copy_op_resolved = manager_module._FS_COPY_OP_UNRESOLVED
    manager.layer_name_to_offload_id = {
        "owner.attn": 0,
        "m0.attn": 1,
        "m1.attn": 2,
        "m2.attn": 3,
    }
    manager.gvas_k_bases = [11000, 21000, 31000, 41000]
    manager.gvas_v_bases = [12000, 22000, 32000, 42000]
    manager.addr_k_bases = [51000, 61000, 71000, 81000]
    manager.addr_v_bases = [52000, 62000, 72000, 82000]
    manager.topk_buffers_k = [SimpleNamespace(device=torch.device("cpu"))]
    return manager


@contextmanager
def _copy_op_available(op):
    namespace = SimpleNamespace(npu_lim_copy_descriptors=op)
    with patch.object(torch.ops, "_C_ascend", namespace, create=True):
        yield


def test_configure_fs_groups_without_op_is_inline_noop():
    manager = _make_group_manager()
    with _npu_stubs():  # torch.ops._C_ascend stays absent on a CPU build
        manager.configure_fs_groups({"owner.attn": ["m0.attn", "m1.attn"]})
    assert not manager.fs_group_onboard_ready
    assert manager._fs_group_states == {}
    assert manager._fs_copy_op_resolved is None


def test_configure_fs_groups_builds_runtime_state():
    manager = _make_group_manager()
    with _npu_stubs(), _copy_op_available(MagicMock()):
        manager.configure_fs_groups({"owner.attn": ["m0.attn", "m1.attn"]})
    assert manager.fs_group_onboard_ready
    state = manager._fs_group_states["owner.attn"]
    assert state.member_names == ["m0.attn", "m1.attn"]
    assert manager._fs_group_by_member == {"m0.attn": "owner.attn", "m1.attn": "owner.attn"}
    # params = [block_size, capacity, miss_stride, kv_dim, rope_dim, row_capacity]
    assert manager._fs_group_params.tolist() == [BLOCK, CAPACITY, TOPK, 512, 64, ROWS]
    assert state.host_ptrs["m0.attn"].tolist() == [21000, 22000]
    assert state.dev_ptrs["m1.attn"].tolist() == [71000, 72000]
    assert state.last_launch_token is None


def test_configure_fs_groups_rejects_oversized_head_dims():
    manager = _make_group_manager()
    manager.fs_head_dim_k = FS_GROUP_KV_DIM_MAX + 1
    with (
        _npu_stubs(),
        _copy_op_available(MagicMock()),
        pytest.raises(RuntimeError, match="LCD_KV_DIM_MAX"),
    ):
        manager.configure_fs_groups({"owner.attn": ["m0.attn"]})
    manager = _make_group_manager()
    manager.fs_head_dim_v = FS_GROUP_ROPE_DIM_MAX + 1
    with (
        _npu_stubs(),
        _copy_op_available(MagicMock()),
        pytest.raises(RuntimeError, match="LCD_ROPE_DIM_MAX"),
    ):
        manager.configure_fs_groups({"owner.attn": ["m0.attn"]})


def test_configure_fs_groups_empty_map_is_noop():
    manager = _make_group_manager()
    with _npu_stubs(), _copy_op_available(MagicMock()):
        manager.configure_fs_groups({})
        manager.configure_fs_groups({"owner.attn": []})
    assert not manager.fs_group_onboard_ready
    assert manager._fs_group_states == {}


def _make_owner_impl(layer_name: str):
    impl = SimpleNamespace()
    impl._offload_layer_name = lambda: layer_name
    return impl


def test_launch_fs_group_onboard_inline_fallback_without_op():
    manager = _make_group_manager()
    owner = _make_owner_impl("owner.attn")
    with _npu_stubs(), _forward_context(SimpleNamespace(capturing=False)):
        # Not configured (op unavailable): the launch is a silent no-op and
        # members keep the inline miss path.
        manager.launch_fs_group_onboard(
            owner,
            torch.zeros(2, 1, TOPK, dtype=torch.int32),
            MagicMock(),
        )
    assert not manager.fs_group_launched_for(SimpleNamespace(_offload_layer_name=lambda: "m0.attn"))


def _prepare_launch_mocks(manager, num_tokens=2):
    """Fill the plan/staging state the launch path touches on fused_plan_stream."""
    n = num_tokens
    manager.fused_async_plan = True
    manager.current_kv_save_stream = _RecordingStream()
    manager.fused_plan_stream = _RecordingStream()
    manager.fused_plan_metadata_npu = torch.zeros(1 + ROWS, dtype=torch.int32)
    manager.fused_plan_status_npu = manager.fused_plan_metadata_npu[:1]
    manager.fused_plan_current_linear_slots_npu = manager.fused_plan_metadata_npu[1:]
    manager.fused_overlap_plan_owner_layer_id = None
    manager.fused_overlap_plan_topk = None
    manager.fused_overlap_plan_num_tokens = 0
    manager.fused_overlap_plan_membership_map = None
    manager.fused_overlap_plan_step_token = None
    manager.fused_overlap_membership_map = torch.full(
        (ROWS, manager_module.FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT), -1, dtype=torch.int16
    )
    manager.fused_overlap_membership_map_rows = ROWS
    manager.fs_group_plan_staging_npu = torch.zeros(ROWS * (3 * TOPK + 1), dtype=torch.int32)
    manager.fs_group_plan_counts_npu = manager.fs_group_plan_staging_npu[:ROWS]
    manager.fs_group_plan_tokens_npu = manager.fs_group_plan_staging_npu[ROWS : ROWS * (TOPK + 1)].view(ROWS, TOPK)
    manager.fs_group_plan_slots_npu = manager.fs_group_plan_staging_npu[ROWS * (TOPK + 1) : ROWS * (2 * TOPK + 1)].view(
        ROWS, TOPK
    )
    manager.fs_group_plan_phys_npu = manager.fs_group_plan_staging_npu[-ROWS:]
    manager.fs_group_dst_slots_npu = torch.zeros(ROWS * TOPK, dtype=torch.int32).view(ROWS, TOPK)
    manager.fs_group_capacity_row = torch.ones(1, TOPK, dtype=torch.int32) * CAPACITY
    manager.lru_miss_count_cpu_list = [torch.zeros(ROWS, dtype=torch.int32) for _ in range(4)]
    manager.lru_miss_tokens_cpu_list = [torch.zeros(ROWS, TOPK, dtype=torch.int32) for _ in range(4)]
    manager.lru_miss_slots_cpu_list = [torch.zeros(ROWS, TOPK, dtype=torch.int32) for _ in range(4)]
    manager.lru_physical_row_workspace = torch.zeros(ROWS * 3, dtype=torch.int32)
    # Simulate the planner output for the plan-owner member (m0.attn, layer 1):
    # row0 misses tokens (5, 9) into slots (1, 2), row1 misses token 7 into slot 0.
    manager.lru_miss_count_cpu_list[1][:2] = torch.tensor([2, 1], dtype=torch.int32)
    manager.lru_miss_tokens_cpu_list[1][0, :2] = torch.tensor([5, 9], dtype=torch.int32)
    manager.lru_miss_tokens_cpu_list[1][1, 0] = 7
    manager.lru_miss_slots_cpu_list[1][0, :2] = torch.tensor([1, 2], dtype=torch.int32)
    manager.lru_miss_slots_cpu_list[1][1, 0] = 0
    manager.lru_physical_row_workspace[:2] = torch.tensor([3, 1], dtype=torch.int32)
    manager.lru_topk_indices_cpu = torch.zeros(ROWS, TOPK, dtype=torch.int32)
    manager.lru_req_ids_cpu = torch.zeros(ROWS, dtype=torch.int64)
    manager.lru_stable_prefix_lens_cpu = torch.zeros(ROWS, dtype=torch.int32)
    manager.lru_visible_seq_lens_cpu = torch.zeros(ROWS, dtype=torch.int32)
    for attr in (
        "lru_req_ids_ptr",
        "lru_topk_indices_ptr",
        "lru_stable_prefix_lens_ptr",
        "lru_current_slots_ptr",
        "lru_token_mark_workspace_ptr",
        "lru_token_pos_workspace_ptr",
        "lru_slot_workspace_ptr",
        "lru_miss_position_workspace_ptr",
        "lru_epochs_ptr",
        "lru_physical_row_workspace_ptr",
        "lru_visible_seq_lens_ptr",
    ):
        setattr(manager, attr, 0)
    manager.lru_last_req_ids_ptrs = [0] * 4
    manager.lru_slot_to_token_ptrs = [0] * 4
    manager.lru_slots_ptrs = [0] * 4
    manager.lru_miss_count_ptrs = [0] * 4
    manager.lru_miss_tokens_ptrs = [0] * 4
    manager.lru_miss_slots_ptrs = [0] * 4
    manager.sparse_kv_offload_cpp = MagicMock()
    manager.tp_group = MagicMock()
    manager.lru_workspace_threads = 1
    manager.max_num_tokens = 64

    width = 4
    common_inputs = SimpleNamespace(
        current_req_ids=torch.arange(n, dtype=torch.int64),
        stable_prefix_lens=torch.zeros(n, dtype=torch.int32),
        full_kv_actual_seq=torch.arange(1, n + 1, dtype=torch.int32),
        full_kv_block_table=torch.arange(n * width, dtype=torch.int32).view(n, width),
    )
    topk_indices = torch.zeros(n, 1, TOPK, dtype=torch.int32)
    return n, width, common_inputs, topk_indices


def test_launch_fs_group_onboard_launches_per_member_copy():
    manager = _make_group_manager()
    op = MagicMock()
    with _npu_stubs(), _copy_op_available(op):
        manager.configure_fs_groups({"owner.attn": ["m0.attn", "m1.attn"]})
    state = manager._fs_group_states["owner.attn"]
    n, width, common_inputs, topk_indices = _prepare_launch_mocks(manager)
    ctx = SimpleNamespace(capturing=False)
    owner = _make_owner_impl("owner.attn")
    with _npu_stubs(), _forward_context(ctx):
        manager.launch_fs_group_onboard(owner, topk_indices, common_inputs)

    # One pre-copy kernel launch per member, on the side stream.
    assert op.call_count == 2
    member_calls = {call.args[4].tolist()[0]: call for call in op.call_args_list}
    assert set(member_calls) == {21000, 31000}  # gvas_k bases of m0/m1
    first = member_calls[21000]
    tokens, dst_slots, counts, block_table, host_ptrs, dev_ptrs, params, geometry = first.args
    assert tokens.shape == (n, TOPK)
    assert counts.tolist()[:2] == [2, 1]
    assert block_table.shape == (n, width)
    assert host_ptrs.tolist() == [21000, 22000]
    assert dev_ptrs.tolist() == [61000, 62000]
    assert params.tolist() == [BLOCK, CAPACITY, TOPK, 512, 64, ROWS]
    assert geometry.data_ptr() == state.active_geometry.data_ptr()
    assert state.active_geometry.tolist() == [n, width]
    # Destination slots fold the physical row map:
    # dst = physical_row * capacity + slot.
    # The fold fills the whole row (phys * capacity + slot); entries at or
    # beyond the row's miss count are skipped by the kernel's count bound.
    assert dst_slots[0].tolist() == [3 * CAPACITY + 1, 3 * CAPACITY + 2, 3 * CAPACITY, 3 * CAPACITY]
    assert dst_slots[1].tolist() == [CAPACITY, CAPACITY, CAPACITY, CAPACITY]
    assert state.last_launch_token is ctx
    # The external plan ran for the plan-owner member (m0.attn, layer 1) and
    # mirrors/broadcast landed on fused_plan_stream.
    manager.sparse_kv_offload_cpp.enqueue_lru_resident_compact_with_plan_stable_rows.assert_called_once()
    # The group launch marks assigned misses as resident so the member
    # kernels skip the inline host-pool gather (pre-copy replaces it).
    assert (
        manager.sparse_kv_offload_cpp.enqueue_lru_resident_compact_with_plan_stable_rows.call_args.kwargs.get(
            "mark_misses_resident"
        )
        is True
    )
    assert manager.fused_overlap_plan_owner_layer_id == 1
    assert manager.fs_group_plan_counts_npu[:n].tolist()[:2] == [2, 1]
    assert manager.tp_group.broadcast.call_count >= 1


def test_launch_bounds_stale_rows_by_active_geometry():
    manager = _make_group_manager()
    op = MagicMock()
    with _npu_stubs(), _copy_op_available(op):
        manager.configure_fs_groups({"owner.attn": ["m0.attn", "m1.attn"]})
    state = manager._fs_group_states["owner.attn"]
    n, width, common_inputs, topk_indices = _prepare_launch_mocks(manager, num_tokens=2)
    # Stale miss counts beyond the live rows must never be copied: the
    # geometry input bounds the kernel loop by the live row count.
    manager.lru_miss_count_cpu_list[1][5] = 3
    ctx = SimpleNamespace(capturing=False)
    with _npu_stubs(), _forward_context(ctx):
        manager.launch_fs_group_onboard(_make_owner_impl("owner.attn"), topk_indices, common_inputs)
    assert state.active_geometry.tolist() == [n, width]


def test_plan_owner_member_skips_duplicate_planner_run():
    manager = _make_group_manager()
    op = MagicMock()
    with _npu_stubs(), _copy_op_available(op):
        manager.configure_fs_groups({"owner.attn": ["m0.attn", "m1.attn"]})
    n, _, common_inputs, topk_indices = _prepare_launch_mocks(manager)
    ctx = SimpleNamespace(capturing=False)
    with _npu_stubs(), _forward_context(ctx):
        manager.launch_fs_group_onboard(_make_owner_impl("owner.attn"), topk_indices, common_inputs)
        # The plan-owner member's own forward pass later in the same step
        # must not run the planner a second time.
        assert manager.prepare_fused_overlap_external_plan(
            "m0.attn",
            n,
            topk_indices.squeeze(1),
            common_inputs.current_req_ids,
            common_inputs.stable_prefix_lens,
            common_inputs.full_kv_actual_seq,
            manager.fused_overlap_membership_map,
            capturing=False,
            skip_topk=True,
        )
    assert manager.sparse_kv_offload_cpp.enqueue_lru_resident_compact_with_plan_stable_rows.call_count == 1


def test_launched_for_requires_same_forward_context():
    manager = _make_group_manager()
    op = MagicMock()
    with _npu_stubs(), _copy_op_available(op):
        manager.configure_fs_groups({"owner.attn": ["m0.attn", "m1.attn"]})
    n, _, common_inputs, topk_indices = _prepare_launch_mocks(manager)
    manager._fs_group_states["owner.attn"]  # noqa: B015 - keep state alive for clarity
    ctx = SimpleNamespace(capturing=False)
    member = _make_owner_impl("m0.attn")
    other_member = _make_owner_impl("m2.attn")
    with _npu_stubs(), _forward_context(ctx):
        assert not manager.fs_group_launched_for(member)
        manager.launch_fs_group_onboard(_make_owner_impl("owner.attn"), topk_indices, common_inputs)
        assert manager.fs_group_launched_for(member)
        # A layer outside the group never reports launched.
        assert not manager.fs_group_launched_for(other_member)
        # The wait joins fused_plan_stream: the pre-copy kernels now run
        # there (CANN capture requires origin-joined streams), so the member
        # is ordered after both the plan and the copies.
        waiting_stream = _RecordingStream()
        with patch(
            f"{_MANAGER_MODULE}.torch_npu.npu.current_stream",
            return_value=waiting_stream,
        ):
            manager.wait_fs_group_onboard(member)
        assert waiting_stream.waited_streams == [manager.fused_plan_stream]
        # A later pass (new ForwardContext identity) is not pre-onboarded.
        later_ctx = SimpleNamespace(capturing=False)
        with _forward_context(later_ctx):
            assert not manager.fs_group_launched_for(member)


def test_wait_fs_group_onboard_unknown_member_is_noop():
    manager = _make_group_manager()
    with patch(f"{_MANAGER_MODULE}.torch_npu.npu.current_stream") as current:
        manager.wait_fs_group_onboard(_make_owner_impl("unknown.attn"))
    current.assert_not_called()


# ---------------------------------------------------------------------------
# Impl gating (heavy imports: CI-only)
# ---------------------------------------------------------------------------
@_SKIP_HEAVY
def test_is_full_resident_layer_truth_table():
    from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl

    assert AscendSFAKVOffloadImpl.is_full_resident_layer(
        offload_shared_indexer_only=True, skip_topk=False, is_mtp_layer=False
    )
    assert not AscendSFAKVOffloadImpl.is_full_resident_layer(
        offload_shared_indexer_only=True, skip_topk=True, is_mtp_layer=False
    )
    # The MTP draft layer is device-resident together with the full layers:
    # its offload flow (pool writeback, plan reuse, stream joins) leaves the
    # draft pass entirely.
    assert AscendSFAKVOffloadImpl.is_full_resident_layer(
        offload_shared_indexer_only=True, skip_topk=False, is_mtp_layer=True
    )
    assert AscendSFAKVOffloadImpl.is_full_resident_layer(
        offload_shared_indexer_only=True, skip_topk=True, is_mtp_layer=True
    )
    assert not AscendSFAKVOffloadImpl.is_full_resident_layer(
        offload_shared_indexer_only=False, skip_topk=True, is_mtp_layer=True
    )
    assert not AscendSFAKVOffloadImpl.is_full_resident_layer(
        offload_shared_indexer_only=False, skip_topk=False, is_mtp_layer=False
    )


def _make_impl(**attrs):
    from vllm_ascend.attention.sfa_kv_offload import AscendSFAKVOffloadImpl

    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    for key, value in attrs.items():
        setattr(impl, key, value)
    return impl


@_SKIP_HEAVY
def test_resident_impl_exec_kv_takes_standard_path():
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    impl = _make_impl(lim_full_resident=True)
    kv_cache = ("k", "v")
    sentinel = object()
    with patch.object(AscendSFAImpl, "exec_kv", return_value=sentinel) as super_exec:
        result = impl.exec_kv("kv", "cos", "sin", kv_cache, "slots", SimpleNamespace())
    assert result is sentinel
    super_exec.assert_called_once_with("kv", "cos", "sin", kv_cache, "slots", SimpleNamespace())


@_SKIP_HEAVY
def test_resident_impl_attention_pads_topk_and_launches_group_onboard():
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    impl = _make_impl(
        lim_full_resident=True,
        use_fused_overlap=True,
        use_side_stream_onboard=True,
        _lim_share_members=[object()],
        _lim_topk_pad_zeros=None,
        layer_name="owner.attn",
        _current_layer_name="owner.attn",
        local_num_heads=1,
        sfa_sparse_topk=TOPK,
    )
    attn_metadata = SimpleNamespace(
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=0,
        req_ids_tensor=torch.arange(2),
        token_to_req=torch.arange(2),
        block_table=torch.zeros(2, 4),
    )
    topk = torch.zeros(2, 1, TOPK, dtype=torch.int32)  # SP pad: query rows 3 > topk rows 2
    launch = MagicMock()
    plan_run = MagicMock()
    super_attn = MagicMock(return_value="attn")
    with (
        patch(f"{_IMPL_MODULE}.get_sparse_kv_offload_manager") as get_manager,
        patch.object(AscendSFAImpl, "_execute_sparse_flash_attention_process", super_attn),
        patch.object(impl.__class__, "_run_group_plan_for_members", plan_run),
        patch.object(
            impl.__class__,
            "_prepare_fused_overlap_decode_common_inputs",
            return_value=SimpleNamespace(full_kv_block_table=torch.zeros(2, 4)),
        ),
    ):
        manager = MagicMock()
        manager.fs_group_onboard_ready = True
        manager.launch_fs_group_onboard = launch
        manager._get_offload_layer_id = lambda name: 0
        get_manager.return_value = manager
        result = impl._execute_sparse_flash_attention_process(
            torch.zeros(3, 8),
            torch.zeros(3, 4),
            ("k", "v"),
            topk,
            attn_metadata,
            torch.arange(1, 3),
            torch.arange(4, 6),
        )
    assert result == "attn"
    launch.assert_called_once()
    call_owner = launch.call_args.args[0]
    assert call_owner is impl
    padded = super_attn.call_args.args[3]
    assert padded.shape[0] == 3
    assert padded[2:].sum() == 0


@_SKIP_HEAVY
def test_resident_impl_skips_launch_without_members_or_side_stream():
    from vllm_ascend.attention.sfa_v1 import AscendSFAImpl

    impl = _make_impl(
        lim_full_resident=True,
        use_fused_overlap=False,
        use_side_stream_onboard=False,
        _lim_share_members=[object()],
        _lim_topk_pad_zeros=None,
        layer_name="owner.attn",
        _current_layer_name="owner.attn",
    )
    attn_metadata = SimpleNamespace(
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        req_ids_tensor=torch.arange(1),
        token_to_req=torch.arange(1),
    )
    with (
        patch(f"{_IMPL_MODULE}.get_sparse_kv_offload_manager") as get_manager,
        patch.object(AscendSFAImpl, "_execute_sparse_flash_attention_process", return_value="attn") as super_attn,
    ):
        manager = MagicMock()
        get_manager.return_value = manager
        impl._execute_sparse_flash_attention_process(
            torch.zeros(1, 8),
            torch.zeros(1, 4),
            ("k", "v"),
            torch.zeros(1, 1, TOPK, dtype=torch.int32),
            attn_metadata,
            torch.arange(1, 2),
            torch.arange(4, 5),
        )
    manager.launch_fs_group_onboard.assert_not_called()
    super_attn.assert_called_once()


# ---------------------------------------------------------------------------
# Model runner group binding (heavy imports: CI-only)
# ---------------------------------------------------------------------------
@_SKIP_HEAVY
def test_runner_binds_layer_groups_and_full_resident_names():
    pytest.importorskip("vllm_ascend.worker.model_runner_v1")
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    owner = _make_impl(
        layer_name=None,
        _is_mtp_layer=False,
        lim_shared_only=True,
        skip_topk=False,
        lim_full_resident=False,
        _lim_share_members=[],
        topk_indices_buffer=torch.zeros(4),
    )
    member = _make_impl(
        layer_name=None,
        _is_mtp_layer=False,
        lim_shared_only=True,
        skip_topk=True,
        lim_full_resident=False,
        _lim_share_members=[],
        topk_indices_buffer=owner.topk_indices_buffer,
    )
    owner_layer = SimpleNamespace(impl=owner)
    member_layer = SimpleNamespace(impl=member)
    runner = SimpleNamespace(
        sparse_kv_offload_enabled=True,
        sparse_kv_offload_config=SimpleNamespace(use_fused_overlap=True, offload_shared_indexer_only=True),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=8)),
        compilation_config=SimpleNamespace(
            static_forward_context={
                "model.layers.1.self_attn": owner_layer,
                "model.layers.2.self_attn": member_layer,
            }
        ),
    )
    NPUModelRunner._bind_sparse_offload_layer_groups(runner)
    # Layer names bound from the forward context; MTP classification applied;
    # resident flag re-derived for the full (owner) layer only.
    assert owner.layer_name == "model.layers.1.self_attn"
    assert member.layer_name == "model.layers.2.self_attn"
    assert owner.lim_full_resident and not member.lim_full_resident
    assert owner._lim_share_members == [member]
    assert runner._lim_shared_only_groups == {"model.layers.1.self_attn": ["model.layers.2.self_attn"]}
    assert runner._lim_shared_only_owner_impls["model.layers.1.self_attn"] is owner
    # Full-resident name list comes from the re-derived flags.
    runner.sparse_kv_offload_enabled = True
    runner.sparse_kv_offload_config = SimpleNamespace(offload_shared_indexer_only=True)
    full_names = NPUModelRunner._full_resident_offload_layer_names(runner)
    assert full_names == ["model.layers.1.self_attn"]


@_SKIP_HEAVY
def test_runner_binding_skips_when_fused_overlap_disabled():
    pytest.importorskip("vllm_ascend.worker.model_runner_v1")
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    runner = SimpleNamespace(
        sparse_kv_offload_enabled=True,
        sparse_kv_offload_config=SimpleNamespace(use_fused_overlap=False),
        model_config=SimpleNamespace(hf_config=SimpleNamespace(num_hidden_layers=8)),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    NPUModelRunner._bind_sparse_offload_layer_groups(runner)
    assert runner._lim_shared_only_groups == {}


# ---------------------------------------------------------------------------
# PD read thread: per-rank destinations (CI-only: heavy deps)
# ---------------------------------------------------------------------------
def test_per_rank_dest_pulls_whole_block_list_without_tp_split():
    pytest.importorskip("zmq")
    pytest.importorskip("msgspec")
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.read_thread import (
        ConsumerReadState,
        MembPullReadThread,
    )

    thread = MembPullReadThread.__new__(MembPullReadThread)
    thread.tp_rank = 1
    thread._state = ConsumerReadState(
        num_blocks=16,
        tp_size=2,
        layer_metadata={},
        main_name_to_idx={},
        cpu_pools=[],
        main_gva_bases=[(3000, 4000)],
        main_block_lens=[(10, 20)],
        indexer_tensors=[],
        indexer_scale_tensors=[],
        dest_blocks_by_req={"req-0": ([10, 11, 12, 13], [])},
        per_rank_dest=[True],
        topk_base_index=[-1],
    )
    layer = {
        "layer_name": "model.layers.0.self_attn",
        "pool_idx": 0,
        "offload_id": -1,
        "per_rank_dest": True,
        "p_k_base": 1000,
        "p_v_base": 2000,
        "p_k_len": 10,
        "p_v_len": 20,
        "k_cpu_ptr": 3000,
        "v_cpu_ptr": 4000,
        "indexer": None,
        "scale": None,
    }
    local_ptrs, peer_ptrs, lengths, info = thread._build_req_descriptors(layer, "req-0", [10, 11, 12, 13], [], True)
    # Full-resident layer on a non-zero rank: the whole contributor block
    # list is pulled into this rank's HBM (no _tp_block_range split).
    assert info["n_main"] == 4
    assert info["d_main_ids"] == [10, 11, 12, 13]
    # Contiguous K blocks (and V blocks) coalesce into one run per tensor.
    assert peer_ptrs == [1000 + 10 * 10, 2000 + 10 * 20]
    assert local_ptrs == [3000 + 10 * 10, 4000 + 10 * 20]
    assert lengths == [4 * 10, 4 * 20]


def test_shared_pool_layers_keep_tp_split_and_first_contributor_gate():
    pytest.importorskip("zmq")
    pytest.importorskip("msgspec")
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.read_thread import (
        ConsumerReadState,
        MembPullReadThread,
    )

    thread = MembPullReadThread.__new__(MembPullReadThread)
    thread.tp_rank = 1
    thread._state = ConsumerReadState(
        num_blocks=16,
        tp_size=2,
        layer_metadata={},
        main_name_to_idx={},
        cpu_pools=[],
        main_gva_bases=[(3000, 4000)],
        main_block_lens=[(10, 20)],
        indexer_tensors=[],
        indexer_scale_tensors=[],
        dest_blocks_by_req={"req-0": ([10, 11, 12, 13], [])},
        per_rank_dest=[False],
        topk_base_index=[0],
    )
    layer = {
        "layer_name": "model.layers.0.self_attn",
        "pool_idx": 0,
        "offload_id": 0,
        "per_rank_dest": False,
        "p_k_base": 1000,
        "p_v_base": 2000,
        "p_k_len": 10,
        "p_v_len": 20,
        "k_cpu_ptr": 3000,
        "v_cpu_ptr": 4000,
        "indexer": None,
        "scale": None,
    }
    # group_member_idx=1 on a shared-pool layer: no main pull at all.
    local_ptrs, peer_ptrs, lengths, info = thread._build_req_descriptors(
        layer, "req-0", [10, 11, 12, 13], [], False, group_member_idx=1
    )
    assert local_ptrs == [] and peer_ptrs == []
    assert info["n_main"] == 0
