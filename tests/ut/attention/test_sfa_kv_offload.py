"""Regression tests for SFA KV-offload attention metadata."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.layers.attention.mla_attention import MLAAttention  # noqa: E402
from vllm.v1.kv_cache_interface import MLAAttentionSpec  # noqa: E402

from vllm_ascend.ascend_config import draft_config_context  # noqa: E402
from vllm_ascend.attention.attention_v1 import AscendAttentionState  # noqa: E402
from vllm_ascend.attention.mla_v1 import AscendMLAAttention  # noqa: E402
from vllm_ascend.attention.sfa_kv_offload import (  # noqa: E402
    AscendSFAKVOffloadImpl,
    AscendSFAKVOffloadMetadataBuilder,
    AscendSFAOffloadMetadata,
)
from vllm_ascend.attention.sfa_v1 import (  # noqa: E402
    AscendSFABackend,
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (  # noqa: E402
    FSA_EXTERNAL_PLAN_READY_MARKER,
    FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
    FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT,
    FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT,
)


@pytest.mark.parametrize("layer_name", ["model.layers.0.self_attn.attn", "model.layers.78.self_attn.attn"])
@pytest.mark.parametrize("defer_wait", [False, True])
def test_exec_kv_offload_always_completes_compute_and_cache_write(defer_wait, layer_name):
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    k_nope, k_pe = torch.ones(2, 4), torch.ones(2, 2)
    impl._is_decode_only = MagicMock(return_value=True)
    impl._compute_kv_only = MagicMock(return_value=(k_nope, k_pe))
    impl._offload_layer_name = MagicMock(return_value=layer_name)
    impl._cpu_cache_pair = MagicMock(return_value=(torch.empty(1), torch.empty(1)))
    impl._in_graph_runtime = MagicMock(return_value=False)
    # A bound layer name keeps the registry guard on the host-offload path
    # (the patched manager reports it registered).
    impl.layer_name = layer_name
    slots = torch.arange(2)
    metadata = SimpleNamespace(fused_copy_sfa_enabled=False)
    with patch("vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager") as get_manager:
        manager = get_manager.return_value
        result = impl.exec_kv(k_nope, k_pe, k_pe, (), slots, metadata, defer_wait=defer_wait)
        assert isinstance(result, tuple)
        assert result[0] is k_pe and result[1] is k_nope
        impl._compute_kv_only.assert_called_once_with(k_nope, k_pe, k_pe)
        manager.offload_new_kv.assert_called_once()
        assert manager.offload_new_kv.call_args.kwargs["layer_name"] == layer_name
        assert manager.offload_new_kv.call_args.kwargs["slot_mapping"] is slots
        assert manager.offload_new_kv.call_args.kwargs["k"] is k_nope
        assert manager.offload_new_kv.call_args.kwargs["v"] is k_pe


def _make_boundary_decode_metadata():
    return SimpleNamespace(
        max_query_len=1,
        num_reqs=1,
        num_actual_tokens=1,
        query_start_loc_cpu=torch.tensor([0, 1]),
        is_prefilling=torch.tensor([True]),
        req_ids_tensor=torch.tensor([7]),
        token_to_req=torch.tensor([0]),
    )


@pytest.mark.parametrize(
    ("kv_transfer_config", "expected"),
    [
        (None, False),
        (SimpleNamespace(is_kv_consumer=False, is_kv_producer=True), False),
        (SimpleNamespace(is_kv_consumer=True, is_kv_producer=True), False),
        (SimpleNamespace(is_kv_consumer=True, is_kv_producer=False), True),
    ],
)
def test_pd_decode_consumer_is_derived_from_kv_role(kv_transfer_config, expected):
    vllm_config = SimpleNamespace(kv_transfer_config=kv_transfer_config)
    with (
        patch.object(AscendSFAMetadataBuilder, "__init__", return_value=None) as init,
        patch(
            "vllm_ascend.attention.sfa_kv_offload.get_ascend_config",
            return_value=SimpleNamespace(
                sparse_kv_offload_config=SimpleNamespace(use_fused_copy_sfa=False, delayed_d2h=False)
            ),
        ),
    ):
        builder = AscendSFAKVOffloadMetadataBuilder(
            kv_cache_spec=None,
            layer_names=[],
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )

    assert builder.is_pd_decode_consumer is expected
    assert init.call_args.args[4] is AscendSFAOffloadMetadata
    assert "copy_sfa_seq_lens" in AscendSFAOffloadMetadata.__dataclass_fields__
    assert "copy_sfa_seq_lens" not in AscendSFAMetadata.__dataclass_fields__


@pytest.mark.parametrize(
    ("is_pd_decode_consumer", "expected_decodes", "expected_prefills"),
    [
        (True, 1, 0),
        (False, 0, 1),
    ],
)
def test_boundary_token_classification_depends_on_pd_decode_role(
    is_pd_decode_consumer,
    expected_decodes,
    expected_prefills,
):
    builder = AscendSFAKVOffloadMetadataBuilder.__new__(AscendSFAKVOffloadMetadataBuilder)
    builder.use_fused_copy_sfa = False
    builder.decode_threshold = 1
    builder.is_pd_decode_consumer = is_pd_decode_consumer
    metadata = SimpleNamespace(attn_state=AscendAttentionState.DecodeOnly)

    with patch(
        "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
        return_value=False,
    ):
        builder._populate_offload_metadata(metadata, _make_boundary_decode_metadata())

    assert metadata.num_decodes == expected_decodes
    assert metadata.num_prefills == expected_prefills
    assert metadata.num_decode_tokens == expected_decodes
    assert metadata.req_ids_tensor.tolist() == [7]
    assert metadata.token_to_req.tolist() == [0]
    assert AscendSFAKVOffloadImpl._is_decode_only(metadata) is is_pd_decode_consumer


def test_pd_decode_consumer_still_rejects_long_prefill_classification():
    builder = AscendSFAKVOffloadMetadataBuilder.__new__(AscendSFAKVOffloadMetadataBuilder)
    builder.use_fused_copy_sfa = False
    builder.decode_threshold = 1
    builder.is_pd_decode_consumer = True
    metadata = SimpleNamespace()
    common_metadata = _make_boundary_decode_metadata()
    common_metadata.max_query_len = 2
    common_metadata.num_actual_tokens = 2
    common_metadata.query_start_loc_cpu = torch.tensor([0, 2])

    with patch(
        "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
        return_value=False,
    ):
        builder._populate_offload_metadata(metadata, common_metadata)

    assert metadata.num_decodes == 0
    assert metadata.num_prefills == 1
    assert metadata.num_decode_tokens == 0


def _make_draft_decode_metadata(max_query_len: int):
    common = _make_boundary_decode_metadata()
    common.max_query_len = max_query_len
    common.num_actual_tokens = max_query_len
    common.query_start_loc_cpu = torch.tensor([0, max_query_len])
    common.is_prefilling = torch.tensor([False])
    # attn_utils derives a per-layer variant for the MTP draft layers and marks
    # it with copy_sfa_draft_index so the offload keeps the reuse path.
    common.copy_sfa_draft_index = 0
    return common


@pytest.mark.parametrize(
    ("max_query_len", "expected_state"),
    [
        (1, AscendAttentionState.DecodeOnly),
        (4, AscendAttentionState.SpecDecoding),
    ],
)
def test_draft_decode_batch_is_never_classified_as_prefill(max_query_len, expected_state):
    builder = AscendSFAKVOffloadMetadataBuilder.__new__(AscendSFAKVOffloadMetadataBuilder)
    builder.use_fused_copy_sfa = False
    builder.decode_threshold = 4
    builder.is_pd_decode_consumer = True
    builder.copy_sfa_metadata_steps = 4
    # build_attn_state labels a 1+num_spec token draft batch ChunkedPrefill.
    metadata = SimpleNamespace(attn_state=AscendAttentionState.ChunkedPrefill)

    with patch(
        "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
        return_value=False,
    ):
        builder._populate_offload_metadata(metadata, _make_draft_decode_metadata(max_query_len))

    assert metadata.num_prefills == 0
    assert metadata.num_decodes == 1
    assert metadata.attn_state is expected_state
    assert AscendSFAKVOffloadImpl._is_decode_only(metadata)


def test_prefill_batch_keeps_its_attention_state():
    builder = AscendSFAKVOffloadMetadataBuilder.__new__(AscendSFAKVOffloadMetadataBuilder)
    builder.use_fused_copy_sfa = False
    builder.decode_threshold = 4
    builder.is_pd_decode_consumer = True
    builder.copy_sfa_metadata_steps = 4
    metadata = SimpleNamespace(attn_state=AscendAttentionState.ChunkedPrefill)
    common = _make_draft_decode_metadata(8)
    del common.copy_sfa_draft_index

    with patch(
        "vllm_ascend.attention.utils.is_pd_decode_recompute_scheduler_enabled",
        return_value=False,
    ):
        builder._populate_offload_metadata(metadata, common)

    assert metadata.num_prefills == 1
    assert metadata.attn_state is AscendAttentionState.ChunkedPrefill


def _make_fused_overlap_impl() -> AscendSFAKVOffloadImpl:
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl.block_size = 4
    impl.local_num_heads = 2
    impl.lru_resident_capacity = 8
    impl.sfa_sparse_topk = 4
    impl.max_num_topk_rows = 4
    impl.scale = 0.5
    impl.selection_kv_block_table = None
    impl.selection_kv_block_status = None
    impl.selection_membership_map = None
    impl.fused_overlap_last_req_ids = None
    impl._fused_overlap_selection_capacity = None
    impl._fused_overlap_decode_logged = True
    impl.skip_topk = False
    return impl


def test_mtp_rewrite_invalidates_membership_slot_map():
    impl = _make_fused_overlap_impl()
    topk_count = 4
    selection_status = torch.full((4, 1, 8), -1, dtype=torch.int32)
    selection_status[:, 0, :topk_count] = torch.tensor([8, 9, 10, 11])
    selection_status[:, 0, topk_count] = topk_count
    membership = torch.full(
        (4, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
        -1,
        dtype=torch.int16,
    )
    control = membership[
        :, FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT + 8
    ]
    control[:, 0] = 0x5A4D
    last_req_ids = torch.full((4,), 7, dtype=torch.int64)
    metadata = SimpleNamespace(
        token_to_req=torch.zeros(4, dtype=torch.int32),
        req_ids_tensor=torch.tensor([7], dtype=torch.int64),
    )

    with (
        patch(
            "vllm_ascend.attention.sfa_kv_offload.get_forward_context",
            return_value=SimpleNamespace(capturing=False),
        ),
        patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=False)),
    ):
        impl._invalidate_fused_overlap_selection_rows(
            selection_status,
            membership,
            last_req_ids,
            metadata,
            num_tokens=4,
            num_reqs=1,
            topk_count=topk_count,
            seq_lens=torch.tensor([12], dtype=torch.int32),
            cum_query_lens=torch.tensor([4], dtype=torch.int32),
        )

    assert bool((selection_status[:, 0, :topk_count] == -1).all())
    assert bool((control[:, 0] == -1).all())


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 4])
@pytest.mark.parametrize("topk_head_count", [1, 2])
def test_fallback_invalidation_only_touches_active_rows(capturing, num_tokens, topk_head_count):
    impl = _make_fused_overlap_impl()
    token_capacity = 8
    topk_count = 4
    status = torch.full((token_capacity, topk_head_count, 8), -1, dtype=torch.int32)
    status[..., :topk_count] = torch.arange(topk_count)
    status[..., topk_count] = 64
    if num_tokens > 1:
        status[num_tokens - 1, 0, topk_count - 1] = 63
    membership = torch.full(
        (token_capacity * topk_head_count, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
        123,
        dtype=torch.int16,
    )
    last_req_ids = torch.full((token_capacity,), 7, dtype=torch.int64)
    if num_tokens:
        last_req_ids[0] = 0
    num_reqs = int(num_tokens > 0)
    metadata = SimpleNamespace(
        token_to_req=torch.zeros(num_tokens, dtype=torch.int32),
        req_ids_tensor=torch.full((num_reqs,), 7, dtype=torch.int64),
    )

    expected_status = status.clone()
    expected_membership = membership.clone()
    expected_control = expected_membership[
        :,
        FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT
        + FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT,
    ].reshape(token_capacity, topk_head_count, FSA_SELECTION_MEMBERSHIP_CONTROL_INT16_COUNT)
    if num_tokens:
        # A new owner invalidates every head, including the status metadata slot.
        expected_status[0].fill_(-1)
        expected_control[0].fill_(-1)
    if num_tokens > 1:
        # An MTP rewrite invalidates only the head containing the rewritten hit.
        expected_status[num_tokens - 1, 0, topk_count - 1] = -1
        expected_control[num_tokens - 1, 0].fill_(-1)

    with patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=capturing)):
        impl._invalidate_fused_overlap_selection_rows(
            status,
            membership,
            last_req_ids[:num_tokens],
            metadata,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            topk_count=topk_count,
            seq_lens=torch.full((num_reqs,), 64, dtype=torch.int32),
            cum_query_lens=torch.tensor([num_tokens] if num_reqs else [], dtype=torch.int32),
        )

    # Compare the complete allocations: inactive rows and membership payload stay unchanged.
    torch.testing.assert_close(status, expected_status)
    torch.testing.assert_close(membership, expected_membership)
    torch.testing.assert_close(last_req_ids, torch.full_like(last_req_ids, 7))


def test_fused_overlap_external_plan_passes_raw_topk_and_full_selection_state():
    """
    Test that the fused overlap external plan receives the raw topk indices and the full selection state,
    and that the fused op receives the correct inputs.
    """
    impl = _make_fused_overlap_impl()
    ql_nope = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    q_pe = torch.ones((2, 2, 1), dtype=torch.float32)
    topk = torch.tensor([[0, -1, 2, 5], [3, 7, 1, -1]], dtype=torch.int64)
    full_kv_cpu = torch.zeros((3, 4, 1, 3), dtype=torch.float32)
    full_rope_cpu = torch.zeros((3, 4, 1, 1), dtype=torch.float32)
    metadata = SimpleNamespace(
        num_decodes=2,
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        req_ids_tensor=torch.tensor([101, 202], dtype=torch.int64),
        block_table=torch.tensor([[0, 1], [1, 2]], dtype=torch.int32),
    )
    call_order = []
    fused_inputs = {}
    plan_inputs = {}

    def allocate_membership(row_capacity):
        membership = torch.full(
            (row_capacity, FSA_SELECTION_MEMBERSHIP_STORAGE_INT16_COUNT),
            -1,
            dtype=torch.int16,
        )
        control = membership[
            :,
            FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT : FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT + 8,
        ]
        control[:, 1] = FSA_EXTERNAL_PLAN_READY_MARKER
        control[:, 2] = 4
        control[:, 3] = FSA_SELECTION_MEMBERSHIP_CONTROL_OFFSET_INT16_CNT - 4
        return membership

    def prepare_plan(**kwargs):
        call_order.append("plan")
        plan_inputs.update(kwargs)
        return True

    def inject_current(**kwargs):
        call_order.append("inject")
        assert kwargs["layer_name"] == "model.layers.0.self_attn"
        assert kwargs["num_tokens"] == 2
        assert kwargs["selection_kv_cache"].shape == (8, 4, 3)
        assert kwargs["selection_k_rope"].shape == (8, 4, 1)
        assert kwargs["capturing"] is False

    def wait_for_writeback(capturing):
        call_order.append("wait_writeback")
        assert capturing is False

    def fused_op(**kwargs):
        call_order.append("fused")
        fused_inputs.update(kwargs)
        return kwargs["query"] + 10

    manager = SimpleNamespace(
        topk_buffers_k=[torch.zeros((4, 8, 1, 3), dtype=torch.float32)],
        topk_buffers_v=[torch.zeros((4, 8, 1, 1), dtype=torch.float32)],
        _get_offload_layer_id=lambda _: 0,
        get_fused_overlap_cpu_kv_inputs=lambda _: (full_kv_cpu, full_rope_cpu),
        allocate_fused_overlap_membership_map=allocate_membership,
        is_fused_membership_storage=lambda tensor: tensor.dtype == torch.int16,
        prepare_fused_overlap_external_plan=prepare_plan,
        inject_current_kv_into_selection=inject_current,
        wait_for_current_kv_writeback=wait_for_writeback,
    )

    with (
        patch.object(impl, "_require_custom_op", return_value=fused_op),
        patch(
            "vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager",
            return_value=manager,
        ),
        patch(
            "vllm_ascend.attention.sfa_kv_offload.get_forward_context",
            return_value=SimpleNamespace(capturing=False),
        ),
        patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=False)),
    ):
        output = impl._execute_fused_overlap_offload_decode(
            ql_nope,
            q_pe,
            topk,
            metadata,
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([4, 4], dtype=torch.int32),
            "model.layers.0.self_attn",
        )

    torch.testing.assert_close(output, ql_nope + 10)
    assert call_order == [
        "plan",
        "inject",
        "fused",
        "wait_writeback",
    ]
    assert fused_inputs["selection_kv_cache"].shape == (8, 4, 3)
    assert fused_inputs["selection_k_rope"].shape == (8, 4, 1)
    assert fused_inputs["selection_kv_block_table"].shape == (4, 2)
    assert fused_inputs["selection_kv_block_status"].shape == (4, 1, 8)
    assert fused_inputs["selection_membership_map"].shape == (4, 16400)
    assert fused_inputs["selection_membership_map"].dtype == torch.int16
    torch.testing.assert_close(
        fused_inputs["query"],
        torch.cat([ql_nope, q_pe], dim=-1),
    )
    assert plan_inputs["selection_membership_map"].data_ptr() == fused_inputs["selection_membership_map"].data_ptr()
    expected_topk = torch.tensor(
        [[[0, -1, 2, 5]], [[3, 7, 1, -1]]],
        dtype=torch.int32,
    )
    torch.testing.assert_close(
        fused_inputs["selection_topk_indices"],
        expected_topk,
    )
    torch.testing.assert_close(
        plan_inputs["topk_indices_npu"],
        expected_topk.squeeze(1),
    )
    torch.testing.assert_close(
        plan_inputs["req_ids_npu"],
        torch.tensor([101, 202], dtype=torch.int64),
    )
    torch.testing.assert_close(
        plan_inputs["stable_prefix_lens_npu"],
        torch.tensor([3, 3], dtype=torch.int32),
    )
    torch.testing.assert_close(
        plan_inputs["visible_seq_lens_npu"],
        torch.tensor([4, 4], dtype=torch.int32),
    )
    assert plan_inputs["capturing"] is False


def test_fused_overlap_common_inputs_are_reused_only_within_one_forward():
    impl = _make_fused_overlap_impl()
    metadata = SimpleNamespace(
        num_decodes=2,
        token_to_req=torch.tensor([0, 1], dtype=torch.int32),
        req_ids_tensor=torch.tensor([101, 202], dtype=torch.int64),
        block_table=torch.tensor([[0, 1], [1, 2]], dtype=torch.int32),
    )
    topk = torch.tensor(
        [[[0, 1, 2, 3]], [[3, 2, 1, 0]]],
        dtype=torch.int32,
    )
    query_lens = torch.tensor([1, 2], dtype=torch.int32)
    kv_lens = torch.tensor([4, 5], dtype=torch.int32)
    first_forward = SimpleNamespace(capturing=False)
    second_forward = SimpleNamespace(capturing=False)
    current_forward = [first_forward]

    with (
        patch(
            "vllm_ascend.attention.sfa_kv_offload.get_forward_context",
            side_effect=lambda: current_forward[0],
        ),
        patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=False)),
    ):
        first = impl._prepare_fused_overlap_decode_common_inputs(
            metadata,
            num_tokens=2,
            num_reqs=2,
            topk_indices_decode=topk,
            actual_seq_lengths_query_decode=query_lens,
            actual_seq_lengths_key_decode=kv_lens,
        )
        reused = impl._prepare_fused_overlap_decode_common_inputs(
            metadata,
            num_tokens=2,
            num_reqs=2,
            topk_indices_decode=topk,
            actual_seq_lengths_query_decode=query_lens,
            actual_seq_lengths_key_decode=kv_lens,
        )
        kv_lens.add_(1)
        current_forward[0] = second_forward
        refreshed = impl._prepare_fused_overlap_decode_common_inputs(
            metadata,
            num_tokens=2,
            num_reqs=2,
            topk_indices_decode=topk,
            actual_seq_lengths_query_decode=query_lens,
            actual_seq_lengths_key_decode=kv_lens,
        )

    assert reused is first
    assert refreshed is not first
    torch.testing.assert_close(
        first.seq_len_thresholds.reshape(-1),
        torch.tensor([4, 5], dtype=torch.int32),
    )
    torch.testing.assert_close(
        refreshed.seq_len_thresholds.reshape(-1),
        torch.tensor([5, 6], dtype=torch.int32),
    )


def test_c8_quant_lim():
    n_head, head_dim, num_decodes, tokens, blocks = 32, 128, 2, 2, 8
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl.lim_slot_map = torch.full((num_decodes * 2, blocks * head_dim), -(1 << 31), dtype=torch.int32)
    impl.lim_topk_src = torch.zeros((tokens, 1, 2048), dtype=torch.int32)
    impl.lim_topk_dst = torch.zeros_like(impl.lim_topk_src)
    impl.lim_topk_misses = torch.zeros(tokens, dtype=torch.int32)
    impl.lim_miss_src = torch.empty((num_decodes, 32768), dtype=torch.int32)
    impl.lim_miss_dst = torch.empty_like(impl.lim_miss_src)
    impl.lim_misses = torch.zeros(num_decodes, dtype=torch.int32)
    impl.lim_reuse_request_count = 0
    impl._copy_sfa_metadata = SimpleNamespace(
        copy_sfa_pool_entries=torch.arange(num_decodes, dtype=torch.int32),
        num_decode_tokens=tokens,
        copy_sfa_prefix_lens=torch.full((num_decodes,), 4096, dtype=torch.int32),
        copy_sfa_cache_tokens=torch.full((num_decodes,), 2048, dtype=torch.int32),
        copy_sfa_query_ends=torch.tensor([1, 2], dtype=torch.int32),
        copy_sfa_seq_lens=torch.full((num_decodes,), 8192, dtype=torch.int32),
        lim_request_state=torch.tensor([-2, -3], dtype=torch.int32),
        copy_sfa_reuse_logical_lens=None,
    )
    query = torch.randint(-8, 8, (tokens * n_head, head_dim), dtype=torch.int8)
    query_scale = torch.ones(tokens * n_head, dtype=torch.float16)
    weights = torch.randn(tokens, n_head, dtype=torch.bfloat16)
    indexer = SimpleNamespace(
        enable_sparse_li_c8=True,
        n_head=n_head,
        head_dim=head_dim,
        k_cache=SimpleNamespace(
            kv_cache=(
                torch.zeros((blocks, head_dim, 1, head_dim), dtype=torch.int8),
                torch.zeros((blocks, head_dim, 1, 1), dtype=torch.float16),
            )
        ),
    )
    indexer_metadata = SimpleNamespace(block_table=torch.zeros((num_decodes, blocks), dtype=torch.int32))
    m_c8 = MagicMock()
    m_bf16 = MagicMock()
    with patch(
        "vllm_ascend.attention.sfa_kv_offload.torch.ops._C_ascend",
        SimpleNamespace(npu_fused_quant_lightning_indexer_manage=m_c8, npu_fused_lightning_indexer_manage=m_bf16),
    ):
        result = impl._lim_select(query, weights, indexer, indexer_metadata, query_scale)

    assert m_c8.called
    assert not m_bf16.called
    op_weights, q_scale, op_query, key_scale, index_key = m_c8.call_args.args[:5]
    assert op_weights.dtype == torch.bfloat16
    assert tuple(q_scale.shape) == (tokens, n_head) and q_scale.dtype == torch.float16
    assert tuple(op_query.shape) == (tokens, n_head, head_dim) and op_query.dtype == torch.int8
    assert tuple(key_scale.shape) == (blocks, head_dim, 1)
    assert index_key.dtype == torch.int8
    assert result.data_ptr() == impl.lim_topk_src.data_ptr()
    torch.testing.assert_close(result, impl.lim_topk_src[:tokens])


@pytest.mark.parametrize("mode", ["copy_sfa", "overlap", "mixed_debug", "prefill_debug"])
def test_offload_attention_dispatch_after_removing_unfused_mode(mode):
    impl = AscendSFAKVOffloadImpl.__new__(AscendSFAKVOffloadImpl)
    impl.layer_name = "model.layers.0.self_attn.attn"
    impl.use_fused_overlap = mode == "overlap"
    impl._copy_sfa_attention = MagicMock(return_value=torch.ones(2, 1, 4))
    impl._execute_fused_overlap_offload_decode = MagicMock(return_value=torch.ones(2, 1, 4))
    query = torch.zeros(2, 1, 4)
    cache = (torch.zeros(1, 128, 1, 4), torch.zeros(1, 128, 1, 4))
    table = torch.tensor([[0]], dtype=torch.int32)
    metadata = SimpleNamespace(
        fused_copy_sfa_enabled=mode == "copy_sfa",
        num_decodes=0 if mode == "prefill_debug" else 1,
        num_decode_tokens=0 if mode == "prefill_debug" else (1 if mode == "mixed_debug" else 2),
        num_prefills=1 if mode.endswith("debug") else 0,
        req_ids_tensor=torch.tensor([0]),
        token_to_req=torch.tensor([0, 0]),
    )
    paged_output = torch.full_like(query, 2)
    with (
        patch("vllm_ascend.attention.sfa_kv_offload.get_sparse_kv_offload_manager"),
        patch("vllm_ascend.attention.sfa_kv_offload._check_device_kv_cache_exist") as check_cache,
        patch.object(
            AscendSFAImpl,
            "_execute_sparse_flash_attention_process",
            return_value=paged_output,
        ) as paged_attention,
    ):
        output = impl._execute_sparse_flash_attention_process(
            query,
            query,
            cache,
            torch.zeros(2, 1, dtype=torch.int32),
            metadata,
            torch.tensor([2]),
            torch.tensor([2]),
            block_table=table,
        )
    if mode.endswith("debug"):
        check_cache.assert_called_once()
        paged_attention.assert_called_once()
        assert paged_attention.call_args.args[2] is cache
        assert paged_attention.call_args.kwargs["block_table"] is table
        assert output is paged_output
    else:
        check_cache.assert_not_called()
        paged_attention.assert_not_called()
    assert impl._copy_sfa_attention.call_count == (mode == "copy_sfa")
    assert impl._execute_fused_overlap_offload_decode.call_count == (mode == "overlap")


@pytest.mark.parametrize("store_on_host", [False, True])
@pytest.mark.parametrize("fused_copy", [False, True])
@pytest.mark.parametrize("dummy", [False, True])
@pytest.mark.parametrize("draft_step", [None, 0, 2])
def test_metadata_honors_placement_for_real_dummy_and_draft_steps(store_on_host, fused_copy, dummy, draft_step):
    cfg = SimpleNamespace(use_fused_copy_sfa=fused_copy)
    vllm_config = SimpleNamespace(kv_transfer_config=SimpleNamespace(is_kv_consumer=True, is_kv_producer=False))
    metadata = SimpleNamespace(attn_state=AscendAttentionState.ChunkedPrefill)
    common = SimpleNamespace(offload_dummy=dummy)
    populated = object()
    with (
        patch.object(AscendSFAMetadataBuilder, "__init__", return_value=None) as init,
        patch.object(AscendSFAKVOffloadMetadataBuilder, "_init_copy_sfa_metadata_buffers") as allocate,
        patch.object(AscendSFAMetadataBuilder, "build", return_value=metadata),
        patch.object(AscendSFAMetadataBuilder, "build_for_drafting", return_value=metadata),
        patch("vllm_ascend.attention.sfa_kv_offload._validate_fused_copy_sfa_config") as validate,
        patch(
            "vllm_ascend.attention.sfa_kv_offload.get_ascend_config",
            return_value=SimpleNamespace(sparse_kv_offload_config=cfg),
        ),
    ):
        builder = AscendSFAKVOffloadMetadataBuilder(
            kv_cache_spec=SimpleNamespace(store_on_host=store_on_host, is_draft=not store_on_host),
            layer_names=["model.layers.78.self_attn.attn"],
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )
        builder._populate_offload_metadata = MagicMock(return_value=populated)
        result = builder.build(0, common) if draft_step is None else builder.build_for_drafting(common, draft_step)

    expected_cls = AscendSFAOffloadMetadata if store_on_host else AscendSFAMetadata
    assert init.call_args.args[4] is expected_cls
    assert builder.use_fused_copy_sfa is (store_on_host and fused_copy)
    if store_on_host:
        validate.assert_called_once_with(vllm_config, cfg)
        builder._populate_offload_metadata.assert_called_once()
        assert result is populated
    else:
        validate.assert_not_called()
        builder._populate_offload_metadata.assert_not_called()
        assert result is metadata
        assert metadata.attn_state is AscendAttentionState.ChunkedPrefill
        assert not hasattr(result, "fused_copy_sfa_enabled")
    assert allocate.call_count == int(store_on_host and fused_copy)


@pytest.mark.parametrize(
    "host_backend,connector_name",
    [
        ("memfabric", None),
        ("memfabric", "SfaRemoteD2HConnector"),
        ("mooncake", None),
        ("mooncake", "MooncakeConnectorV2"),
    ],
)
@pytest.mark.parametrize("method", ["mtp", "deepseek_mtp"])
@pytest.mark.parametrize("is_draft", [False, True])
def test_ordinary_mtp_host_spec_matches_execution_and_metadata(
    monkeypatch, host_backend, connector_name, method, is_draft
):
    transfer = (
        SimpleNamespace(
            kv_connector=connector_name,
            kv_connector_extra_config={},
            is_kv_consumer=True,
            is_kv_producer=False,
        )
        if connector_name is not None
        else None
    )
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="glm_moe_dsa")),
        speculative_config=SimpleNamespace(method=method),
        kv_transfer_config=transfer,
    )
    ascend = SimpleNamespace(
        sparse_kv_offload_config=SimpleNamespace(enabled=True, host_backend=host_backend, use_fused_copy_sfa=False)
    )
    with (
        patch("vllm_ascend.attention.sfa_v1.get_current_vllm_config", return_value=config),
        patch("vllm_ascend.attention.sfa_v1.get_ascend_config", return_value=ascend),
        patch("vllm_ascend.attention.sfa_v1.enable_sfa_dcp_replicated_indexer", return_value=False),
        draft_config_context() if is_draft else nullcontext(),
    ):
        impl_cls = AscendSFABackend.get_impl_cls()
    assert impl_cls is AscendSFAKVOffloadImpl

    source = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16, is_draft=is_draft)
    monkeypatch.setattr(MLAAttention, "get_kv_cache_spec", lambda *_: source)
    impl = impl_cls.__new__(impl_cls)
    impl.enable_sparse_sfa_c8 = False
    impl.enable_sparse_sfa_turboquant = False
    impl.store_kv_cache_on_host = ascend.sparse_kv_offload_config.enabled
    layer = AscendMLAAttention.__new__(AscendMLAAttention)
    torch.nn.Module.__init__(layer)
    layer.impl = impl
    layer.attn_backend = AscendSFABackend
    layer.num_heads = 12
    layer.kv_lora_rank = 512
    layer.qk_rope_head_dim = 64
    layer.is_draft_layer = is_draft
    spec = layer.get_kv_cache_spec(config)
    assert spec.store_on_host
    assert spec.is_draft is is_draft

    with (
        patch.object(AscendSFAMetadataBuilder, "__init__", return_value=None) as init,
        patch("vllm_ascend.attention.sfa_kv_offload.get_ascend_config", return_value=ascend),
    ):
        builder = AscendSFAKVOffloadMetadataBuilder(
            spec, ["model.layers.78.self_attn.attn"], config, torch.device("cpu")
        )
    assert builder.store_on_host
    assert init.call_args.args[4] is AscendSFAOffloadMetadata


@pytest.mark.parametrize("query_width", [1, 4])
def test_fused_overlap_eager_metadata_validates_values(query_width):
    impl = _make_fused_overlap_impl()
    num_reqs = 2
    num_tokens = num_reqs * query_width
    mapping = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(query_width)
    metadata = SimpleNamespace(token_to_req=mapping)
    query_ends = torch.arange(1, num_reqs + 1, dtype=torch.int32) * query_width
    seq_lens = query_ends + 100

    with patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=False)):
        impl._validate_fused_overlap_mtp_decode_metadata(
            metadata,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            full_q_actual_seq=query_ends,
            full_kv_actual_seq=seq_lens,
        )


@pytest.mark.parametrize(
    ("invalid_field", "error"),
    [
        ("missing_mapping", "requires token_to_req"),
        ("short_mapping", "token_to_req length mismatch"),
        ("query_shape", "full_q_actual_seq must have one entry"),
        ("kv_shape", "full_kv_actual_seq must have one entry"),
    ],
)
def test_fused_overlap_eager_metadata_still_checks_shapes(invalid_field, error):
    impl = _make_fused_overlap_impl()
    mapping = torch.empty(4, dtype=torch.int32, device="meta")
    query_ends = torch.empty(2, dtype=torch.int32, device="meta")
    seq_lens = torch.empty_like(query_ends)
    if invalid_field == "missing_mapping":
        mapping = None
    elif invalid_field == "short_mapping":
        mapping = mapping[:3]
    elif invalid_field == "query_shape":
        query_ends = query_ends[:1]
    else:
        seq_lens = seq_lens[:1]
    metadata = SimpleNamespace(token_to_req=mapping)

    with (
        patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=False)),
        pytest.raises(RuntimeError, match=error),
    ):
        impl._validate_fused_overlap_mtp_decode_metadata(
            metadata,
            num_tokens=4,
            num_reqs=2,
            full_q_actual_seq=query_ends,
            full_kv_actual_seq=seq_lens,
        )


@pytest.mark.parametrize("query_lens", [(1, 1), (3, 2), (0, 4)])
def test_fused_overlap_eager_flatten_preserves_query_geometry(query_lens):
    impl = _make_fused_overlap_impl()
    num_reqs = len(query_lens)
    num_tokens = sum(query_lens)
    mapping = torch.repeat_interleave(torch.arange(num_reqs), torch.tensor(query_lens))
    metadata = SimpleNamespace(token_to_req=mapping)
    query_ends = torch.tensor(query_lens, dtype=torch.int32).cumsum(0)
    seq_lens = torch.tensor([101, 205], dtype=torch.int32)
    block_table = torch.arange(8, dtype=torch.int32).reshape(2, 4)

    with patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=False)):
        q_ends, kv_lens, blocks = impl._flatten_fused_overlap_mtp_to_token_batch(
            metadata,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            full_q_actual_seq=query_ends,
            full_kv_actual_seq=seq_lens,
            full_kv_block_table=block_table,
        )

    assert q_ends.tolist() == list(range(1, num_tokens + 1))
    assert kv_lens.tolist() == [
        seq_len - width + offset + 1 for seq_len, width in zip([101, 205], query_lens) for offset in range(width)
    ]
    torch.testing.assert_close(blocks, block_table[mapping])


def test_fused_overlap_capture_flatten_avoids_device_reads():
    impl = _make_fused_overlap_impl()
    metadata = SimpleNamespace(token_to_req=torch.empty(5, dtype=torch.int32, device="meta"))
    query_ends = torch.empty(2, dtype=torch.int32, device="meta")
    seq_lens = torch.empty_like(query_ends)
    block_table = torch.empty((2, 4), dtype=torch.int32, device="meta")

    with patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=True)):
        q_ends, kv_lens, blocks = impl._flatten_fused_overlap_mtp_to_token_batch(
            metadata,
            num_tokens=5,
            num_reqs=2,
            full_q_actual_seq=query_ends,
            full_kv_actual_seq=seq_lens,
            full_kv_block_table=block_table,
        )

    assert q_ends.shape == kv_lens.shape == (5,)
    assert blocks.shape == (5, 4)


@pytest.mark.parametrize("query_width", [1, 4])
def test_fused_overlap_capture_metadata_avoids_device_reads(query_width):
    impl = _make_fused_overlap_impl()
    num_reqs = 2
    num_tokens = num_reqs * query_width
    metadata = SimpleNamespace(token_to_req=torch.empty(num_tokens, dtype=torch.int32, device="meta"))
    query_ends = torch.empty(num_reqs, dtype=torch.int32, device="meta")
    seq_lens = torch.empty_like(query_ends)

    with patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=True)):
        impl._validate_fused_overlap_mtp_decode_metadata(
            metadata,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            full_q_actual_seq=query_ends,
            full_kv_actual_seq=seq_lens,
        )


@pytest.mark.parametrize(
    ("invalid_value", "error"),
    [
        ("negative_mapping", "request indices outside"),
        ("mapping_above_range", "request indices outside"),
        ("query_end", "must end at num_tokens"),
    ],
)
def test_fused_overlap_eager_metadata_rejects_invalid_values(invalid_value, error):
    impl = _make_fused_overlap_impl()
    mapping = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    query_ends = torch.tensor([2, 4], dtype=torch.int32)
    if invalid_value == "negative_mapping":
        mapping[0] = -1
    elif invalid_value == "mapping_above_range":
        mapping[-1] = 2
    else:
        query_ends[-1] = 5

    with (
        patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=False)),
        pytest.raises(RuntimeError, match=error),
    ):
        impl._validate_fused_overlap_mtp_decode_metadata(
            SimpleNamespace(token_to_req=mapping),
            num_tokens=4,
            num_reqs=2,
            full_q_actual_seq=query_ends,
            full_kv_actual_seq=torch.tensor([101, 205], dtype=torch.int32),
        )


def test_fused_overlap_eager_flatten_rejects_non_positive_kv_lengths():
    impl = _make_fused_overlap_impl()
    metadata = SimpleNamespace(token_to_req=torch.zeros(2, dtype=torch.int32))
    with (
        patch("vllm_ascend.attention.sfa_kv_offload._EXTRA_CTX", SimpleNamespace(capturing=False)),
        pytest.raises(RuntimeError, match="non-positive per-token kv"),
    ):
        impl._flatten_fused_overlap_mtp_to_token_batch(
            metadata,
            num_tokens=2,
            num_reqs=1,
            full_q_actual_seq=torch.tensor([2], dtype=torch.int32),
            full_kv_actual_seq=torch.tensor([0], dtype=torch.int32),
            full_kv_block_table=torch.arange(4, dtype=torch.int32).reshape(1, 4),
        )
