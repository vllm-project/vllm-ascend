import gc
import math
from dataclasses import dataclass
from importlib import import_module

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op

enable_custom_op()

BLOCK_SIZE = 128
KV_HEAD_DIM = 512
ROPE_HEAD_DIM = 64
QUERY_HEAD_COUNT = 4
KV_HEAD_COUNT = 1
SELECTION_TOPK_BLOCK_SIZE = 1
STATUS_ALIGNMENT = 8
MEMBERSHIP_MAX_TOKEN_COUNT = 16376
MEMBERSHIP_CONTROL_OFFSET = 16384
MEMBERSHIP_CONTROL_COUNT = 8
MEMBERSHIP_STORAGE_COUNT = 16400
MEMBERSHIP_READY_MARKER = 0x5A4D
SELECTION_PLAN_READY_MARKER = 0x5A50
SELECTION_EXTERNAL_PLAN_READY_MARKER = 0x5A45
DEFAULT_RTOL = 1e-2
DEFAULT_ATOL = 1e-2


@dataclass
class FusedSparseAttentionOverlapCase:
    query: torch.Tensor
    selection_k_rope: torch.Tensor
    selection_kv_cache: torch.Tensor
    selection_block_table: torch.Tensor
    selection_block_status: torch.Tensor
    selection_membership_map: torch.Tensor
    topk_indices: torch.Tensor
    full_k_rope: torch.Tensor
    full_kv_cache: torch.Tensor
    full_block_table: torch.Tensor
    full_actual_seq: torch.Tensor
    query_actual_seq: torch.Tensor
    reference_output: torch.Tensor
    topk: int


def _align_up(value: int, alignment: int) -> int:
    return math.ceil(value / alignment) * alignment


def _gather_paged_tokens(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    token_ids: torch.Tensor,
) -> torch.Tensor:
    logical_blocks = token_ids.to(torch.int64) // BLOCK_SIZE
    block_offsets = token_ids.to(torch.int64) % BLOCK_SIZE
    physical_blocks = block_table[0, logical_blocks].to(torch.int64)
    return cache[physical_blocks, block_offsets]


def _reference_sparse_attention(
    query_nope: torch.Tensor,
    query_rope: torch.Tensor,
    full_kv_cache: torch.Tensor,
    full_k_rope: torch.Tensor,
    full_block_table: torch.Tensor,
    topk_indices: torch.Tensor,
    scale_value: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    token_ids = topk_indices[0, 0]
    selected_kv = _gather_paged_tokens(full_kv_cache, full_block_table, token_ids)
    selected_rope = _gather_paged_tokens(full_k_rope, full_block_table, token_ids)

    query = torch.cat([query_nope[0], query_rope[0]], dim=-1).float()
    key = torch.cat([selected_kv, selected_rope], dim=-1).float()
    scores = torch.matmul(query, key.transpose(0, 1)) * scale_value
    attention = torch.softmax(scores, dim=-1)
    return torch.matmul(attention, selected_kv.float()).to(dtype).unsqueeze(0)


def _make_case(dtype: torch.dtype, topk: int) -> FusedSparseAttentionOverlapCase:
    max_seq_len = max(topk * 2, BLOCK_SIZE * 2)
    logical_full_block_count = math.ceil(max_seq_len / BLOCK_SIZE)
    physical_full_block_count = logical_full_block_count + 1
    selection_block_count = math.ceil(topk / BLOCK_SIZE)
    physical_selection_block_count = selection_block_count + 1
    status_stride = _align_up(topk + 1, STATUS_ALIGNMENT)
    scale_value = 1.0 / math.sqrt(KV_HEAD_DIM + ROPE_HEAD_DIM)

    torch.manual_seed(2026 + topk)
    query_nope = torch.randn(1, QUERY_HEAD_COUNT, KV_HEAD_DIM, dtype=torch.float32).to(dtype)
    query_rope = torch.randn(1, QUERY_HEAD_COUNT, ROPE_HEAD_DIM, dtype=torch.float32).to(dtype)
    full_kv_cache = torch.randn(
        physical_full_block_count,
        BLOCK_SIZE,
        KV_HEAD_DIM,
        dtype=torch.float32,
    ).to(dtype)
    full_k_rope = torch.randn(
        physical_full_block_count,
        BLOCK_SIZE,
        ROPE_HEAD_DIM,
        dtype=torch.float32,
    ).to(dtype)
    full_block_table = torch.arange(
        physical_full_block_count - 1,
        0,
        -1,
        dtype=torch.int32,
    ).unsqueeze(0)
    topk_indices = torch.randperm(max_seq_len, dtype=torch.int64)[:topk].sort().values
    topk_indices = topk_indices.to(torch.int32).reshape(1, KV_HEAD_COUNT, topk)

    reference_output = _reference_sparse_attention(
        query_nope,
        query_rope,
        full_kv_cache,
        full_k_rope,
        full_block_table,
        topk_indices,
        scale_value,
        dtype,
    )

    selection_block_table = torch.arange(
        1,
        physical_selection_block_count,
        dtype=torch.int32,
    ).reshape(1, selection_block_count)
    selection_kv_cache = torch.full(
        (physical_selection_block_count, BLOCK_SIZE, KV_HEAD_DIM),
        float("nan"),
        dtype=dtype,
    )
    selection_k_rope = torch.full(
        (physical_selection_block_count, BLOCK_SIZE, ROPE_HEAD_DIM),
        float("nan"),
        dtype=dtype,
    )
    selection_block_status = torch.full(
        (1, KV_HEAD_COUNT, status_stride),
        -1,
        dtype=torch.int32,
    )
    selection_membership_map = torch.full(
        (1, KV_HEAD_COUNT, MEMBERSHIP_STORAGE_COUNT),
        -1,
        dtype=torch.int16,
    )

    return FusedSparseAttentionOverlapCase(
        query=torch.cat([query_nope, query_rope], dim=-1).contiguous().to("npu"),
        selection_k_rope=selection_k_rope.to("npu"),
        selection_kv_cache=selection_kv_cache.to("npu"),
        selection_block_table=selection_block_table.to("npu"),
        selection_block_status=selection_block_status.to("npu"),
        selection_membership_map=selection_membership_map.to("npu"),
        topk_indices=topk_indices.to("npu"),
        full_k_rope=full_k_rope.to("npu"),
        full_kv_cache=full_kv_cache.to("npu"),
        full_block_table=full_block_table.to("npu"),
        full_actual_seq=torch.tensor([max_seq_len], dtype=torch.int32, device="npu"),
        query_actual_seq=torch.tensor([1], dtype=torch.int32, device="npu"),
        reference_output=reference_output,
        topk=topk,
    )


def _call_fused(case: FusedSparseAttentionOverlapCase) -> torch.Tensor:
    return torch.ops._C_ascend.npu_fused_sparse_attention_overlap(
        query=case.query,
        selection_k_rope=case.selection_k_rope,
        selection_kv_cache=case.selection_kv_cache,
        selection_kv_block_table=case.selection_block_table,
        selection_kv_block_status=case.selection_block_status,
        selection_membership_map=case.selection_membership_map,
        selection_topk_indices=case.topk_indices,
        full_k_rope=case.full_k_rope,
        full_kv_cache=case.full_kv_cache,
        full_kv_block_table=case.full_block_table,
        full_kv_actual_seq=case.full_actual_seq,
        full_q_actual_seq=case.query_actual_seq,
        scale_value=1.0 / math.sqrt(KV_HEAD_DIM + ROPE_HEAD_DIM),
        sparse_block_size=1,
        selection_topk_block_size=SELECTION_TOPK_BLOCK_SIZE,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
    )


def _assert_attention_matches_reference(
    case: FusedSparseAttentionOverlapCase,
    output: torch.Tensor,
) -> None:
    actual = output.cpu()
    assert actual.shape == case.reference_output.shape
    assert actual.dtype == case.reference_output.dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(
        actual,
        case.reference_output,
        rtol=DEFAULT_RTOL,
        atol=DEFAULT_ATOL,
    )


def _assert_selection_state_matches_full_cache(case: FusedSparseAttentionOverlapCase) -> None:
    status = case.selection_block_status.cpu()[0, 0]
    membership = case.selection_membership_map.cpu()[0, 0]
    topk_indices = case.topk_indices.cpu()[0, 0]
    selection_block_table = case.selection_block_table.cpu()
    full_block_table = case.full_block_table.cpu()
    selection_kv_cache = case.selection_kv_cache.cpu()
    selection_k_rope = case.selection_k_rope.cpu()
    full_kv_cache = case.full_kv_cache.cpu()
    full_k_rope = case.full_k_rope.cpu()

    valid_count = int(status[case.topk])
    resident_ids = status[:valid_count]
    assert valid_count == case.topk
    torch.testing.assert_close(
        resident_ids.sort().values,
        topk_indices.sort().values,
        rtol=0,
        atol=0,
    )

    slots = torch.arange(valid_count, dtype=torch.int64)
    selection_blocks = selection_block_table[0, slots // BLOCK_SIZE].to(torch.int64)
    selection_offsets = slots % BLOCK_SIZE
    expected_kv = _gather_paged_tokens(full_kv_cache, full_block_table, resident_ids)
    expected_rope = _gather_paged_tokens(full_k_rope, full_block_table, resident_ids)
    torch.testing.assert_close(
        selection_kv_cache[selection_blocks, selection_offsets],
        expected_kv,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        selection_k_rope[selection_blocks, selection_offsets],
        expected_rope,
        rtol=0,
        atol=0,
    )

    control = membership[MEMBERSHIP_CONTROL_OFFSET : MEMBERSHIP_CONTROL_OFFSET + MEMBERSHIP_CONTROL_COUNT]
    assert int(control[1]) != SELECTION_EXTERNAL_PLAN_READY_MARKER
    if int(control[0]) == MEMBERSHIP_READY_MARKER:
        expected_slots = torch.arange(1, valid_count + 1, dtype=torch.int16)
        torch.testing.assert_close(
            membership[resident_ids.to(torch.int64)],
            expected_slots,
            rtol=0,
            atol=0,
        )
        return

    assert int(control[1]) == SELECTION_PLAN_READY_MARKER
    plan_offset = int(control[3])
    assert 0 <= plan_offset <= MEMBERSHIP_MAX_TOKEN_COUNT - case.topk
    compact_plan = membership[plan_offset : plan_offset + case.topk].to(torch.int32)
    assert torch.all(compact_plan != 0)
    plan_slots = compact_plan.abs().to(torch.int64) - 1
    torch.testing.assert_close(
        resident_ids[plan_slots],
        topk_indices,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("topk", [32, 128])
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Internal-planner overlap regression targets Ascend A2/A3",
)
@torch.inference_mode()
def test_fused_sparse_attention_overlap_internal_planner_miss_then_all_hit_precision(
    dtype: torch.dtype,
    topk: int,
) -> None:
    assert hasattr(torch.ops._C_ascend, "npu_fused_sparse_attention_overlap")
    case = _make_case(dtype, topk)

    miss_output = _call_fused(case)
    torch.npu.synchronize()
    _assert_attention_matches_reference(case, miss_output)
    _assert_selection_state_matches_full_cache(case)

    status_after_miss = case.selection_block_status.clone()
    kv_after_miss = case.selection_kv_cache.clone()
    rope_after_miss = case.selection_k_rope.clone()

    all_hit_output = _call_fused(case)
    torch.npu.synchronize()
    _assert_attention_matches_reference(case, all_hit_output)
    _assert_selection_state_matches_full_cache(case)
    torch.testing.assert_close(case.selection_block_status, status_after_miss, rtol=0, atol=0)
    torch.testing.assert_close(case.selection_kv_cache, kv_after_miss, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(case.selection_k_rope, rope_after_miss, rtol=0, atol=0, equal_nan=True)

    gc.collect()
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 packed C8.")
@pytest.mark.parametrize(
    ("cache_dtype", "rows", "heads", "live"),
    [(torch.int8, 4, 8, 4), (torch.float8_e4m3fn, 65, 3, 64)],
)
@torch.inference_mode()
def test_a5_packed_c8_host_write_duplicate_read_and_padding(
    cache_dtype: torch.dtype, rows: int, heads: int, live: int
) -> None:
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    topk = 2048
    scale = 0.125

    def pack(values: torch.Tensor) -> torch.Tensor:
        latent = values.view(-1, 1, 1).expand(-1, 1, KV_HEAD_DIM).to(cache_dtype).contiguous()
        rope = torch.zeros(values.numel(), 1, ROPE_HEAD_DIM, dtype=torch.bfloat16)
        scales = torch.full((values.numel(), 1, 4), scale, dtype=torch.float32)
        return torch.cat((latent.view(torch.uint8), rope.view(torch.uint8), scales.view(torch.uint8)), dim=-1)

    values = torch.ones(topk)
    values[130] = 2
    initial = pack(values)
    initial[130, 0, KV_HEAD_DIM : KV_HEAD_DIM + 2] = torch.ones(1, dtype=torch.bfloat16).view(torch.uint8)
    # Either missed Host read must remain visible after BF16 rounding at TopK 2048.
    replacement = pack(torch.tensor([64.0, 96.0]))
    key = initial.npu().view(cache_dtype)
    host = allocate_mapped_host(tuple(replacement.shape), cache_dtype)
    registration = host._hisparse_registration
    try:
        host.view(torch.uint8).copy_(replacement)
        host_npu = torch.ops._C_ascend.hisparse_mapped_host_view(host, registration.address_of(host))
        query = torch.zeros((rows, heads, KV_HEAD_DIM + ROPE_HEAD_DIM), dtype=torch.bfloat16, device="npu")
        indices = torch.full((rows, 1, topk), -1, dtype=torch.int32)
        indices[0, 0] = torch.arange(topk, dtype=torch.int32)
        indices[1, 0, :129] = indices[0, 0, :129]
        # Exclude the writer's destination so the duplicate has to read Host.
        indices[1, 0, 35] = 129
        # Include a valid hit in the padded tail. Only the live rows may produce output.
        indices[3:, 0, 0] = 0
        # Only the last live row has nonzero Q. The two keys differ in RoPE
        # and value, so a wrong query row or head changes the attention result.
        indices[live - 1, 0, 1] = 130
        logits = torch.zeros(heads)
        logits[0], logits[-1] = -8, 8
        query[live - 1, :, KV_HEAD_DIM] = (logits * math.sqrt(KV_HEAD_DIM + ROPE_HEAD_DIM)).bfloat16().npu()
        plan = torch.full((rows, 1, topk + 8), -1, dtype=torch.int32)
        plan[:, :, topk:] = 0
        plan[0, 0, topk] = 1 << 1  # Position 35, group 1.
        plan[0, 0, topk + 1] = -(1 << 31)  # Position 2047, group 63.
        plan[1, 0, topk] = 1 << 4  # Position 128, group 4.
        plan[0, 0, 35] = 0
        plan[0, 0, topk - 1] = 1
        plan[1, 0, 128] = -2
        q_end = torch.tensor([live], dtype=torch.int32, device="npu")
        kv_end = torch.tensor([topk], dtype=torch.int32, device="npu")

        output, maximum, sums = torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
            query,
            key,
            indices.npu(),
            host_npu,
            plan.npu(),
            q_end,
            kv_end,
            1.0 / math.sqrt(KV_HEAD_DIM + ROPE_HEAD_DIM),
        )

        expected = torch.zeros((rows, heads), dtype=torch.bfloat16)
        expected[0] = scale * (topk - 3 + 2 + 64 + 96) / topk
        expected[1] = scale * (128 + 64) / 129
        expected[3 : live - 1] = scale
        expected[live - 1] = scale * (1 + logits.sigmoid())
        torch.testing.assert_close(
            output.cpu(), expected.unsqueeze(-1).expand(rows, heads, KV_HEAD_DIM), rtol=0, atol=0.001
        )
        assert maximum.numel() == sums.numel() == 0
        initial[[35, 2047]] = replacement
        torch.testing.assert_close(key.view(torch.uint8).cpu(), initial, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        host_npu = None
        registration.close()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 packed C8.")
@torch.inference_mode()
def test_a5_packed_c8_request_split_matches_full_refill() -> None:
    """Consume a real builder plan in C8, emulating only the URMA payload copy."""
    from vllm_ascend.hisparse.urma_copy import UrmaDescriptorFrame, allocate_descriptor_bank
    from vllm_ascend.ops.triton.hisparse import build_urma_descriptors

    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    dtype = torch.float8_e4m3fn
    topk, rows, width = 2048, 4, 656
    hot_rows = 2 * topk
    # Both requests have a writer and a duplicate reader. With K=2, the
    # second request's two misses must both stay in the C8 plan.
    source = torch.full((rows, topk), -1, dtype=torch.int32)
    destination = torch.full_like(source, -1)
    source[0, 0], destination[0, 0] = 0, 0
    source[2, :2] = torch.tensor([1, 2])
    destination[2, :2] = torch.tensor([topk + 35, hot_rows - 1])
    indices = torch.arange(hot_rows, dtype=torch.int32).view(2, 1, topk).repeat_interleave(2, dim=0).npu()
    plan = torch.full((rows, topk + 8), -1, dtype=torch.int32)
    plan[:, topk:] = 0
    hits = plan.npu()
    plan[0, 0], plan[1, 0] = 0, -2
    plan[:2, topk] = 1
    plan[2, 35], plan[2, topk - 1] = 1, 2
    plan[3, 35], plan[3, topk - 1] = -3, -4
    plan[2:, topk], plan[2:, topk + 1] = 1 << 1, -(1 << 31)
    residual = torch.empty_like(hits)
    valid = torch.tensor([rows], dtype=torch.int32, device="npu")
    ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device="npu")
    counts = torch.tensor([1, 0, 2, 0], dtype=torch.int32, device="npu")
    bank = allocate_descriptor_bank("npu", source.numel())
    bindings = [(None, (i + 1) << 36, (i + 4) << 36, 7 << 36) for i in range(3)]
    build_urma_descriptors(
        source.npu(),
        destination.npu(),
        counts,
        bank,
        bindings,
        [(3, hot_rows, width, 128, 128 * width)] * 3,
        request_split=(ids, valid, plan.npu(), residual, 2),
    )
    # Verify the sole F1 descriptor before emulating it. Never dereference the synthetic addresses.
    frame = UrmaDescriptorFrame(bank[0].cpu(), source.numel())
    src, dst, sizes, used = frame.columns(frame.npu)
    assert used.tolist() == [1]
    assert (int(src[0]), int(dst[0]), int(sizes[0])) == (bindings[0][1], bindings[0][2], width)
    initial = torch.zeros((hot_rows, 1, width), dtype=torch.uint8)
    initial[..., -16:] = torch.ones(hot_rows, 1, 4, dtype=torch.float32).view(torch.uint8)
    replacement = initial[:3].clone()
    replacement[..., :KV_HEAD_DIM] = torch.tensor([64.0, 96.0, 128.0]).to(dtype).view(torch.uint8)[:, None, None]
    full = initial.clone()
    full[[0, topk + 35, hot_rows - 1]] = replacement
    initial[0] = replacement[0]
    hot = initial.npu()
    query = torch.zeros((rows, 8, KV_HEAD_DIM + ROPE_HEAD_DIM), dtype=torch.bfloat16, device="npu")
    kv_end = torch.tensor([hot_rows], dtype=torch.int32, device="npu")
    host = allocate_mapped_host(tuple(replacement.shape), dtype)
    registration = host._hisparse_registration
    try:
        host.view(torch.uint8).copy_(replacement)
        mapped = torch.ops._C_ascend.hisparse_mapped_host_view(host, registration.address_of(host))

        def attend(cache, refs):
            return torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
                query, cache.view(dtype), indices, mapped, refs.unsqueeze(1), valid, kv_end, 0.125
            )[0].cpu()

        expected = attend(full.npu(), hits)
        uniform = torch.tensor([64, 64, 224, 224], dtype=torch.bfloat16) / topk
        torch.testing.assert_close(expected, uniform[:, None, None].expand_as(expected), rtol=0, atol=0.001)
        torch.testing.assert_close(attend(hot, residual), expected, rtol=0, atol=0.001)
        torch.testing.assert_close(hot.cpu(), full, rtol=0, atol=0)
        host.view(torch.uint8).zero_()
        torch.testing.assert_close(attend(hot, hits), expected, rtol=0, atol=0.001)
    finally:
        torch.npu.synchronize()
        mapped = None
        registration.close()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 packed C8.")
@torch.inference_mode()
def test_a5_packed_c8_row_zero_write_and_full_hit_replay() -> None:
    cache_dtype = torch.int8
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    topk = 128
    row_bytes = KV_HEAD_DIM + 2 * ROPE_HEAD_DIM + 16
    pristine = torch.zeros((topk, 1, row_bytes), dtype=torch.uint8)
    pristine[..., -16:] = torch.ones(topk, 1, 4, dtype=torch.float32).view(torch.uint8)
    replacement = pristine[:1].clone()
    replacement[..., :KV_HEAD_DIM] = torch.tensor([16], dtype=cache_dtype).view(torch.uint8)
    expected_key = pristine.clone()
    expected_key[0] = replacement[0]
    key = pristine.npu().view(cache_dtype)
    host = allocate_mapped_host(tuple(replacement.shape), cache_dtype)
    registration = host._hisparse_registration
    graph = torch.npu.NPUGraph()
    args = None
    try:
        host.view(torch.uint8).copy_(replacement)
        host_npu = torch.ops._C_ascend.hisparse_mapped_host_view(host, registration.address_of(host))
        query = torch.zeros((1, 8, KV_HEAD_DIM + ROPE_HEAD_DIM), dtype=torch.bfloat16, device="npu")
        indices = torch.full((1, 1, topk), -1, dtype=torch.int32)
        indices[..., :64] = torch.arange(64, dtype=torch.int32)
        plan = torch.full((1, 1, topk + 8), -1, dtype=torch.int32)
        plan[..., topk:] = 0
        plan[..., 0] = 0
        plan[..., topk] = 1
        indices, plan = indices.npu(), plan.npu()
        # Production takes a one-element view of the preallocated query-end table.
        q_end = torch.arange(65, dtype=torch.int32, device="npu")[1:2]
        kv_end = torch.tensor([topk], dtype=torch.int32, device="npu")

        args = (query, key, indices, host_npu, plan, q_end, kv_end, 0.125)

        def check(output: torch.Tensor) -> None:
            reference = torch.full((1, 8, KV_HEAD_DIM), 0.25, dtype=torch.bfloat16)
            torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
            torch.testing.assert_close(key.view(torch.uint8).cpu(), expected_key, rtol=0, atol=0)

        check(torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(*args)[0])
        with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
            output = torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(*args)[0]
        key.view(torch.uint8).copy_(pristine.npu())
        graph.replay()
        check(output)
        # The captured addresses stay fixed when the next step is all hit.
        plan[..., 0] = -1
        plan[..., topk] = 0
        host.view(torch.uint8).zero_()
        graph.replay()
        check(output)

        # With a single head and no live KV, trailing vector cores have no output to clear.
        indices.fill_(-1)
        kv_end.zero_()
        empty, _, _ = torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
            query[:, :1], key, indices, host_npu, plan, q_end, kv_end, 0.125
        )
        torch.testing.assert_close(empty.cpu(), torch.zeros((1, 1, KV_HEAD_DIM), dtype=query.dtype), rtol=0, atol=0)
        torch.testing.assert_close(key.view(torch.uint8).cpu(), expected_key, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        graph.reset()
        args = None
        host_npu = None
        registration.close()


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend 950 packed C8.")
@torch.inference_mode()
def test_a5_packed_c8_rejects_short_cache_and_invalid_plan() -> None:
    bootstrap_custom_op_env()
    import_module("vllm_ascend.vllm_ascend_C")
    query = torch.zeros((1, 8, 576), dtype=torch.bfloat16, device="npu")
    key = torch.zeros((128, 1, 656), dtype=torch.int8, device="npu")
    indices = torch.zeros((1, 1, 256), dtype=torch.int32, device="npu")
    plan = torch.full((1, 1, 264), -1, dtype=torch.int32, device="npu")
    q_end = torch.tensor([1], dtype=torch.int32, device="npu")
    kv_end = torch.tensor([128], dtype=torch.int32, device="npu")
    with pytest.raises(RuntimeError, match="at least topk physical cache rows"):
        torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(query, key, indices, key, plan, q_end, kv_end, 0.125)
    for k, width, reason in ((128, 128, "plan must"), (128, 135, "plan must"), (127, 135, "multiple of 8")):
        with pytest.raises(RuntimeError, match=reason):
            torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
                query, key, indices[..., :k], key, plan[..., :width], q_end, kv_end, 0.125
            )
