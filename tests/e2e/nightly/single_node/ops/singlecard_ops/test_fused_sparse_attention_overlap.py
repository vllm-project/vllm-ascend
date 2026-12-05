import ctypes
import gc
import math
from dataclasses import dataclass
from functools import partial

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.host_pool import _ACL_HAC_AIV, allocate_mapped_host
from vllm_ascend.utils import enable_custom_op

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
_ACL_ERROR_RT_FEATURE_NOT_SUPPORT = 207000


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


@pytest.fixture(scope="module")
def mapped_host_allocator():
    """Prefer native mapping; require working MemFabric when it is unsupported."""
    device = torch.npu.current_device()
    acl = ctypes.CDLL("libascendcl.so")
    query = acl.aclrtHostMemMapCapabilities
    query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    query.restype = ctypes.c_int
    capability = ctypes.c_int()
    status = query(device, _ACL_HAC_AIV, ctypes.byref(capability))
    if status == _ACL_ERROR_RT_FEATURE_NOT_SUPPORT or (status == 0 and capability.value == 0):
        # Select the existing backend explicitly for these tests. Allocation
        # failures must propagate, including a missing/unusable MemFabric SDK.
        return partial(allocate_mapped_host, memfabric=True)
    if status != 0:
        raise RuntimeError(f"AIV Host mapping capability query failed unexpectedly: status={status}")
    return allocate_mapped_host


@pytest.mark.parametrize("topk,bitmap,rows", [(640, False, 3), (648, True, 3), (2048, True, 3), (2048, True, 5)])
def test_fused_c8_overlap_host_misses_and_hot_replay(mapped_host_allocator, topk, bitmap, rows):
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("requires A3 fused C8 attention")

    generator = torch.Generator().manual_seed(318)
    heads, cache_rows = 4, topk + 384
    latent = torch.randint(-127, 128, (cache_rows, 512), generator=generator, dtype=torch.int8)
    rope = torch.randn(cache_rows, 64, generator=generator, dtype=torch.bfloat16)
    scales = torch.rand(cache_rows, 4, generator=generator) * 0.02 + 0.001
    packed = torch.cat((latent, rope.view(torch.int8), scales.view(torch.int8)), dim=-1).unsqueeze(1)

    query = torch.randn(rows, heads, 576, generator=generator, dtype=torch.bfloat16).npu()
    # Production keys may start at a per-layer offset into Core's shared slab.
    backing = torch.full((cache_rows + 2, 1, 656), -45, dtype=torch.int8, device="npu")
    key = backing[1:-1]
    key.copy_(packed)
    query_ends = torch.tensor([rows], dtype=torch.int32, device="npu")
    key_length = torch.tensor([cache_rows], dtype=torch.int32, device="npu")
    scale = 576**-0.5
    indices = torch.arange(128, 128 + topk, dtype=torch.int32).repeat(rows, 1, 1)
    host_plan = torch.full_like(indices, -1)
    # Mark adjacent groups across the AIV split and through a partial final group.
    locations = [1, 31, 32, 160, 192, 224, 257, 511, 512, 583, topk - 9, topk - 2]
    if topk == 2048:
        locations.extend((1023, 1024))
    miss_columns = torch.tensor(locations)
    host_rows = torch.arange(5, 5 * (len(locations) + 1), 5)
    destinations = indices[0, 0, miss_columns].long()
    host_plan[0, 0, miss_columns] = host_rows.int()
    host_plan[1:, 0, miss_columns] = -host_rows.int() - 2
    # Negative-before-positive in one chunk tests writeback from a reused row.
    # Offsets 36 and 90 read slot 0 from later merge chunks. The next HBM
    # load at offset 96 overwrites slot 0. Offset 130 reloads the Host row
    # after wraparound, and 131 reuses the newly loaded packed row.
    local_repeats = [0, 36, 90, 130, 131]
    indices[0, 0, local_repeats] = destinations[0].int()
    host_plan[0, 0, local_repeats] = -host_rows[0].int() - 2
    # The same miss appears in another AIV sub-block and a later S2 tile.
    indices[0, 0, 260] = destinations[0].int()
    host_plan[0, 0, 260] = -host_rows[0].int() - 2
    indices[0, 0, 514] = destinations[1].int()
    host_plan[0, 0, 514] = -host_rows[1].int() - 2
    indices[1, 0, -1] = -1
    if rows == 3:
        # A padding query has no payload reads and no writeback.
        indices[-1].fill_(-1)
        host_plan[-1].fill_(-1)
    indices = indices.npu()
    if bitmap:
        suffix = torch.zeros(rows, 1, 8, dtype=torch.int64)
        for row in range(rows):
            for col in (host_plan[row, 0] != -1).nonzero().flatten().tolist():
                block = col // 32
                suffix[row, 0, block // 32] |= 1 << (block % 32)
        # A clear group inside a mixed AIV range also ignores its payload.
        host_plan[0, 0, 100] = 0
        host_plan[1, 0, 65] = -2
        host_plan = torch.cat((host_plan, suffix.int()), dim=-1)
    plan = host_plan.npu()
    expected_key = packed.clone()
    expected_key[destinations] = packed[host_rows]
    expected_key = expected_key.npu()

    def fused():
        return torch.ops._C_ascend.npu_fused_sparse_attention_overlap.c8(
            query, key, indices, host_view, plan, query_ends, key_length, scale
        )[0]

    host = mapped_host_allocator(tuple(packed.shape), packed.dtype)
    mapping = host._hisparse_registration
    graph = None
    try:
        host.copy_(packed)
        host_view = torch.ops._C_ascend.hisparse_mapped_host_view(host, mapping.address_of(host))
        expected, _, _ = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query=query,
            key=expected_key,
            value=expected_key,
            sparse_indices=indices,
            scale_value=scale,
            key_quant_mode=2,
            value_quant_mode=2,
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_kv=key_length,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=0,
            attention_mode=2,
            rope_head_dim=64,
        )
        actual = fused().cpu()
        torch.testing.assert_close(key.cpu(), expected_key.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(actual, expected.cpu(), atol=0.005, rtol=0.02)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            replayed = fused()

        torch.npu.synchronize()
        host.zero_()
        # In bitmap mode the zero suffix is authoritative. Deliberately leave
        # apparently live Host entries in the skipped payload.
        plan.fill_(0 if bitmap else -1)
        graph.replay()
        torch.testing.assert_close(replayed.cpu(), expected.cpu(), atol=0.005, rtol=0.02)
        torch.testing.assert_close(key.cpu(), expected_key.cpu(), rtol=0, atol=0)
        if bitmap:
            host.copy_(packed)
            key.copy_(packed)
            plan.copy_(host_plan)
            graph.replay()
            torch.testing.assert_close(replayed.cpu(), expected.cpu(), atol=0.005, rtol=0.02)
            torch.testing.assert_close(key.cpu(), expected_key.cpu(), rtol=0, atol=0)
        if rows == 5:
            # Supply a repeat reader without a writer so an HBM read or a
            # second Hot write cannot be hidden by another query's writeback.
            host_index = 2
            indices.fill_(-1)
            indices[0, 0, 0] = cache_rows - 1
            plan.fill_(-1)
            plan[..., topk:].zero_()
            plan[0, 0, 0] = -host_index - 2
            plan[0, 0, topk] = 1
            graph.replay()
            expected_value = (latent[host_index].float() * scales[host_index].repeat_interleave(128)).bfloat16()
            torch.testing.assert_close(replayed[0].cpu(), expected_value.expand(heads, -1), atol=0.005, rtol=0.02)
            torch.testing.assert_close(key.cpu(), expected_key.cpu(), rtol=0, atol=0)
        assert torch.all(backing[[0, -1]].cpu() == -45)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        mapping.close()
