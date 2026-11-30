import math
from collections.abc import Callable

import pytest
import torch
from vllm.triton_utils import HAS_TRITON
from vllm.v1 import kv_cache_interface
from vllm.v1.hisparse import runtime as hisparse_runtime

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention, qsa_resident_gbsa_attention
from vllm_ascend.ops.triton.qwen4_exp.fia import QSAFIAMaskWorkspace, build_qsa_fia_mask
from vllm_ascend.ops.triton.qwen4_exp.gbsa import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
requires_a3 = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")


@requires_a3
@torch.inference_mode()
def test_qsa_pack_supports_non_power_of_two_output_width() -> None:
    groups, ratio = 512, 4
    block_indices = torch.arange(groups, dtype=torch.int32).repeat(2, 1).npu()
    query_positions = torch.tensor([2048, 4094], dtype=torch.int64).npu()
    sequence_lengths = torch.tensor([4096, 4096], dtype=torch.int32).npu()
    token_to_req = torch.tensor([0, 1], dtype=torch.int32).npu()

    actual = pack_qsa_group_indices_npu(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        token_topk=2048,
        compress_ratio=ratio,
    )

    expected = torch.full((2, groups + ratio - 1), -1, dtype=torch.int32)
    expected[0, :512] = torch.arange(512, dtype=torch.int32)
    expected[0, 512] = 2048
    expected[1, :512] = torch.arange(512, dtype=torch.int32)
    expected[1, 512:515] = torch.arange(4092, 4095, dtype=torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@requires_a3
@torch.inference_mode()
def test_qsa_fia_workspace_wide_to_narrow_reuse() -> None:
    workspace = QSAFIAMaskWorkspace(torch.device("npu:0"), max_rows=2, max_bytes=4096, max_update_width=520)
    compact = torch.full((2, 131), -1, dtype=torch.int32, device="npu")
    compact[0, :2] = torch.tensor([1, 5], dtype=torch.int32, device="npu")
    compact[1, :2] = torch.tensor([2, 9], dtype=torch.int32, device="npu")
    visible = torch.tensor([256, 256], dtype=torch.int32, device="npu")

    actual, selected = build_qsa_fia_mask(compact, visible, kv_length=256, mask_width=256, workspace=workspace)

    expected = torch.ones((2, 256), dtype=torch.bool)
    expected[0, 4:8] = False
    expected[0, 20:24] = False
    expected[1, 8:12] = False
    expected[1, 36:40] = False
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(selected.cpu(), torch.ones(2, dtype=torch.bool), rtol=0, atol=0)


@requires_a3
@torch.inference_mode()
def test_qsa_gbsa_preparation_ragged_noncontiguous_table() -> None:
    compact = torch.tensor(
        [[0, 2, -1, 4, -1, -1, -1, -1, 99, 99, 99], [0, 1, 2, 3, 4, 5, 6, 7, 99, 99, 99]],
        dtype=torch.int32,
        device="npu",
    )
    positions = torch.tensor([18, 31], dtype=torch.int64, device="npu")
    lengths = torch.tensor([19, 32], dtype=torch.int32, device="npu")
    token_to_req = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    table_storage = torch.arange(24, dtype=torch.int32, device="npu").reshape(2, 12)
    block_table = table_storage[:, ::2]

    sparse, counts, visible, cu_query, row_table = prepare_qsa_gbsa_inputs(
        compact, positions, lengths, token_to_req, block_table, num_kv_heads=2
    )

    sparse_cpu = sparse.cpu()
    for head in range(2):
        torch.testing.assert_close(sparse_cpu[head, 0, :3], torch.tensor([0, 2, 4], dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(sparse_cpu[head, 1, :8], torch.arange(8, dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(counts.cpu(), torch.tensor([[3, 8], [3, 8]], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(visible.cpu(), torch.tensor([19, 32], dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(cu_query.cpu(), torch.tensor([0, 1, 2], dtype=torch.int64), rtol=0, atol=0)
    torch.testing.assert_close(row_table.cpu(), block_table.cpu(), rtol=0, atol=0)


GBSA_ROWS = 2
GBSA_NUM_Q_HEADS = 4
GBSA_NUM_KV_HEADS = 2
GBSA_HEAD_DIM = 128
GBSA_PAGE_SIZE = 128
GBSA_BF16_ATOL = 2**-6
GBSA_BF16_RTOL = 2**-6
GBSA_BF16_MAX_ABS_ERROR = 1.0
GBSA_REQUIRED_PASS_RATE = 0.99
GbsaCase = tuple[
    Callable[[], torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]


def _compact_gbsa_indices() -> torch.Tensor:
    groups = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device="npu")
    residual_slots = torch.full((GBSA_ROWS, 3), -1, dtype=torch.int32, device="npu")
    return torch.cat((groups, residual_slots), dim=1)


def _gbsa_reference(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    seq_lens: torch.Tensor,
) -> torch.Tensor:
    rows = []
    for row in range(query.shape[0]):
        request = int(token_to_req[row])
        length = int(seq_lens[request])
        tokens = torch.arange(length, device=query.device)
        pages = block_table[request, tokens // GBSA_PAGE_SIZE].long()
        offsets = tokens % GBSA_PAGE_SIZE
        keys = key_cache[pages, offsets].float().repeat_interleave(2, dim=1)
        values = value_cache[pages, offsets].float().repeat_interleave(2, dim=1)
        scores = torch.einsum("hd,shd->hs", query[row].float(), keys)
        probabilities = (scores / math.sqrt(GBSA_HEAD_DIM)).softmax(-1)
        rows.append(torch.einsum("hs,shd->hd", probabilities, values))
    return torch.stack(rows)


def _make_gbsa_case(seq_lens_values: tuple[int, int] = (9, 11)) -> GbsaCase:
    torch.manual_seed(20261009)
    query = torch.randn((GBSA_ROWS, GBSA_NUM_Q_HEADS, GBSA_HEAD_DIM), dtype=torch.bfloat16, device="npu")
    key_cache = torch.randn((4, GBSA_PAGE_SIZE, GBSA_NUM_KV_HEADS, GBSA_HEAD_DIM), dtype=torch.bfloat16, device="npu")
    value_cache = torch.randn_like(key_cache)
    compact_indices = _compact_gbsa_indices()
    block_table = torch.tensor([[2], [3]], dtype=torch.int32, device="npu")
    token_to_req = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    seq_lens = torch.tensor(seq_lens_values, dtype=torch.int32, device="npu")
    logical_positions = seq_lens - 1
    output = torch.empty_like(query)

    def call() -> torch.Tensor:
        return qsa_gbsa_attention(
            query,
            key_cache,
            value_cache,
            compact_indices,
            block_table,
            token_to_req,
            logical_positions,
            seq_lens,
            output,
        )

    return call, query, key_cache, value_cache, block_table, token_to_req, seq_lens


def _expected_gbsa(case: GbsaCase) -> torch.Tensor:
    _, query, key_cache, value_cache, block_table, token_to_req, seq_lens = case
    return _gbsa_reference(query, key_cache, value_cache, block_table, token_to_req, seq_lens)


def _assert_gbsa_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    error = (actual.cpu().double() - expected.cpu().double()).abs()
    assert torch.isfinite(error).all()
    passing = error <= GBSA_BF16_ATOL + GBSA_BF16_RTOL * expected.cpu().double().abs()
    pass_rate = passing.double().mean().item()
    max_abs_error = error.max().item()
    assert pass_rate >= GBSA_REQUIRED_PASS_RATE, (
        f"GBSA BF16 mixed-tolerance pass rate {pass_rate:.2%} is below {GBSA_REQUIRED_PASS_RATE:.2%}; "
        f"max absolute error: {max_abs_error:.6f}"
    )
    assert max_abs_error <= GBSA_BF16_MAX_ABS_ERROR, (
        f"GBSA BF16 max absolute error {max_abs_error:.6f} exceeds {GBSA_BF16_MAX_ABS_ERROR}"
    )


@pytest.mark.parametrize("execution", ("eager", "compile"))
@pytest.mark.parametrize(
    "seq_lens_values",
    (
        pytest.param((1, 1), id="minimum-length"),
        pytest.param((9, 11), id="within-page"),
    ),
)
@torch.no_grad()
def test_qwen4_exp_gbsa_matches_dense_reference(execution: str, seq_lens_values: tuple[int, int]) -> None:
    case = _make_gbsa_case(seq_lens_values)
    call = case[0]
    expected = _expected_gbsa(case)
    if execution == "compile":
        call = torch.compile(call, backend="npugraph_ex", fullgraph=True, dynamic=False)

    actual = call().clone()
    torch.npu.synchronize()

    _assert_gbsa_close(actual, expected)


@torch.no_grad()
def test_qwen4_exp_gbsa_npugraph_replays_updated_input() -> None:
    case = _make_gbsa_case()
    call, query, *_ = case
    call()
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, capture_error_mode="thread_local", auto_dispatch_capture=True):
        captured_output = call()

    graph.replay()
    torch.npu.synchronize()
    _assert_gbsa_close(captured_output, _expected_gbsa(case))

    query.mul_(0.5)
    expected_replay = _expected_gbsa(case)
    graph.replay()
    torch.npu.synchronize()
    _assert_gbsa_close(captured_output, expected_replay)


def _sparse_paged_gbsa_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    table: torch.Tensor,
    lengths: torch.Tensor,
    *,
    hole_row: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = len(lengths)
    compact = torch.full((rows, 515), -1, dtype=torch.int32)
    for row, length in enumerate(lengths.tolist()):
        compact[row, :512] = torch.randperm(length // 4, dtype=torch.int32)[:512]
    compact[hole_row, 1] = -1
    compact = compact.npu()
    requests = torch.arange(rows, dtype=torch.int32, device="npu")
    positions = (lengths - 1).long()
    expected = qsa_gbsa_attention(
        query,
        key.contiguous(),
        value.contiguous(),
        compact,
        table,
        requests,
        positions,
        lengths,
        torch.empty_like(query),
    )
    return compact, requests, positions, expected


@pytest.mark.skipif(
    not (
        hasattr(kv_cache_interface, "KVCacheLayerConfig")
        and hasattr(hisparse_runtime, "hisparse_staging_block_capacity")
    ),
    reason="Requires Core QSA HiSparse cache layout and staging APIs",
)
@torch.inference_mode()
def test_resolved_rows_match_paged_gbsa() -> None:
    from vllm_ascend.models.qwen4_exp.hisparse import attend_physical, prepare_resolver_indices

    torch.manual_seed(127)
    lengths = torch.tensor([2081, 2050], dtype=torch.int32, device="npu")
    query = torch.randn(2, 8, GBSA_HEAD_DIM, dtype=torch.bfloat16, device="npu")
    block_stride = GBSA_PAGE_SIZE + 1
    storage = torch.randn(34, block_stride, 1, 2 * GBSA_HEAD_DIM, dtype=query.dtype, device="npu")
    cache = storage[:, :GBSA_PAGE_SIZE]
    table = torch.randperm(34, dtype=torch.int32).view(2, 17).npu()
    key, value = cache.split(GBSA_HEAD_DIM, dim=-1)
    compact, _, positions, reference = _sparse_paged_gbsa_reference(query, key, value, table, lengths, hole_row=1)
    logical = torch.empty((2, 2048), dtype=torch.int32, device="npu")
    prepare_resolver_indices(compact, positions + 1, logical)
    pages = table.gather(1, (logical.clamp_min(0) // GBSA_PAGE_SIZE).long())
    physical = (pages * block_stride + logical.remainder(GBSA_PAGE_SIZE)).masked_fill(logical < 0, -1)
    actual = attend_physical(query, cache.flatten(2), physical, 1, torch.empty_like(query))
    torch.testing.assert_close(actual, reference, rtol=2e-2, atol=1e-3)


@torch.inference_mode()
def test_qwen4_exp_resident_gbsa_matches_paged_attention() -> None:
    torch.manual_seed(20261009)
    lengths = torch.tensor([8192, 8201, 8226, 8231], dtype=torch.int32, device="npu")
    rows = len(lengths)
    pages_per_request = 65
    num_pages = rows * pages_per_request
    head_dim = 256
    packed_width = 2 * head_dim
    # Other cache owners leave gaps between pages in the shared device pool.
    storage = torch.randn((num_pages, GBSA_PAGE_SIZE, 2 * packed_width), dtype=torch.bfloat16, device="npu")
    resident = storage.flatten(1)[:, : GBSA_PAGE_SIZE * packed_width].view(num_pages, GBSA_PAGE_SIZE, packed_width)
    key, value = resident.unsqueeze(2).split(head_dim, dim=-1)
    table = torch.randperm(num_pages, dtype=torch.int32).view(rows, pages_per_request).npu()
    query = torch.randn((rows, 6, head_dim), dtype=torch.bfloat16, device="npu")
    compact, request_ids, positions, expected = _sparse_paged_gbsa_reference(
        query, key, value, table, lengths, hole_row=2
    )
    state_indices = torch.tensor([5, 1, 7, 3], dtype=torch.int32, device="npu")
    state_table = torch.full((8, pages_per_request), -1, dtype=table.dtype, device=table.device)
    state_table[state_indices.long()] = table

    actual = qsa_resident_gbsa_attention(
        query,
        resident,
        compact,
        state_table,
        request_ids,
        positions,
        lengths,
        torch.empty_like(query),
        request_state_indices=state_indices,
    )
    torch.testing.assert_close(actual.float(), expected.float(), rtol=0.025, atol=5e-4)
