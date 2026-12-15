import math
from collections.abc import Callable

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.gbsa import qsa_gbsa_attention
from vllm_ascend.models.qwen4_exp.qsa import AscendQSAImpl
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    pack_qsa_group_indices_npu,
    quantize_qsa_indexer_rows,
    store_qsa_mxfp8_kv,
)

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
requires_a3 = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")
requires_qsa_devices = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A3, AscendDeviceType.A5), reason="Requires Ascend A3/A5"
)


@requires_qsa_devices
@pytest.mark.parametrize("groups", [31, 128, 511, 512])
@pytest.mark.parametrize("sort_complete_groups", [False, True])
@torch.no_grad()
def test_gbsa_preparation_shuffled_groups_with_invalid_entries(groups, sort_complete_groups):
    generator = torch.Generator().manual_seed(803)
    compact = torch.full((2, 2 * (groups + 3)), -1, dtype=torch.int32, device="npu")[:, ::2]
    compact[:, :groups] = torch.stack([torch.randperm(groups, generator=generator) for _ in range(2)]).to("npu")
    compact[:, [0, groups // 3, groups // 2]] = -1
    compact[0, groups // 4] = groups + 1
    positions = torch.tensor([groups * 3 // 4 * 4 - 1, groups * 4 - 1], dtype=torch.int32, device="npu")
    lengths = positions + 1
    requests = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    pages_per_request = (groups * 4 + 127) // 128
    table = torch.arange(2 * pages_per_request, dtype=torch.int32, device="npu").reshape(2, pages_per_request)
    inputs = (compact, positions, lengths, requests, table)
    before = [tensor.clone() for tensor in inputs]
    sparse, counts, visible, cu_query, pages = prepare_qsa_gbsa_inputs(
        *inputs, 2, sort_complete_groups=sort_complete_groups
    )
    expected_rows, expected_counts = [], []
    for row, length in enumerate(lengths.cpu().tolist()):
        selected = compact[row, :groups].cpu()
        valid = (selected >= 0) & (selected < length // 4)
        prefix = selected[valid]
        assert not torch.equal(prefix, prefix.sort().values)
        expected_counts.append(prefix.numel())
        suffix = torch.full_like(selected[~valid], -1) if sort_complete_groups else selected[~valid]
        expected_rows.append(torch.cat((prefix.sort().values if sort_complete_groups else prefix, suffix)))
    torch.testing.assert_close(sparse.cpu(), torch.stack(expected_rows).expand(2, -1, -1), rtol=0, atol=0)
    torch.testing.assert_close(counts.cpu(), torch.tensor(expected_counts).expand(2, -1).int(), rtol=0, atol=0)
    torch.testing.assert_close(visible, lengths, rtol=0, atol=0)
    torch.testing.assert_close(cu_query.cpu(), torch.arange(3), rtol=0, atol=0)
    torch.testing.assert_close(pages, table, rtol=0, atol=0)
    for tensor, old in zip(inputs, before):
        torch.testing.assert_close(tensor, old, rtol=0, atol=0)


@requires_qsa_devices
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("stride", [1, 2])
@torch.no_grad()
def test_gbsa_sort_preserves_wide_integer_group_ids(dtype, stride):
    compact = torch.full((1, 35 * stride), -1, dtype=dtype, device="npu")[:, ::stride]
    groups = torch.tensor([2**24 + 1, 0, 2**29 - 2, 2**24, 2**28 + 3, 2**29 - 1], dtype=dtype, device="npu")
    compact[0, : groups.numel()] = groups
    sparse, counts, _, _, _ = prepare_qsa_gbsa_inputs(
        compact,
        torch.tensor([2**31 - 2], dtype=dtype, device="npu"),
        torch.tensor([2**31 - 1], dtype=dtype, device="npu"),
        torch.tensor([0], dtype=dtype, device="npu"),
        torch.zeros((1, 1), dtype=torch.int32, device="npu"),
        1,
    )
    expected = torch.full((1, 1, 32), -1, dtype=torch.int32, device="npu")
    expected[0, 0, :5] = groups[:5].cpu().sort().values.int().to("npu")
    torch.testing.assert_close(sparse, expected, rtol=0, atol=0)
    assert counts.item() == 5


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5 FP8")
@pytest.mark.parametrize(("tokens", "heads"), [(1023, 1), (256, 4), (257, 4)])
def test_qsa_indexer_fp8_rounding(tokens, heads):
    # These shapes cover both sides of the 1024-row boundary and partial tiles.
    # 57 / (84 / 448) is exactly halfway between two E4M3 values.
    # Multiplying by the rounded reciprocal of 448 changes the tie to 0x79.
    x = torch.randn((tokens, heads, 128), dtype=torch.bfloat16, generator=torch.Generator().manual_seed(293))
    x[:2].zero_()
    x[0, 0, :2] = torch.tensor([84, 57])
    scales = x.float().abs().amax(dim=-1, keepdim=True) / 448.0
    scales.masked_fill_(scales == 0, 1.0)
    expected = (x.float() / scales).to(torch.float8_e4m3fn).view(torch.uint8)
    assert expected[0, 0, 1] == 0x7A

    codes, actual_scales = quantize_qsa_indexer_rows(x.npu())
    torch.testing.assert_close(actual_scales.cpu(), scales, rtol=0, atol=0)
    torch.testing.assert_close(codes.view(torch.uint8).cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5 FP8")
@pytest.mark.parametrize(("heads", "hnd"), [(1, False), (1, True), (2, False), (2, True)])
def test_qsa_mxfp8_store_across_pages(heads, hnd):
    # Keep different K/V page pitches and check untouched padding as well.
    rows = [torch.randint(1, 255, (4, heads, width), dtype=torch.uint8) for width in (256, 256, 8)]
    backing = [
        torch.zeros((2, size, heads, width), dtype=torch.uint8, device="npu")
        for size, width in ((129, 256), (130, 256), (128, 8))
    ]
    axes = (heads, 128) if hnd else (128, heads)
    caches = [x[:, :128].view(2, *axes, x.shape[-1]) for x in backing]
    key, value, scale = (row.npu() for row in rows)
    fp8 = torch.float8_e4m3fn
    slots = torch.tensor([127, -1, 256, 128], device="npu")
    store_qsa_mxfp8_kv(
        key.view(fp8), value.view(fp8), scale, caches[0].view(fp8), caches[1].view(fp8), caches[2], slots
    )
    for cache, row in zip(backing, rows):
        expected = torch.zeros(cache.shape, dtype=torch.uint8)
        view = expected[:, :128].view(2, *axes, row.shape[-1])
        tokens = view.transpose(1, 2) if hnd else view
        tokens[0, 127], tokens[1, 0] = row[0], row[3]
        assert torch.equal(cache.cpu(), expected)


@requires_a3
@pytest.mark.parametrize("write_kv", [False, True])
@torch.inference_mode()
def test_qsa_pack_supports_non_power_of_two_output_width(write_kv) -> None:
    groups, ratio = 512, 4
    block_indices = torch.arange(groups, dtype=torch.int32).repeat(2, 1).npu()
    query_positions = torch.tensor([2048, 4094], dtype=torch.int64).npu()
    sequence_lengths = torch.tensor([4096, 4096], dtype=torch.int32).npu()
    token_to_req = torch.tensor([0, 1], dtype=torch.int32).npu()
    kv = {}
    if write_kv:
        key = torch.arange(256, dtype=torch.bfloat16, device="npu").reshape(2, 128)
        cache = torch.full((1, 3, 1, 128), -7, dtype=torch.bfloat16, device="npu")
        kv = dict(
            key=key,
            value=key + 16,
            key_cache=cache,
            value_cache=cache.clone(),
            slot_mapping=torch.tensor([0, 1], dtype=torch.int64, device="npu"),
        )

    actual = pack_qsa_group_indices_npu(
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        token_topk=2048,
        compress_ratio=ratio,
        **kv,
    )

    expected = torch.full((2, groups + ratio - 1), -1, dtype=torch.int32)
    expected[0, :512] = torch.arange(512, dtype=torch.int32)
    expected[0, 512] = 2048
    expected[1, :512] = torch.arange(512, dtype=torch.int32)
    expected[1, 512:515] = torch.arange(4092, 4095, dtype=torch.int32)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    if write_kv:
        for name in ("key", "value"):
            expected_cache = torch.full((3, 128), -7, dtype=torch.bfloat16)
            expected_cache[:2].copy_(kv[name].cpu())
            torch.testing.assert_close(kv[name + "_cache"][0, :, 0].cpu(), expected_cache, rtol=0, atol=0)


@requires_a3
@pytest.mark.parametrize("missing", ["key", "value", "key_cache", "value_cache", "slot_mapping"])
def test_qsa_pack_rejects_incomplete_kv_store(missing):
    groups = torch.arange(512, dtype=torch.int32, device="npu")[None, :]
    positions = torch.tensor([2048], dtype=torch.int64, device="npu")
    lengths = torch.tensor([2049], dtype=torch.int32, device="npu")
    requests = torch.zeros(1, dtype=torch.int32, device="npu")
    key = torch.ones((1, 128), dtype=torch.bfloat16, device="npu")
    key_cache = torch.full((1, 2, 1, 128), -7, dtype=torch.bfloat16, device="npu")
    value_cache = key_cache.clone()
    out = torch.full((1, 515), -9, dtype=torch.int32, device="npu")
    snapshots = [tensor.clone() for tensor in (out, key_cache, value_cache)]
    kv = dict(
        key=key,
        value=key,
        key_cache=key_cache,
        value_cache=value_cache,
        slot_mapping=torch.zeros(1, dtype=torch.int64, device="npu"),
    )
    kv[missing] = None
    with pytest.raises(ValueError, match="both caches and slot_mapping together"):
        pack_qsa_group_indices_npu(groups, positions, lengths, requests, 4, 2048, out=out, **kv)
    for actual, before in zip((out, key_cache, value_cache), snapshots):
        torch.testing.assert_close(actual, before, rtol=0, atol=0)


@requires_a3
@torch.inference_mode()
def test_qsa_gbsa_preparation_ragged_noncontiguous_table() -> None:
    compact = torch.tensor(
        [[0, 2, -1, 4, -1, -1, -1, -1, 16, 17, 18], [0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1]],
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
        torch.testing.assert_close(sparse_cpu[head, 0, :2], torch.tensor([0, 2], dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(sparse_cpu[head, 1, :8], torch.arange(8, dtype=torch.int32), rtol=0, atol=0)
    torch.testing.assert_close(counts.cpu(), torch.tensor([[2, 8], [2, 8]], dtype=torch.int32), rtol=0, atol=0)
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


def _compact_gbsa_indices(seq_lens_values: tuple[int, int]) -> torch.Tensor:
    groups = torch.tensor([[0, 1], [0, 1]], dtype=torch.int32, device="npu")
    residual_slots = torch.full((GBSA_ROWS, 3), -1, dtype=torch.int32, device="npu")
    for row, length in enumerate(seq_lens_values):
        tail_start = length // 4 * 4
        tail_count = length - tail_start
        if tail_count:
            residual_slots[row, :tail_count] = torch.arange(tail_start, length, dtype=torch.int32, device="npu")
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
        probabilities = (scores / math.sqrt(query.shape[-1])).softmax(-1)
        rows.append(torch.einsum("hs,shd->hd", probabilities, values))
    return torch.stack(rows)


def _make_gbsa_case(seq_lens_values: tuple[int, int] = (9, 11), head_dim: int = GBSA_HEAD_DIM) -> GbsaCase:
    torch.manual_seed(20261009)
    query = torch.randn((GBSA_ROWS, GBSA_NUM_Q_HEADS, head_dim), dtype=torch.bfloat16, device="npu")
    key_cache = torch.randn((4, GBSA_PAGE_SIZE, GBSA_NUM_KV_HEADS, head_dim), dtype=torch.bfloat16, device="npu")
    value_cache = torch.randn_like(key_cache)
    compact_indices = _compact_gbsa_indices(seq_lens_values)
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


@pytest.mark.parametrize("tp_size", [1, 2], ids=["tp1-two-local-kv-heads", "tp2-one-local-kv-head"])
@torch.inference_mode()
def test_qwen4_exp_qsa_cache_write_and_gbsa_read(tp_size: int) -> None:
    lengths = (9, 11)
    head_dim = 256
    _, query, keys, values, table, token_to_req, seq_lens = _make_gbsa_case(lengths, head_dim)
    expected = _gbsa_reference(query, keys, values, table, token_to_req, seq_lens)
    compact = _compact_gbsa_indices(lengths)
    slots = torch.cat(
        [torch.arange(length, device=query.device) + page * GBSA_PAGE_SIZE for page, length in zip((2, 3), lengths)]
    )
    pages, offsets = slots // GBSA_PAGE_SIZE, slots % GBSA_PAGE_SIZE
    num_q_heads = GBSA_NUM_Q_HEADS // tp_size
    num_kv_heads = GBSA_NUM_KV_HEADS // tp_size
    impl = AscendQSAImpl(num_q_heads, head_dim, head_dim**-0.5, num_kv_heads, "auto")

    # Reproduce each TP rank's local layout on a single device with identical logical K/V data.
    outputs = []
    for local_q, local_k, local_v in zip(query.chunk(tp_size, 1), keys.chunk(tp_size, 2), values.chunk(tp_size, 2)):
        backing = keys.new_zeros((keys.shape[0], 2, GBSA_PAGE_SIZE, num_kv_heads, head_dim))
        key_cache, value_cache = backing.unbind(dim=1)
        key_rows, value_rows = local_k[pages, offsets], local_v[pages, offsets]
        impl.do_kv_cache_update(torch.nn.Identity(), key_rows, value_rows, (key_cache, value_cache), slots)

        torch.testing.assert_close(key_cache[pages, offsets], key_rows, rtol=0, atol=0)
        torch.testing.assert_close(value_cache[pages, offsets], value_rows, rtol=0, atol=0)
        outputs.append(
            qsa_gbsa_attention(
                local_q,
                key_cache,
                value_cache,
                compact,
                table,
                token_to_req,
                seq_lens - 1,
                seq_lens,
                torch.empty_like(local_q),
            )
        )

    _assert_gbsa_close(torch.cat(outputs, dim=1), expected)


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


@pytest.mark.parametrize("packed", [False, True])
@torch.inference_mode()
def test_qsa_gbsa_preparation_reuses_saved_mtp_tail(packed: bool) -> None:
    # One query per request. Live lengths advance while the saved selection stays fixed.
    groups = torch.arange(512, dtype=torch.int32)
    compact = torch.cat((groups, torch.tensor([2048, 2049, -1], dtype=torch.int32))).repeat(3, 1).npu()
    lengths = torch.tensor([2050, 2051, 2052], dtype=torch.int32, device="npu")
    token_to_req = torch.arange(3, dtype=torch.int32, device="npu")
    table = torch.arange(51, dtype=torch.int32).reshape(3, 17)
    block_table = table.npu()
    offsets = torch.arange(4, dtype=torch.int64, device="npu") if packed else None

    sparse, counts, visible, cu_query, row_table = prepare_qsa_gbsa_inputs(
        compact,
        lengths.long() - 1,
        lengths,
        token_to_req,
        block_table,
        num_kv_heads=1,
        query_start_loc=offsets,
        saved_row_lengths=packed,
    )

    torch.testing.assert_close(sparse[0].cpu(), groups.expand(3, -1))
    assert counts.tolist() == [[512, 512, 512]]
    assert visible.tolist() == [2050, 2050, 2050]
    assert lengths.tolist() == [2050, 2051, 2052]
    assert cu_query.tolist() == [0, 1, 2, 3]
    torch.testing.assert_close(row_table.cpu(), table)
    if packed:
        assert cu_query is offsets and row_table is block_table


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5 GBSA")
@pytest.mark.parametrize("query_width", [1, 3])
@torch.inference_mode()
def test_qsa_request_page_table_graph_replay(query_width):
    from types import SimpleNamespace

    from vllm_ascend.attention.utils import AscendCommonAttentionMetadata
    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
    from vllm_ascend.models.qwen4_exp.input_adapter import Qwen4ExpPreparedInputAdapter
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSAMetadataBuilder, qsa_metadata_build_scope

    rows = 3 * query_width
    query = torch.randn(rows, 12, 256, dtype=torch.bfloat16, device="npu")
    key = torch.randn(9, 128, 1, 256, dtype=query.dtype, device="npu")
    value = torch.randn_like(key)
    output = torch.empty_like(query)
    pages = torch.arange(9, dtype=torch.int32, device="npu").reshape(3, 3)
    offsets = pages.new_empty(4)
    raw = SimpleNamespace(
        token_to_req=pages.new_empty(rows), logical_positions=pages.new_empty(rows), seq_lens=pages.new_empty(3)
    )
    layer = SimpleNamespace(
        kv_cache=(key, value),
        num_heads=12,
        num_kv_heads=1,
        head_dim=256,
        indexer=SimpleNamespace(token_topk=2048, compress_ratio=4),
        topk_indices_buffer=torch.arange(515, dtype=torch.int32, device="npu").repeat(rows, 1),
    )
    builder = AscendQSAMetadataBuilder.__new__(AscendQSAMetadataBuilder)
    builder.vllm_config = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None))
    builder.kv_cache_spec = FullAttentionSpec(
        block_size=key.shape[1], num_kv_heads=key.shape[2], head_size=key.shape[3], dtype=key.dtype
    )
    impl = AscendQSAImpl(12, 256, 256**-0.5, 1, "auto")
    adapter = Qwen4ExpPreparedInputAdapter([])

    def prepare(counts, lengths, *, capture=False, eager=False):
        starts = torch.tensor([0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32)
        offsets.copy_(starts)
        raw.seq_lens.copy_(torch.tensor(lengths))
        # Unmapped graph rows have no logical position in the indexer metadata.
        raw.token_to_req.copy_(
            torch.tensor(
                [i if length else 0 for i, (count, length) in enumerate(zip(counts, lengths)) for _ in range(count)]
            )
        )
        raw.logical_positions.copy_(
            torch.tensor(
                [p if length else -1 for count, length in zip(counts, lengths) for p in range(length - count, length)]
            )
        )
        # LI-v2 records the visible residual tokens in the final three slots.
        visible = raw.logical_positions.add(1)
        tail = visible[:, None] // 4 * 4 + torch.arange(3, device=visible.device)
        layer.topk_indices_buffer[:, -3:] = torch.where(tail < visible[:, None], tail, -1)
        common = AscendCommonAttentionMetadata(
            query_start_loc=offsets,
            query_start_loc_cpu=starts,
            seq_lens=raw.seq_lens,
            num_reqs=3,
            num_actual_tokens=rows,
            max_query_len=max(counts),
            max_seq_len=384,
            block_table_tensor=pages,
            slot_mapping=raw.token_to_req,
            is_prefilling=torch.zeros(3, dtype=torch.bool),
        )
        with qsa_metadata_build_scope(full_graph=not (capture or eager)):
            meta = builder.build_for_cudagraph_capture(common) if capture else builder.build(0, common)
        adapter._prepare_gbsa(layer, meta, raw, full_graph=not (capture or eager), prepared_this_step={})
        return meta

    def dispatch(meta):
        return impl._dispatch_qsa(
            layer, query, layer.kv_cache, meta, output, raw.token_to_req, raw.logical_positions, raw.seq_lens
        )

    uniform = [query_width] * 3
    captured = prepare(uniform, uniform, capture=True)
    dispatch(captured)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        dispatch(captured)

    def reference():
        return qsa_gbsa_attention(
            query,
            key,
            value,
            layer.topk_indices_buffer,
            pages,
            raw.token_to_req,
            raw.logical_positions,
            raw.seq_lens,
            torch.empty_like(query),
        )

    for step, lengths in enumerate(([153, 201, 279], [259, 131, 0]), 1):
        pages.copy_(torch.arange(9, dtype=torch.int32).roll(step).reshape(3, 3))
        query.copy_(torch.randn_like(query))
        replay = prepare(uniform, lengths)
        assert replay.qsa_request_cu_q.data_ptr() == captured.qsa_request_cu_q.data_ptr()
        assert replay.qsa_gbsa_metadata.data_ptr() == captured.qsa_gbsa_metadata.data_ptr()
        expected = reference()
        graph.replay()
        live_rows = query_width * sum(bool(length) for length in lengths)
        torch.testing.assert_close(output[:live_rows], expected[:live_rows], rtol=0, atol=0)
        if all(lengths):
            torch.testing.assert_close(dispatch(prepare(uniform, lengths, eager=True)), expected, rtol=0, atol=0)

    if query_width == 3:
        # Eager dispatch uses the actual request boundaries, including uneven draft widths.
        meta = prepare([2, 4, 3], [199, 267, 130], eager=True)
        torch.testing.assert_close(dispatch(meta), reference(), rtol=0, atol=0)
