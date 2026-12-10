import math
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp.gbsa import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    qsa_gbsa_attention,
)
from vllm_ascend.models.qwen4_exp.hisparse import _attend_npu_kv, _attend_resolved_rows, _expand_decode_indices
from vllm_ascend.models.qwen4_exp.lightning_indexer import (
    _remap_bf16_indexer_pages,
    qsa_select_paged_tokens_lightning_v2,
)
from vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation import prepare_qsa_gbsa_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import (
    expand_qsa_decode_indices,
    pack_qsa_group_indices_npu,
    quantize_qsa_indexer_rows,
    store_qsa_mxfp8_kv,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_resident import gather_resident_qsa

pytestmark = pytest.mark.skipif(not HAS_TRITON, reason="Triton is not available")
requires_a3 = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A3, reason="Requires Ascend A3")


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


@torch.inference_mode()
def test_qsa_expand_decode_indices_replays_into_resolver_buffer() -> None:
    token_topk = 2048
    groups = token_topk // GBSA_COMPRESS_RATIO
    width = token_topk + GBSA_RESIDUAL_TOKENS
    selected = torch.zeros((4, width), dtype=torch.int32, device="npu")
    compact = selected[:, : groups + GBSA_RESIDUAL_TOKENS]
    storage = torch.full((5, width), -7, dtype=torch.int32, device="npu")
    out = storage[:4]

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        expand_qsa_decode_indices(compact, out, GBSA_COMPRESS_RATIO)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        expand_qsa_decode_indices(compact, out, GBSA_COMPRESS_RATIO)

    live = torch.arange(groups + GBSA_RESIDUAL_TOKENS, dtype=torch.int32).repeat(4, 1)
    live[0, 1:groups:2] = -1
    live[1] = -1
    live[2, groups:] = torch.tensor([token_topk, token_topk + 1, -1])
    live[3, groups:] = -1
    compact.copy_(live)
    graph.replay()

    torch.testing.assert_close(out.cpu(), _expand_decode_indices(live), rtol=0, atol=0)
    torch.testing.assert_close(storage[-1].cpu(), torch.full((width,), -7, dtype=torch.int32))


@pytest.mark.parametrize("num_kv_heads", [1, 2])
@torch.inference_mode()
def test_qsa_resolved_attention_replays_changed_rows(num_kv_heads: int) -> None:
    page = GBSA_PAGE_SIZE
    width = 2048 + GBSA_RESIDUAL_TOKENS
    dim = 256
    generator = torch.Generator().manual_seed(23997)
    cache = torch.randn(2, page + 1, num_kv_heads, 2 * dim, dtype=torch.bfloat16, generator=generator)
    cache[0, 0] = float("nan")  # The reserved row cannot be used as padding.
    packed = cache.flatten(2).npu()[:, :page]
    query = torch.randn(2, num_kv_heads * 6, dim, dtype=torch.bfloat16, generator=generator)
    q = query.npu()
    output = torch.empty_like(q)
    physical = torch.full((2, width), -1, device="npu", dtype=torch.int32)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        _attend_resolved_rows(q, packed, physical, num_kv_heads, output, compact_rows=True)

    # Exercise duplicate rows, a page gap, an empty row, and the full top-k plus tail.
    full = (torch.arange(width) % page + page + 1).tolist()
    for selections in (([page + 1, 2, page + 1, 4, page + 2], []), ([1], full)):
        ids = torch.full((2, width), -1, dtype=torch.int32)
        resident_ids = torch.full_like(ids, -1)
        expected = torch.zeros_like(query, dtype=torch.float32)
        for row, selected in enumerate(selections):
            if len(selected) < width // 2:
                # Scatter a short selection around holes and an out-of-range ID.
                resident_ids[row, 1] = cache.shape[0] * cache.shape[1]
                resident_ids[row, : 2 * len(selected) : 2] = torch.tensor(selected, dtype=torch.int32)
            else:
                resident_ids[row] = torch.tensor(selected[::-1], dtype=torch.int32)
            if selected:
                ids[row, : len(selected)] = torch.tensor(selected)
                k, v = cache.flatten(0, 1)[selected].float().transpose(0, 1).chunk(2, dim=-1)
                expected[row] = torch.nn.functional.scaled_dot_product_attention(
                    query[row, :, None].float(), k, v, enable_gqa=True
                ).squeeze(1)
        physical.copy_(ids)
        graph.replay()
        torch.testing.assert_close(output.cpu().float(), expected, atol=0.008, rtol=0.015)

        _attend_resolved_rows(q, packed, resident_ids.npu(), num_kv_heads, output)
        torch.testing.assert_close(output.cpu().float(), expected, atol=0.008, rtol=0.015)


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
        probabilities = (scores / math.sqrt(GBSA_HEAD_DIM)).softmax(-1)
        rows.append(torch.einsum("hs,shd->hd", probabilities, values))
    return torch.stack(rows)


def _make_gbsa_case(seq_lens_values: tuple[int, int] = (9, 11)) -> GbsaCase:
    torch.manual_seed(20261009)
    query = torch.randn((GBSA_ROWS, GBSA_NUM_Q_HEADS, GBSA_HEAD_DIM), dtype=torch.bfloat16, device="npu")
    key_cache = torch.randn((4, GBSA_PAGE_SIZE, GBSA_NUM_KV_HEADS, GBSA_HEAD_DIM), dtype=torch.bfloat16, device="npu")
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
    from vllm_ascend.models.qwen4_exp.qsa import AscendQSAImpl, AscendQSAMetadataBuilder, qsa_metadata_build_scope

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


@requires_a3
@torch.inference_mode()
def test_qsa_bf16_indexer_remaps_strided_pages_on_replay():
    generator = torch.Generator().manual_seed(23997)
    keys = torch.randn(23, 2048, 1, 128, generator=generator, dtype=torch.bfloat16).npu()[:, :160]
    query = torch.randn(3, 4, 128, generator=generator, dtype=torch.bfloat16).npu()
    table = torch.stack((torch.arange(7), torch.arange(7, 14), torch.full((7,), -1))).to("npu", torch.int32)
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([4093, 4130, 0], dtype=torch.int32, device="npu"),
        query_start_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device="npu"),
        logical_positions=torch.tensor([4092, 4129, -1], dtype=torch.int64, device="npu"),
        token_to_req=torch.arange(3, dtype=torch.int32, device="npu"),
        block_table=table,
        num_actual_tokens=3,
    )

    def select(cache, out=None):
        return qsa_select_paged_tokens_lightning_v2(
            query, cache, metadata, 2048, GBSA_COMPRESS_RATIO, out, hisparse_enabled=True
        )

    dense_keys, _ = _remap_bf16_indexer_pages(keys, table)
    assert dense_keys.is_contiguous()
    assert dense_keys.untyped_storage().data_ptr() == keys.untyped_storage().data_ptr()

    expected = select(keys.contiguous())
    result = select(keys)
    torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0)
    other_keys = -keys.contiguous()
    # Keep a second strided layer with different data but identical page geometry.
    other_layer = torch.empty_strided(keys.shape, keys.stride(), dtype=keys.dtype, device=keys.device)
    other_layer.copy_(other_keys)
    other_result = torch.empty_like(result)
    metadata.qsa_bf16_remapped_page_tables = {}
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        select(keys, result)
        select(other_layer, other_result)
    assert len(metadata.qsa_bf16_remapped_page_tables) == 1
    table[:2].copy_(table[:2].flip(1))
    keys[4].mul_(-1)
    expected = select(keys.contiguous())
    other_expected = select(other_keys)
    graph.replay()
    torch.testing.assert_close(result.cpu(), expected.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(other_result.cpu(), other_expected.cpu(), rtol=0, atol=0)
    assert torch.all(result[2].cpu() == -1)


@requires_a3
@pytest.mark.parametrize("kv_heads", [1, 2])
@torch.inference_mode()
def test_qsa_fused_resident_attention_replays_changed_pages(kv_heads):
    generator = torch.Generator().manual_seed(23997)
    head_dim = 256
    packed = torch.randn(9, 192, kv_heads * 2 * head_dim, generator=generator, dtype=torch.bfloat16).npu()[:, :128]
    query = torch.randn(3, kv_heads * 3, head_dim, generator=generator, dtype=torch.bfloat16).npu()
    table = torch.tensor([[2, 6, 1], [4, 3, 7]], dtype=torch.int32, device="npu")
    states = torch.tensor([1, 0, -1], dtype=torch.int32, device="npu")
    requests = torch.arange(3, dtype=torch.int32, device="npu")
    # FULL decode can include a padded request in the cumulative query offsets.
    valid_rows = torch.tensor([3], dtype=torch.int32, device="npu")
    groups = torch.arange(512, device="npu", dtype=torch.int32)
    tail = torch.tensor([[380, 381, 382], [380, -1, -1], [-1, -1, -1]], dtype=torch.int32, device="npu")
    compact = torch.empty((3, 2051), device="npu", dtype=torch.int32)[:, :515]
    compact[:, :512] = groups % 95
    compact[:, 512:] = tail
    result = torch.empty_like(query)

    def forward():
        key, value, invalid = gather_resident_qsa(
            packed, compact, table, states, requests, valid_rows, head_dim, GBSA_COMPRESS_RATIO
        )
        _attend_npu_kv(query, key, value, invalid, invalid.all(1, keepdim=True), result)

    def check():
        logical = _expand_decode_indices(compact)
        page_indices = (logical // packed.shape[1]).clamp_min(0).long()
        pages = table[states.clamp_min(0).long()[:, None], page_indices]
        physical = pages * (packed.stride(0) // packed.stride(1)) + logical.remainder(packed.shape[1])
        physical.masked_fill_((states[:, None] < 0) | (logical < 0) | (pages == 0), -1)
        expected = torch.empty_like(query)
        _attend_resolved_rows(query, packed, physical, kv_heads, expected)
        torch.testing.assert_close(result.cpu(), expected.cpu(), atol=0.004, rtol=0.01)
        assert torch.count_nonzero(result[2].cpu()) == 0

    forward()
    check()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()
    table.copy_(torch.tensor([[7, 5, 1], [8, 6, 4]], dtype=torch.int32, device="npu"))
    packed[6].mul_(-1)
    compact[1, :50].fill_(-1)
    graph.replay()
    check()
