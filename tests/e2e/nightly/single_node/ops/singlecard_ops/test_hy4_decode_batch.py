# SPDX-License-Identifier: Apache-2.0
"""Row-independent Decode kernels on Ascend 950DT, including replays with padding."""

# ruff: noqa: E402 -- skip before importing the NPU backend on CPU-only hosts.
import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")
pytest.importorskip("cann_ops_transformer")

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.hy_v4_flash import attention_backend
from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention
from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import gate_dynamic_mx_quant
from vllm_ascend.ops.triton.hy_v4_flash.ihc import _parallel_precise_mean, fused_ihc_pre_tail
from vllm_ascend.ops.triton.hy_v4_flash.indexpool_ops import copy_pool_keys, refresh_pages, select_pages, write_pages
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


@pytest.fixture(autouse=True)
def require_950():
    if not torch.npu.is_available() or not is_950():
        pytest.skip("requires Ascend 950")
    torch.npu.set_device(0)
    torch.manual_seed(617)


@pytest.mark.parametrize("rows", [1, 6, 42, 48, 54, 96, 102, 192, 384, 512])
def test_ihc_replay_matches_per_row_mean_and_eager_gates(rows):
    hidden = torch.randn(rows, 4, 3072, dtype=torch.bfloat16, device="npu")
    mixes = torch.randn(8, rows, device="npu").T
    scales = torch.tensor([1.1, -0.625], device="npu")
    bias = torch.randn(8, device="npu")

    def forward():
        squares = hidden.flatten(1).float().square()
        means = _parallel_precise_mean(squares, None, list(range(rows)), ())
        value, gates = fused_ihc_pre_tail(hidden, mixes, (means + 1e-6).rsqrt(), scales, bias, 2.0, 1e-6)
        return means, value, gates

    forward()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        means, value, gates = forward()
    for factor in (1.0, -3.0):
        hidden.mul_(factor)
        mixes.mul_(factor)
        graph.replay()
        flat = hidden.flatten(1).float().square()
        expected_mean = torch.cat([flat[i : i + 1].mean(dim=-1, keepdim=True) for i in range(rows)])
        assert torch.equal(means, expected_mean)
        expected = mixes * (expected_mean + 1e-6).rsqrt()
        pre, post = expected.chunk(2, dim=1)
        pre = (pre * scales[0] + bias[:4]).sigmoid() + 1e-6
        post = 2.0 * (post * scales[1] + bias[4:]).sigmoid() + 1e-6
        assert torch.equal(gates, post)
        assert torch.equal(value, (pre.unsqueeze(-1) * hidden).sum(1).to(hidden.dtype))


@pytest.mark.parametrize("rows,width", [(1, 1024), (42, 2048), (96, 4096), (102, 4096), (192, 8192), (512, 8192)])
def test_output_gate_quantization_bytes(rows, width):
    x = torch.randn(rows, width, device="npu", dtype=torch.bfloat16)
    gate = torch.randn_like(x)
    gate_dynamic_mx_quant(x, gate)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        actual = gate_dynamic_mx_quant(x, gate)
    for gain in (0.25, 4.0):
        gate.mul_(gain)
        graph.replay()
        expected = torch_npu.npu_dynamic_mx_quant(
            x * gate.sigmoid(), dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT
        )
        for a, e in zip(actual, expected):
            assert torch.equal(a.view(torch.uint8), e.view(torch.uint8))


@pytest.mark.parametrize("count", [0, 1, 15, 16, 17, 33, 64])
def test_index_page_updates_cover_partial_tiles(count):
    keys = torch.randn(count, 128, device="npu", dtype=torch.bfloat16)
    pages = torch.zeros(8, 16, 1, 128, device="npu", dtype=torch.bfloat16)
    table = torch.tensor([6, 3, 0, 4, 1, 5, 2, 7], device="npu", dtype=torch.int32)
    expected = pages.clone()
    for start, stop in [(3, 3 + count), (9, 9 + count // 2)]:
        a = torch.tensor(start, device="npu")
        b = torch.tensor(stop, device="npu")
        write_pages(keys, pages, table, a, b, 64)
        for g in range(start, stop):
            expected[table[g // 16].long(), g % 16, 0] = keys[g - start]
        assert torch.equal(pages, expected)


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 32])
def test_indexer_partial_replay_preserves_live_queries(batch):
    groups = 2048
    phys = groups // 16
    table = torch.randperm(phys, device="npu").int().repeat(batch, 1)
    keys = torch.randn(groups, 128, device="npu", dtype=torch.bfloat16)
    cache = torch.zeros(groups * 4, 1000, device="npu", dtype=torch.uint8)
    pages = torch.zeros(phys, 16, 1, 128, device="npu", dtype=torch.bfloat16)
    copy_pool_keys(cache, table[0], keys, 0, 64, 4, write=True)
    for length in (2048, 5303, 8191):
        refresh_pages(cache, pages, table[0], 64, length)
    q = torch.randn(batch * 6, 16, 128, device="npu", dtype=torch.bfloat16)
    w = torch.rand(batch * 6, 16, device="npu")
    full = 5161 + torch.arange(batch, device="npu")[:, None] * 17 + torch.arange(6, device="npu")
    visible = full.clone()
    select_pages(q, w, pages, table, visible, groups)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        got = select_pages(q, w, pages, table, visible, groups)
    for tail in (0, 1, 3):
        live = torch.arange(6, device="npu")[None, :] < (6 - (torch.arange(batch, device="npu") + tail) % 7)[:, None]
        visible.copy_(full.masked_fill(~live, -1))
        graph.replay()
        expected = select_pages(q, w, pages, table, full, groups).masked_fill(~live[..., None], -1)
        assert torch.equal(got, expected)


@pytest.mark.parametrize("heads,width", [(32, 2048), (64, 512)])
@pytest.mark.parametrize("batch", [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32, 64, 128])
def test_tiled_c8_replay_matches_independent_requests(batch, heads, width):
    from vllm_ascend.ops.triton.hy_v4_flash.attention_ops import attend_compact_c8

    block_size, blocks, queries = 64, width // 64, 6
    rows = (blocks + 3) * block_size
    latent = torch.randn(rows, 512, device="npu").to(torch.float8_e4m3fn)
    rope = torch.randn(rows, 64, device="npu", dtype=torch.bfloat16) * 0.1
    scales = torch.full((rows, 4), 0.125, device="npu")
    cache = torch.cat([x.contiguous().view(torch.uint8) for x in (latent, rope, scales)], dim=1)
    tables = torch.stack([torch.randperm(blocks + 3, device="npu")[:blocks] for _ in range(batch)]).int()
    ids = torch.arange(width, device="npu").expand(batch, queries, -1).clone()
    query = torch.randn(batch * queries, heads, 576, device="npu", dtype=torch.bfloat16) * 0.1
    layer = AscendHYV4FlashAttention.__new__(AscendHYV4FlashAttention)
    torch.nn.Module.__init__(layer)
    layer.learnable_sink_param = torch.randn(heads, device="npu")
    layer.scale = 576**-0.5
    attention_backend._compact_c8_context(layer, query, cache, tables, block_size, ids)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        got = attention_backend._compact_c8_context(layer, query, cache, tables, block_size, ids)
    for shift in (0, 19):
        lengths = (torch.arange(batch * queries, device="npu") * 137 + shift) % (width + 1)
        ids.copy_(torch.arange(width, device="npu").expand_as(ids))
        ids.masked_fill_(ids >= lengths.reshape(batch, queries, 1), -1)
        graph.replay()
        for i in range(batch):
            slots = slice(i * queries, (i + 1) * queries)
            packed = layer._gather(cache, tables[i], block_size, ids[i].clamp_min(0), slice(cache.shape[-1]))
            reference = attend_compact_c8(query[slots], packed, ids[i], layer.learnable_sink_param, layer.scale)
            torch.testing.assert_close(got[slots], reference, rtol=0, atol=0)


@pytest.mark.parametrize("length", [48, 128, 385])
def test_mixed_precise_mean_preserves_other_rows(length):
    x = torch.randn(length, 12288, device="npu").square()
    rows = [i for i in range(length) if i % 23 != 7]
    expected = torch.full((length, 1), -1.0, device="npu")
    got = _parallel_precise_mean(x, expected.clone(), rows, ())
    for i in rows:
        torch.mean(x[i : i + 1], dim=-1, keepdim=True, out=expected[i : i + 1])
    assert torch.equal(got, expected)
