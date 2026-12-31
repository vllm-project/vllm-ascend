# SPDX-License-Identifier: Apache-2.0
"""Check paged addressing, packed request ownership and causal visibility."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.batch_invariant.dsa import attention, indexer

# Test constants are independent of the implementation under test.
_DSA_SCALE = (512 + 64) ** -0.5  # Latent and rotary query dimensions.
# (atol, rtol) for BF16 output, FP32 maximum and exponential sum vs native.
_NATIVE_TOLERANCES = ((1 / 128, 0), (2e-4, 2e-4), (2e-3, 5e-4))

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.TRITON_BI_DSA), reason="requires Triton BI DSA"
)


@pytest.fixture(scope="module", autouse=True)
def load_native_ops():
    # Standalone runs do not go through the worker's lazy C++ op initialization.
    import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401


def test_attention_subnormal_rescale():
    # A 90-point increase within one split makes exp(old_max - new_max)
    # subnormal in FP32. Place the change between KV tiles within one split.
    q = torch.zeros((1, 8, 512), device="npu", dtype=torch.bfloat16)
    q[..., 0] = 1
    kv = q.new_zeros((1, 128, 1, 512))
    kv[:, :64, :, 0] = -90
    kv[:, 64:, :, 1] = 2
    ids = torch.full((1, 1, 2048), -1, dtype=torch.int32, device=q.device)
    ids[0, 0, :128] = torch.arange(128, dtype=ids.dtype, device=q.device)
    out, maximum, total = attention(
        query=q,
        query_rope=q.new_zeros((1, 8, 64)),
        key=kv,
        key_rope=kv.new_zeros((1, 128, 1, 64)),
        sparse_indices=ids,
        block_table=ids.new_zeros((1, 1)),
        cumulative=ids.new_ones(1),
        sequence=ids.new_full((1,), 128),
        scale=1.0,
        return_softmax_lse=True,
    )
    expected = torch.zeros_like(q, device="cpu")
    expected[..., 1] = 2
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(maximum.cpu(), torch.zeros(1, 1, 8), atol=0, rtol=0)
    torch.testing.assert_close(total.cpu(), torch.full((1, 1, 8), 64.0), atol=0, rtol=0)


def test_attention_page_offsets_cross_int32_boundary():
    # Keep wrapped offsets inside the allocation so a regression reads sentinels.
    page_size, latent_dim = 128, 512
    boundary = (torch.iinfo(torch.int32).max + 1) // (page_size * latent_dim)
    storage = torch.empty((2 * boundary + 2, page_size, 1, latent_dim), dtype=torch.bfloat16, device="npu")
    kv = storage[boundary:]
    storage[0, 0].fill_(-5)
    storage[1, 0].fill_(-6)
    for i in range(3):
        kv[boundary - 1 + i, 0].fill_(i + 1)
    table = torch.tensor([[boundary - 1], [boundary], [boundary + 1]], dtype=torch.int32, device="npu")
    ids = table.new_full((3, 1, 2048), -1)
    ids[:, :, 0] = 0
    out = attention(
        query=kv.new_zeros((3, 16, latent_dim)),
        query_rope=kv.new_zeros((3, 16, 64)),
        key=kv,
        key_rope=kv.new_zeros((boundary + 2, page_size, 1, 64)),
        sparse_indices=ids,
        block_table=table,
        cumulative=table.new_tensor([1, 2, 3]),
        sequence=table.new_ones(3),
        scale=1.0,
    )
    expected = torch.tensor([1, 2, 3], dtype=kv.dtype)[:, None, None].expand_as(out.cpu())
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("counts", [(1, 1), (2, 3)], ids=["decode", "ragged-prefill"])
def test_indexer_to_attention(counts):
    page = 256
    length = (35, 43)
    table = torch.tensor([[1], [0]], dtype=torch.int32, device="npu")
    seq = torch.tensor(length, dtype=torch.int32, device="npu")
    cum = torch.tensor(counts, dtype=torch.int32, device="npu").cumsum(0, dtype=torch.int32)
    tokens = sum(counts)
    shape = (2, page, 1, 128)
    # Distinct integer scores so top-k comparisons have no tie ambiguity.
    keys = torch.zeros(shape, dtype=torch.bfloat16, device="npu")
    keys[:, :, 0, 0] = torch.arange(page, device="npu").to(keys.dtype)
    q = keys.new_zeros((tokens, 64, 128))
    q[:, :, 0] = 1
    ids = indexer(q, keys, q.new_ones((tokens, 64)), table, cum, seq, sparse_count=32)
    ends = [s - c + i + 1 for s, c in zip(length, counts) for i in range(c)]
    expected_ids = torch.tensor([list(range(end - 1, end - 33, -1)) for end in ends], dtype=torch.int32)
    torch.testing.assert_close(ids.cpu(), expected_ids[:, None, :], atol=0, rtol=0)

    # Zero logits give uniform attention. Different page contents detect swapped requests.
    kv = keys.new_zeros((2, page, 1, 512))
    kv[1, 20:] = 1
    kv[0, 30:] = -1
    out = attention(
        query=q.new_zeros((tokens, 16, 512)),
        query_rope=q.new_zeros((tokens, 16, 64)),
        key=kv,
        key_rope=q.new_zeros((2, page, 1, 64)),
        sparse_indices=ids,
        block_table=table,
        cumulative=cum,
        sequence=seq,
        scale=1.0,
    )
    means = [
        sum((v >= 20) if t < counts[0] else -(v >= 30) for v in row) / 32 for t, row in enumerate(expected_ids.tolist())
    ]
    expected = torch.tensor(means, dtype=torch.bfloat16)[:, None, None].expand(tokens, 16, 512)
    torch.testing.assert_close(out.cpu(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("counts", [(1,) * 257, (3, 254)], ids=["decode", "packed"])
def test_indexer_chunk_boundary(heads, counts, monkeypatch):
    from vllm_ascend.ops.triton.batch_invariant.dsa import indexer_kernel as kernel

    # The second chunk starts either at request 256 or within request 1.
    torch.manual_seed(7)
    q = torch.randn((sum(counts), heads, 128), dtype=torch.bfloat16, device="npu")
    w = q.new_ones(q.shape[:2])
    cache = torch.randn((9, 128, 1, 128), dtype=q.dtype, device=q.device)
    table = torch.arange(len(counts) * 3, dtype=torch.int32, device=q.device).reshape(-1, 3) % 9
    cu = table.new_tensor(counts).cumsum(0, dtype=torch.int32)
    lengths = table.new_full((len(counts),), 321)
    args = q, cache, w, table, cu, lengths
    with patch.object(kernel, "_score_chunk", wraps=kernel._score_chunk) as score:
        actual = indexer(*args)
    assert [len(call.args[0]) for call in score.call_args_list] == [256, 1]
    monkeypatch.setattr(kernel, "_QUERY_CHUNK", len(q))
    expected = indexer(*args)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "counts,heads,replay",
    [
        ((1, 1), 64, False),
        ((2, 3), 64, False),
        ((1, 1), 64, True),
        ((2, 3), 64, True),
        ((2, 3), 16, True),
    ],
)
def test_device_entry_native_vs_bi(counts, heads, replay, monkeypatch):
    from vllm_ascend import batch_invariant as bi
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.triton.batch_invariant import dsa

    tokens = sum(counts)
    q = torch.zeros((tokens, heads, 128), dtype=torch.bfloat16, device="npu")
    q[:, :, 0] = 1
    k = q.new_zeros((2, 128, 1, 128))
    k[:, :, 0, 0] = torch.arange(128, device="npu").to(k.dtype)
    w = q.new_ones((tokens, heads))
    meta = SimpleNamespace(block_table=torch.tensor([[1], [0]], device="npu", dtype=torch.int32))
    seq = torch.tensor([35, 43], device="npu", dtype=torch.int32)
    cum = torch.tensor(counts, device="npu").cumsum(0, dtype=torch.int32)
    kv = q.new_zeros((2, 128, 1, 512))
    kv[1, 20:] = 1
    kv[0, 30:] = -1
    rope = q.new_zeros((2, 128, 1, 64))
    qq, qr = q.new_zeros((tokens, 16, 512)), q.new_zeros((tokens, 16, 64))
    impl = SimpleNamespace(qk_rope_head_dim=64, enable_sparse_sfa_c8=False, scale=1.0)

    def run(stats=False):
        ids = DeviceOperator.indexer_select_post_process(
            q, None, None, w, (k,), 0, 0, meta, cum, seq, False, False, True
        )
        result = DeviceOperator.execute_sparse_flash_attention_process(
            impl, qq, qr, (kv, rope), ids, meta, cum, seq, return_lse=stats
        )
        return (ids, *result) if stats else (ids, result)

    native_sfa = torch.ops._C_ascend.npu_sparse_flash_attention
    native_li = bi.torch_npu.npu_lightning_indexer
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", native_sfa)
    monkeypatch.setattr(bi.torch_npu, "npu_lightning_indexer", native_li)
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", False)
    bi.init_batch_invariance()
    assert torch.ops._C_ascend.npu_sparse_flash_attention is native_sfa
    assert bi.torch_npu.npu_lightning_indexer is native_li
    native_ids, native_out = run()

    # Exercise the BI switch, isolating unrelated global environment / ATen registrations.
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(bi, "override_envs_for_invariance", lambda: None)
    monkeypatch.setattr(bi, "HAS_ASCENDC_BATCH_INVARIANT", False)
    monkeypatch.setattr(torch.library, "Library", Mock())
    monkeypatch.setattr(bi.torch_npu, "npu_add_rms_norm", bi.torch_npu.npu_add_rms_norm)
    bi.init_batch_invariance()
    bi._register_dsa_backend()
    assert torch.ops._C_ascend.npu_sparse_flash_attention.default is native_sfa.default
    assert bi.torch_npu.npu_lightning_indexer.native is native_li
    with (
        patch.object(dsa, "indexer", wraps=dsa.indexer) as li,
        patch.object(dsa, "attention", wraps=dsa.attention) as sfa,
    ):
        ids, out = run()
    li.assert_called_once()
    sfa.assert_called_once()
    # Compare the selected set, not a backend's order of top-k indices.
    torch.testing.assert_close(ids.cpu().sort().values, native_ids.cpu().sort().values, rtol=0, atol=0)
    torch.testing.assert_close(out.cpu(), native_out.cpu(), rtol=0, atol=1 / 128)
    if replay:
        # Warm up this exact variant before capture; replay must read live metadata,
        # not the query lengths or owner mapping from the original capture.
        before = run(stats=True)[0].cpu()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with (
            patch.object(dsa, "indexer", wraps=dsa.indexer) as li,
            patch.object(dsa, "attention", wraps=dsa.attention) as sfa,
            torch.npu.graph(graph),
        ):
            captured = run(stats=True)
        li.assert_called_once()
        sfa.assert_called_once()
        seq.copy_(seq.new_tensor([23, 31]))
        if counts != (1, 1):
            cum.copy_(cum.new_tensor([3, tokens]))
        expected = run(stats=True)
        graph.replay()
        torch.npu.synchronize()
        assert not torch.equal(before, expected[0].cpu())
        for actual, eager in zip(captured, expected, strict=True):
            torch.testing.assert_close(actual.cpu(), eager.cpu(), atol=0, rtol=0)


@pytest.mark.parametrize("heads", [1, 2, 4, 8, 16])
def test_mixed_prefill_and_single_decode_pv_rounding(heads):
    """Packed and singleton queries must select the same KV pages and round PV identically."""
    batch, context, page = 32, 2048, 128
    pages = batch * context // page
    tokens = context + batch - 1
    seed = 122901
    gen = torch.Generator().manual_seed(seed)
    table = torch.randperm(pages, generator=gen).reshape(batch, -1).int().npu()

    def gauss(*shape, scale=1.0):
        return (torch.randn(shape, generator=gen) * scale).bfloat16().npu()

    iq = gauss(tokens, 64, 128, scale=128**-0.5)
    ik = gauss(pages, page, 1, 128)
    weights = gauss(tokens, 64, scale=64**-0.5)
    ends = torch.arange(context, context + batch, dtype=torch.int32, device="npu")
    lengths = torch.full_like(ends, context)
    ids = indexer(iq, ik, weights, table, ends, lengths)

    # Keep the selected order fixed so only the Attention path changes.
    gen.manual_seed(1729 + seed + heads)

    def rand(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16).npu()

    key, rope = rand(pages, page, 1, 512), rand(pages, page, 1, 64)
    q, qr = rand(tokens, heads, 512), rand(tokens, heads, 64)

    def run(rows, requests, cumulative):
        return attention(
            query=q[rows],
            query_rope=qr[rows],
            key=key,
            key_rope=rope,
            sparse_indices=ids[rows],
            block_table=table[requests],
            cumulative=cumulative,
            sequence=lengths[requests],
            scale=_DSA_SCALE,
            return_softmax_lse=True,
        )

    full = run(slice(None), slice(None), ends)
    one = ends.new_ones(1)
    for i in range(1, batch):
        pos = context + i - 1
        single = run(slice(pos, pos + 1), slice(i, i + 1), one)
        for name, axis, batched, actual in zip(("output", "max", "sum"), (0, 1, 1), full, single, strict=True):
            expected = batched.narrow(axis, pos, 1).cpu().contiguous()
            assert torch.isfinite(expected).all()
            assert torch.equal(expected.view(torch.uint8), actual.cpu().contiguous().view(torch.uint8)), (i, name)


@pytest.mark.parametrize("heads", [96, 128])
@pytest.mark.parametrize("width", [1, 3], ids=["decode", "prefill"])
def test_large_query_groups(heads, width, monkeypatch):
    from vllm_ascend import batch_invariant as bi
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.triton.batch_invariant import dsa

    gen = torch.Generator().manual_seed(128 + width)

    def rand(*shape):
        return torch.randn(shape, generator=gen).bfloat16().npu()

    n = 32
    q, qr = rand(n * width, heads, 512), rand(n * width, heads, 64)
    kv = (rand(n * 2, 128, 1, 512), rand(n * 2, 128, 1, 64))
    table = torch.randperm(n * 2, generator=gen).int().view(n, 2).npu()
    lengths = torch.arange(127, 127 + n, dtype=torch.int32)
    visible = lengths[:, None] - width + torch.arange(1, width + 1)
    ids = torch.arange(2048, dtype=torch.int32).expand(n * width, 1, -1).clone()
    ids.masked_fill_(ids >= visible.reshape(-1, 1, 1), -1)
    ids, lengths = ids.npu(), lengths.npu()
    impl = SimpleNamespace(qk_rope_head_dim=64, scale=_DSA_SCALE)

    def run(start, size, stats=True):
        s = slice(start * width, (start + size) * width)
        cum = torch.arange(1, size + 1, dtype=torch.int32).mul(width).npu()
        return DeviceOperator.execute_sparse_flash_attention_process(
            impl,
            q[s],
            qr[s],
            kv,
            ids[s],
            SimpleNamespace(block_table=table[start : start + size]),
            cum,
            lengths[start : start + size],
            return_lse=stats,
        )

    op = torch.ops._C_ascend
    native = op.npu_sparse_flash_attention
    monkeypatch.setattr(op, "npu_sparse_flash_attention", getattr(native, "native", native))
    ref = run(0, n)
    monkeypatch.setattr(bi.torch_npu, "npu_lightning_indexer", bi.torch_npu.npu_lightning_indexer)
    bi._register_dsa_backend()
    with patch.object(dsa, "attention", wraps=dsa.attention) as hit:
        full = run(0, n)
        assert hit.call_args.kwargs["query"].shape[1] == 128
        assert full[0].shape == q.shape and full[1].shape == full[2].shape == (1, n * width, heads)
        for a, b, (atol, rtol) in zip(full, ref, _NATIVE_TOLERANCES, strict=True):
            torch.testing.assert_close(a.cpu(), b.cpu(), atol=atol, rtol=rtol)
        assert torch.equal(run(0, n, False).cpu().view(torch.int16), full[0].cpu().view(torch.int16))
        for i in range(n):
            for j, single in enumerate(run(i, 1)):
                batched = full[j].narrow(int(j > 0), i * width, width)
                assert torch.equal(
                    single.cpu().contiguous().view(torch.uint8), batched.cpu().contiguous().view(torch.uint8)
                )
        assert hit.call_count == n + 2


def test_nope_keeps_native(monkeypatch):
    from vllm_ascend import batch_invariant as bi
    from vllm_ascend.device.device_op import DeviceOperator
    from vllm_ascend.ops.triton.batch_invariant import dsa

    impl = SimpleNamespace(qk_rope_head_dim=0, scale=_DSA_SCALE)
    q = torch.ones((1, 16, 512), device="npu", dtype=torch.bfloat16)
    k = q.new_ones((1, 128, 1, 512))
    ids = torch.full((1, 1, 2048), -1, dtype=torch.int32, device="npu")
    ids[..., 0] = 0
    length = ids.new_tensor([1])
    meta = SimpleNamespace(block_table=ids.new_tensor([[0]]))
    native = torch.ops._C_ascend.npu_sparse_flash_attention
    fallback = Mock(wraps=native)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", fallback)
    monkeypatch.setattr(bi.torch_npu, "npu_lightning_indexer", bi.torch_npu.npu_lightning_indexer)
    bi._register_dsa_backend()
    with patch.object(dsa, "attention", side_effect=AssertionError("unexpected BI dispatch")):
        out = DeviceOperator.execute_sparse_flash_attention_process(
            impl, q, None, (k, k[..., :64].contiguous()), ids, meta, length, length
        )
    fallback.assert_called_once()
    torch.testing.assert_close(out.cpu(), torch.ones_like(out, device="cpu"), rtol=0, atol=0)


@pytest.mark.parametrize(
    "counts,lens",
    [((1, 1), (730, 700)), ((2, 3), (730, 700)), ((128, 129), (730, 700)), ((1, 1), (0, 700)), ((1, 1), (2190, 700))],
)
def test_optional_stats_against_native(counts, lens):
    from vllm_ascend.ops.triton.batch_invariant import dsa

    t, h = sum(counts), 16
    gen = torch.Generator().manual_seed(12345)

    def rand(*shape):
        return torch.randn(shape, generator=gen).bfloat16().npu()

    def ints(data):
        return torch.as_tensor(data, dtype=torch.int32, device="npu")

    q, qr = rand(t, h, 512), rand(t, h, 64)
    pages = (max(lens) + 127) // 128
    k, kr = rand(2 * pages, 128, 1, 512), rand(2 * pages, 128, 1, 64)
    visible = [s - n + i + 1 for s, n in zip(lens, counts) for i in range(n)]
    idx = torch.arange(2048).expand(t, -1).clone()
    idx[idx >= torch.tensor(visible)[:, None]] = -1
    idx[0] = -1  # no valid key on this shard
    args = q, k, k, ints(idx[:, None]), _DSA_SCALE
    kw = dict(
        block_table=ints([list(range(pages, 2 * pages)), list(range(pages))]),
        actual_seq_lengths_query=ints([counts[0], t]),
        actual_seq_lengths_kv=ints(lens),
        layout_query="TND",
        layout_kv="PA_BSND",
        query_rope=qr,
        key_rope=kr,
        sparse_mode=3,
        attention_mode=2,
    )
    ref, rm, rz = torch.ops._C_ascend.npu_sparse_flash_attention(*args, **kw, return_softmax_lse=True)
    with patch.object(dsa, "attention", wraps=dsa.attention) as hit:
        base, empty_m, empty_z = dsa.npu_sparse_flash_attention(*args, **kw)
        out, m, z = dsa.npu_sparse_flash_attention(*args, **kw, return_softmax_lse=True)
        assert hit.call_count == 2 and empty_m.numel() == empty_z.numel() == 0
    assert m.shape == z.shape == rm.shape == rz.shape == (1, t, h)
    assert m.dtype == z.dtype == rm.dtype == rz.dtype == torch.float32
    out, ref, m, z, rm, rz = [a.cpu() for a in (out, ref, m, z, rm, rz)]
    assert torch.equal(out.view(torch.int16), base.cpu().view(torch.int16))
    torch.testing.assert_close(m[:, 0], rm[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(z[:, 0], rz[:, 0], atol=0, rtol=0)
    valid_rows = ((out[1:], ref[1:]), (m[:, 1:], rm[:, 1:]), (z[:, 1:], rz[:, 1:]))
    for (actual, expected), (atol, rtol) in zip(valid_rows, _NATIVE_TOLERANCES, strict=True):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
