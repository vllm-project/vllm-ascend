# SPDX-License-Identifier: Apache-2.0
"""Compare cached decode and chunked prefill with full causal sqrt ALiBi."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch_npu
from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationConfig, CompilationMode, CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.forward_context import create_forward_context, override_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.models.step1 import StepAttention, _get_step_alibi_slopes
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.e2e.pull_request.one_card.attention_utils import BatchSpec, create_common_attn_metadata
from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.worker.v2.block_table import AscendBlockTables

HEADS, KV_HEADS, DIM, BLOCK = 48, 4, 64, 128


def _run_batch(layer, config, query, key, value, batch, pages, state):
    """Each short request has one physical page. Only new tokens are packed."""
    common = create_common_attn_metadata(batch, BLOCK, query.device)
    common.attn_state = state
    positions = [torch.arange(k - q, k) for q, k in zip(batch.query_lens, batch.seq_lens)]
    common.positions = torch.cat(positions).to(query.device)
    common.block_table_tensor = torch.tensor(pages, dtype=torch.int32, device=query.device).view(-1, 1)
    slots = torch.cat([page * BLOCK + pos for page, pos in zip(pages, positions)]).to(query.device)
    common.slot_mapping = slots
    return _forward(layer, config, query, key, value, common)


def _build_context(layer, config, common):
    builder = layer.get_attn_backend().get_builder_cls()(
        layer.get_kv_cache_config(config).spec, [layer.layer_name], config, common.query_start_loc.device
    )
    metadata = builder.build(common_prefix_len=0, common_attn_metadata=common)
    name = layer.layer_name
    context = create_forward_context({name: metadata}, config, slot_mapping={name: common.slot_mapping})
    return context, metadata


def _forward(layer, config, query, key, value, common):
    context, metadata = _build_context(layer, config, common)
    with override_forward_context(context):
        output = layer(query, key, value)
    return output.view(-1, HEADS, DIM).float().cpu(), metadata


def _single_request_state(prefix_len, q_len):
    if prefix_len == 0:
        return AscendAttentionState.PrefillNoCache
    if q_len == 1:
        return AscendAttentionState.DecodeOnly
    return AscendAttentionState.ChunkedPrefill


def _run_step(layer, config, query, key, value, start, end):
    q_len = end - start
    state = _single_request_state(start, q_len)
    batch = BatchSpec(seq_lens=[end], query_lens=[q_len])
    inputs = (query[start:end], key[start:end], value[start:end])
    return _run_batch(layer, config, *inputs, batch, [0], state)[0]


def _make_layer(config, slopes, index, num_pages=1):
    with set_default_torch_dtype(torch.bfloat16):
        layer = Attention(
            HEADS,
            DIM,
            DIM**-0.5,
            num_kv_heads=KV_HEADS,
            alibi_slopes=slopes.tolist(),
            use_alibi_sqrt=True,
            cache_config=config.cache_config,
            prefix=f"model.layers.{index}.self_attn.attn",
        )
    # Step1 leaves backend selection to vLLM and the platform plugin.
    assert layer.get_attn_backend() is AscendAttentionBackend
    assert layer.impl.use_alibi_sqrt
    layer.kv_cache = torch.full((2, num_pages, BLOCK, KV_HEADS, DIM), -7, dtype=torch.bfloat16, device="npu")
    return layer


def _make_config(max_model_len=2 * BLOCK):
    config = VllmConfig(
        cache_config=CacheConfig(block_size=BLOCK, cache_dtype="bfloat16"),
        compilation_config=CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE),
    )
    # Minimal model attributes for the selector and the metadata builder.
    config.model_config = SimpleNamespace(
        max_model_len=max_model_len,
        runner_type="generate",
        is_mm_prefix_lm=False,
        dtype=torch.bfloat16,
        rswa_window=None,
        enforce_eager=True,
    )
    init_ascend_config(config)
    return config


@pytest.fixture
def config():
    try:
        yield _make_config()
    finally:
        clear_ascend_config()


def _reference(q, k, v, slopes):
    # Independent FP32 reference for the complete sequence, without paging.
    dense_k, dense_v = [x.float().repeat_interleave(HEADS // KV_HEADS, dim=1).transpose(0, 1) for x in (k, v)]
    scores = (q.float().transpose(0, 1) @ dense_k.transpose(-1, -2)) * DIM**-0.5
    pos = torch.arange(len(q))
    distance = pos[:, None] - pos
    scores -= slopes[:, None, None] * distance.abs().float().sqrt()
    scores.masked_fill_(distance < 0, -torch.inf)
    return (scores.softmax(-1) @ dense_v).transpose(0, 1)


@pytest.mark.parametrize("tp_size, local_kv_heads", [(2, 2), (8, 1)], ids=["sharded-kv", "replicated-kv"])
def test_step_attention_sqrt_alibi_tp_slopes(config, tp_size, local_kv_heads):
    """Simulate TP ranks at initialization and check the slopes stored by Ascend."""
    model = SimpleNamespace(hidden_size=HEADS * DIM, num_attention_heads=HEADS, num_attention_groups=KV_HEADS)
    shards = []
    with set_current_vllm_config(config), set_default_torch_dtype(torch.bfloat16):
        for rank in range(tp_size):
            group = SimpleNamespace(world_size=tp_size, rank_in_group=rank)
            # All ranks share one process, so each needs a distinct layer name.
            with patch.object(parallel_state, "_TP", group):
                step = StepAttention(model, cache_config=config.cache_config, prefix=f"model.layers.{rank}.self_attn")
            assert step.attn.get_attn_backend() is AscendAttentionBackend
            impl = step.attn.impl
            assert impl.use_alibi_sqrt
            assert impl.num_heads == HEADS // tp_size
            assert impl.num_kv_heads == local_kv_heads
            assert impl.alibi_slopes.shape == (impl.num_heads,)
            shards.append(impl.alibi_slopes)

    # Generating slopes from the local head count changes the base even for rank 0.
    torch.testing.assert_close(torch.cat(shards).cpu(), _get_step_alibi_slopes(HEADS), rtol=0, atol=0)


@pytest.mark.parametrize("tile_rows", [5, 2], ids=["full", "tiled"])
@torch.inference_mode()
def test_step_attention_sqrt_alibi_prefill(config, tile_rows):
    """Exercise the strided Q/K/V views produced by StepAttention's fused projection."""
    n = 5
    hidden_size = HEADS * DIM
    model = SimpleNamespace(hidden_size=hidden_size, num_attention_heads=HEADS, num_attention_groups=KV_HEADS)
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    # Each one-hot token picks one column from the fused weight. The identity
    # output projection allows a direct comparison with the attention reference.
    hidden = torch.eye(n, hidden_size, dtype=torch.bfloat16)
    generator = torch.Generator().manual_seed(22225)
    qkv = torch.randn(n, (HEADS + 2 * KV_HEADS) * DIM, generator=generator).bfloat16()
    q, k, v = qkv.view(n, -1, DIM).split([HEADS, KV_HEADS, KV_HEADS], dim=1)
    expected = _reference(q, k, v, _get_step_alibi_slopes(HEADS))

    with set_current_vllm_config(config), patch.object(parallel_state, "_TP", group):
        with set_default_torch_dtype(torch.bfloat16):
            step = StepAttention(model, cache_config=config.cache_config, prefix="model.layers.0.self_attn")
        step.qkv_proj.weight.zero_()
        step.qkv_proj.weight[:, :n].copy_(qkv.T)
        torch.nn.init.eye_(step.o_proj.weight)
        step.to("npu")
        layer = step.attn
        assert layer.get_attn_backend() is AscendAttentionBackend
        assert layer.impl.use_alibi_sqrt
        cache = torch.full((2, 1, BLOCK, KV_HEADS, DIM), -7, device="npu", dtype=torch.bfloat16)
        layer.kv_cache = cache
        common = create_common_attn_metadata(BatchSpec(seq_lens=[n], query_lens=[n]), BLOCK, cache.device)
        common.attn_state = AscendAttentionState.PrefillNoCache
        context, _ = _build_context(layer, config, common)
        with (
            override_forward_context(context),
            patch("vllm_ascend.attention.alibi._MAX_PSE_ELEMENTS", HEADS * n * tile_rows),
        ):
            output = step(hidden.to(cache.device))
        torch.testing.assert_close(cache[:, 0, :n].cpu(), torch.stack([k, v]), atol=0, rtol=0)
        assert (cache[:, 0, n:].cpu() == -7).all()
        torch.testing.assert_close(output.float().cpu(), expected.flatten(1), atol=0.01, rtol=0.01)


@pytest.mark.parametrize("total", [4, 5], ids=["decode", "chunked_prefill"])
@pytest.mark.parametrize("case", ["self", "weights", "random"])
@torch.inference_mode()
def test_sqrt_alibi_cached_attention(case, total, config):
    slopes = _get_step_alibi_slopes(HEADS)
    # Cache A, B, C. The next call receives either D or D, E.
    prefix_len = 3
    q = torch.zeros(total, HEADS, DIM, dtype=torch.bfloat16)
    k = torch.zeros(total, KV_HEADS, DIM, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    if case == "self":
        v[-1].fill_(1)  # Only the last token may see this value.
    elif case == "weights":
        v[:, :, :total] = torch.eye(total)[:, None, :]  # Expose each key's attention probability.
    else:
        generator = torch.Generator().manual_seed(22225)
        for tensor in (q, k, v):
            tensor.normal_(generator=generator)

    expected = _reference(q, k, v, slopes)
    with set_current_vllm_config(config):
        query, key, value = (x.to("npu") for x in (q, k, v))
        atol = 0.01 if case == "random" else 0.004
        full = _run_step(_make_layer(config, slopes, 0), config, query, key, value, 0, total)
        torch.testing.assert_close(full, expected, atol=atol, rtol=0)

        layer = _make_layer(config, slopes, 1)
        cache = layer.kv_cache
        expected_cache = cache.cpu()
        for start, end in [(0, prefix_len), (prefix_len, total)]:
            out = _run_step(layer, config, query, key, value, start, end)
            assert layer.kv_cache is cache
            expected_cache[:, 0, start:end] = torch.stack((k[start:end], v[start:end]))
            torch.testing.assert_close(cache.cpu(), expected_cache, atol=0, rtol=0)
            ref = expected[start:end]
            print(
                f"{case} Q={end - start} KV={end} prefix={start} "
                f"max_abs_vs_fp32={(out - ref).abs().max():.7f} "
                f"max_abs_vs_full={(out - full[start:end]).abs().max():.7f}"
            )
            torch.testing.assert_close(out, ref, atol=atol, rtol=0)
            torch.testing.assert_close(out, full[start:end], atol=atol, rtol=0)
            if start and case == "weights":
                print(f"head 0 probabilities: {out[:, 0, :total].tolist()}")
                # Even after E is written into the cache, D cannot attend to it.
                if total == 5:
                    assert torch.count_nonzero(out[0, :, 4]) == 0


@pytest.mark.parametrize("case", ["weights", "random"])
@torch.inference_mode()
def test_sqrt_alibi_mixed_batch(config, case):
    # Logical sequences ABCD, EFGH, IJK. The first step caches ABC and EF.
    # The next step batches D (decode), GH (chunk) and IJK (new prefill).
    slopes = _get_step_alibi_slopes(HEADS)
    q = torch.zeros(11, HEADS, DIM, dtype=torch.bfloat16)
    k = torch.zeros(11, KV_HEADS, DIM, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    if case == "weights":
        # Distinct channels make cross-request and future-token leakage visible.
        v[:, :, :11] = torch.eye(11)[:, None, :]
    else:
        generator = torch.Generator().manual_seed(22225)
        for tensor in (q, k, v):
            tensor.normal_(generator=generator)

    pages = [2, 0, 1]
    warmup = BatchSpec(seq_lens=[3, 2], query_lens=[3, 2])
    mixed = BatchSpec(seq_lens=[4, 4, 3], query_lens=[1, 2, 3])
    with set_current_vllm_config(config):
        layer = _make_layer(config, slopes, 0, num_pages=3)
        inputs = [x.to("npu") for x in (q, k, v)]
        first = [torch.cat((x[:3], x[4:6])) for x in inputs]
        _run_batch(layer, config, *first, warmup, pages[:2], AscendAttentionState.PrefillNoCache)
        current = [torch.cat((x[3:4], x[6:])) for x in inputs]
        out, metadata = _run_batch(layer, config, *current, mixed, pages, AscendAttentionState.ChunkedPrefill)
        print(f"Q ends={metadata.actual_seq_lengths_q} KV lengths={metadata.seq_lens_list}")
        assert metadata.actual_seq_lengths_q == [1, 3, 6]
        assert metadata.seq_lens_list == mixed.seq_lens
        assert (metadata.num_decodes, metadata.num_prefills) == (1, 2)

        results = out.split(mixed.query_lens)
        offset = 0
        for i, (nq, nk, page) in enumerate(zip(mixed.query_lens, mixed.seq_lens, pages)):
            span = slice(offset, offset + nk)
            kv = torch.stack([k[span], v[span]])
            torch.testing.assert_close(layer.kv_cache[:, page, :nk].cpu(), kv, atol=0, rtol=0)
            ref = _reference(q[span], k[span], v[span], slopes)[-nq:]
            single = _make_layer(config, slopes, i + 1)
            full = _run_step(single, config, *(x[span] for x in inputs), 0, nk)[-nq:]
            actual = results[i]
            print(
                f"{case} request={i + 1} Q={nq} prefix={nk - nq} "
                f"max_abs_vs_fp32={(actual - ref).abs().max():.7f} "
                f"max_abs_vs_single={(actual - full).abs().max():.7f}"
            )
            if case == "weights":
                print(f"head 0 probabilities: {actual[:, 0, :11].tolist()}")
                assert torch.count_nonzero(actual[ref == 0]) == 0
            atol = 0.01 if case == "random" else 0.004
            torch.testing.assert_close(actual, ref, atol=atol, rtol=0)
            torch.testing.assert_close(actual, full, atol=atol, rtol=0)
            offset += nk


@pytest.mark.parametrize(
    "query_lens",
    [
        pytest.param((BLOCK, 1, 1, 1), id="decode"),
        pytest.param((BLOCK - 1, 3, 1), id="chunked_prefill"),
    ],
)
@pytest.mark.parametrize("case", ["weights", "random"])
@torch.inference_mode()
def test_sqrt_alibi_reordered_pages(config, case, query_lens):
    """Cross a page boundary during decode or within one chunk, then decode from the same cache."""
    total = sum(query_lens)
    slopes = _get_step_alibi_slopes(HEADS)
    q = torch.zeros(total, HEADS, DIM, dtype=torch.bfloat16)
    k = torch.zeros(total, KV_HEADS, DIM, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    if case == "weights":
        # Give each key from the last slot of the first page its own output channel.
        window = total - (BLOCK - 1)
        v[-window:, :, :window] = torch.eye(window)[:, None, :]
    else:
        generator = torch.Generator().manual_seed(22225)
        for tensor in (q, k, v):
            tensor.normal_(generator=generator)
    reference = _reference(q, k, v, slopes)
    inputs = [x.to("npu") for x in (q, k, v)]
    device = inputs[0].device
    outputs = []
    with set_current_vllm_config(config):
        for index, pages in enumerate(([0, 1], [2, 0], [5, 2])):
            layer = _make_layer(config, slopes, index, num_pages=max(pages) + 1)
            table = AscendBlockTables(
                block_sizes=[BLOCK],
                max_num_reqs=1,
                max_num_batched_tokens=max(query_lens),
                max_num_blocks_per_group=[len(pages)],
                device=device,
            )
            table.append_block_ids(0, (pages,), overwrite=True)
            table.apply_staged_writes()
            idx_mapping = torch.zeros(1, dtype=torch.int32, device=device)
            expected_cache = layer.kv_cache.cpu().flatten(1, 2)
            results = []
            start = 0
            for q_len in query_lens:
                end = start + q_len
                batch = BatchSpec(seq_lens=[end], query_lens=[q_len])
                common = create_common_attn_metadata(batch, BLOCK, device)
                common.attn_state = _single_request_state(start, q_len)
                common.positions = torch.arange(start, end, dtype=torch.int64, device=device)
                common.slot_mapping = table.compute_slot_mappings(
                    idx_mapping, common.query_start_loc, common.positions, q_len
                )[0]
                common.block_table_tensor = table.block_tables[0].gpu
                # Check independently before passing slots to the KV writer.
                expected_slots = [pages[p // BLOCK] * BLOCK + p % BLOCK for p in range(start, end)]
                assert common.slot_mapping.cpu().tolist() == expected_slots
                out, _ = _forward(layer, config, *(x[start:end] for x in inputs), common)
                results.append(out)
                # A single chunk can write the end of one page and the start of another.
                expected_cache[:, expected_slots] = torch.stack([k[start:end], v[start:end]])
                torch.testing.assert_close(layer.kv_cache.cpu().flatten(1, 2), expected_cache, atol=0, rtol=0)
                start = end
            output = torch.cat(results)
            if case == "weights":
                # Future keys in the same chunk have already been cached but must remain invisible.
                weights = output[-window:, :, :window].transpose(0, 1)
                assert torch.count_nonzero(weights.triu(diagonal=1)) == 0, "Attention leaked to future keys"
            torch.testing.assert_close(output, reference, atol=0.004 if case == "weights" else 0.01, rtol=0.01)
            outputs.append(output)
    for output in outputs[1:]:
        torch.testing.assert_close(output, outputs[0], atol=0, rtol=0)


@torch.inference_mode()
def test_sqrt_alibi_decode_ignores_unused_slots(config):
    """The last query sees all valid keys, including itself, but no unused slots."""
    used_last_page = 3
    length = BLOCK + used_last_page
    capacity = 2 * BLOCK
    poison = 1024.0
    real_fia = torch_npu.npu_fused_infer_attention_score
    with set_current_vllm_config(config):
        layer = _make_layer(config, _get_step_alibi_slopes(HEADS), 0, num_pages=3)
        cache = layer.kv_cache
        # Page order [2, 0]. Seed the first 130 tokens, then write token 130
        # through the backend. Valid K=0, V=1 makes the expected output one.
        cache.zero_()
        cache[1, 2].fill_(1)
        cache[1, 0, : used_last_page - 1].fill_(1)
        query = cache.new_ones(1, HEADS, DIM)
        key = cache.new_zeros(1, KV_HEADS, DIM)
        value = torch.ones_like(key)
        batch = BatchSpec(seq_lens=[length], query_lens=[1])
        common = create_common_attn_metadata(batch, BLOCK, query.device)
        common.attn_state = AscendAttentionState.DecodeOnly
        common.positions.fill_(length - 1)
        common.block_table_tensor = torch.tensor([[2, 0]], dtype=torch.int32, device=query.device)
        common.slot_mapping.fill_(used_last_page - 1)
        clean, _ = _forward(layer, config, query, key, value, common)
        torch.testing.assert_close(clean, torch.ones_like(clean), atol=0.004, rtol=0)

        # Large positive QK scores would make the unused V dominate the softmax.
        cache[:, 0, used_last_page:].fill_(poison)
        with patch.object(torch_npu, "npu_fused_infer_attention_score", wraps=real_fia) as fia:
            actual, _ = _forward(layer, config, query, key, value, common)
        fia.assert_called_once()
        args, kwargs = fia.call_args
        assert kwargs["atten_mask"] is None
        assert kwargs["actual_seq_lengths_kv"] == [length]
        shift = kwargs["pse_shift"]
        assert shift.shape == (1, HEADS, 1, capacity)
        assert torch.count_nonzero(shift[..., length:].cpu()) == 0
        torch.testing.assert_close(actual, clean, atol=0, rtol=0)
        print(f"KV={length} unused={capacity - length} clean={clean[0, 0, 0]:g} poisoned={actual[0, 0, 0]:g}")

        # Negative controls: replay the identical kernel inputs and shift,
        # changing only the declared KV length within the allocated pages.
        for reported in (length + 1, capacity):
            wrong, _ = real_fia(*args, **dict(kwargs, actual_seq_lengths_kv=[reported]))
            wrong = wrong.float().cpu()
            print(f"KV={reported} poisoned={wrong[0, 0, 0, 0]:g}")
            torch.testing.assert_close(wrong, torch.full_like(wrong, poison), atol=0, rtol=0.01)


@pytest.mark.parametrize("prefix_len", [0, 3], ids=["prefill", "paged"])
@pytest.mark.parametrize("tile_rows", [1, 3])
@torch.inference_mode()
def test_sqrt_alibi_query_tiles(config, prefix_len, tile_rows):
    """Splitting Q must preserve absolute positions and the causal boundary."""
    slopes = _get_step_alibi_slopes(HEADS)
    q_len = 7
    total = prefix_len + q_len
    q = torch.zeros(total, HEADS, DIM, dtype=torch.bfloat16)
    k = torch.zeros(total, KV_HEADS, DIM, dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    v[:, :, :total] = torch.eye(total)[:, None, :]
    ref = _reference(q, k, v, slopes)[prefix_len:]
    inputs = [x.to("npu") for x in (q, k, v)]
    width = BLOCK if prefix_len else total
    real_fia = torch_npu.npu_fused_infer_attention_score
    with set_current_vllm_config(config):
        full = _run_step(_make_layer(config, slopes, 0), config, *inputs, 0, total)[prefix_len:]
        layer = _make_layer(config, slopes, 1)
        if prefix_len:
            _run_step(layer, config, *inputs, 0, prefix_len)
        # Lower the budget only in this test to exercise both single-row
        # intermediate tiles and a single-row tail at the end of the sequence.
        with (
            patch("vllm_ascend.attention.alibi._MAX_PSE_ELEMENTS", HEADS * width * tile_rows),
            patch.object(torch_npu, "npu_fused_infer_attention_score", wraps=real_fia) as fia,
        ):
            tiled = _run_step(layer, config, *inputs, prefix_len, total)

    calls = fia.call_args_list
    rows = [call.args[0].size(2) for call in calls]
    assert rows == [min(tile_rows, q_len - start) for start in range(0, q_len, tile_rows)]
    assert all(call.kwargs["atten_mask"] is not None for call in calls[:-1])
    assert calls[-1].kwargs["atten_mask"] is None
    assert torch.count_nonzero(tiled[ref == 0]) == 0
    print(
        f"prefix={prefix_len} tiles={rows} max_abs_vs_full={(tiled - full).abs().max():.7f} "
        f"max_abs_vs_fp32={(tiled - ref).abs().max():.7f}"
    )
    torch.testing.assert_close(tiled, ref, atol=0.004, rtol=0)
    torch.testing.assert_close(tiled, full, atol=0.004, rtol=0)
