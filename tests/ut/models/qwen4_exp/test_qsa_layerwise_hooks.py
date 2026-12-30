# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from dataclasses import make_dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import mtp, qsa


def test_mtp_binds_live_rows_only_on_a_supported_producer(monkeypatch):
    monkeypatch.setattr(mtp, "get_pp_group", lambda: SimpleNamespace(is_last_rank=True))
    attn = qsa.AscendQwen4ExpQSAAttention.__new__(qsa.AscendQwen4ExpQSAAttention)
    torch.nn.Module.__init__(attn)
    attn.is_mtp_qsa = True
    attn.hisparse_cache = None
    parallel = SimpleNamespace(
        tensor_parallel_size=1, data_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1
    )
    attn.vllm_config = SimpleNamespace(parallel_config=parallel, attention_config=SimpleNamespace(hisparse_config=None))
    rows = torch.arange(3)

    def bind(role, layer_type="indexed_attention", sp=False):
        attn.vllm_config.kv_transfer_config = SimpleNamespace(kv_role=role) if role else None
        layer = SimpleNamespace(self_attn=attn, layer_type=layer_type, ple=None, use_sequence_parallel=sp)
        model = SimpleNamespace(num_mtp_layers=1, use_hc_sequence_parallel=sp, layers=[layer], _prefill_rows=None)
        mtp.AscendQwen4ExpMultiTokenPredictor.set_prefill_rows(model, rows)
        return model._prefill_rows

    for layer_type in ("indexed_attention", "qwen_sparse_attention"):
        assert bind("kv_producer", layer_type) is rows
    with monkeypatch.context() as patch:
        patch.setattr(parallel, "tensor_parallel_size", 2)
        assert bind("kv_producer", sp=True) is rows
        assert bind("kv_consumer", sp=True) is None
    for role in (None, "kv_consumer", "kv_both"):
        assert bind(role) is None
    for attr in vars(parallel):
        with monkeypatch.context() as patch:
            patch.setattr(parallel, attr, 4 if attr == "tensor_parallel_size" else 2)
            expected = rows if attr == "prefill_context_parallel_size" else None
            assert bind("kv_producer") is expected, attr


def test_mtp_prefill_uses_live_rows_only_outside_graphs(monkeypatch):
    main = SimpleNamespace(num_actual_tokens=7, block_table=torch.zeros(2, 1), mtp_prefill_reqs=2)
    ctx = SimpleNamespace(attn_metadata={"main": main}, cudagraph_runtime_mode=qsa.CUDAGraphMode.NONE)
    owner = SimpleNamespace(layer_name="main", indexer=SimpleNamespace(skip_topk=False))
    monkeypatch.setattr(qsa, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(qsa, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    select = qsa.AscendQwen4ExpQSAAttention.mtp_prefill_rows
    rows = torch.tensor([2, 6, -999], dtype=torch.int32)
    selected, valid = select(owner, rows, 7)
    assert selected.tolist() == [2, 6] and valid == 2
    rows[0] = 1
    selected, valid = select(owner, rows, 7)
    assert selected.tolist() == [1, 6] and valid == 2
    assert select(owner, rows[:1], 7) is None
    assert select(owner, rows, 8) is None
    owner.indexer.skip_topk = True
    assert select(owner, rows, 7) is None
    owner.indexer.skip_topk = False
    ctx.cudagraph_runtime_mode = qsa.CUDAGraphMode.FULL
    assert select(owner, rows, 7) is None
    ctx.cudagraph_runtime_mode = qsa.CUDAGraphMode.NONE
    del main.mtp_prefill_reqs
    assert select(owner, rows, 7) is None
    del ctx.attn_metadata["main"]
    assert select(owner, rows, 7) is None


def test_mtp_prefill_writes_full_cache_and_selects_request_tails(monkeypatch):
    def metadata(**fields):
        # Match dataclasses.replace(): per-batch plans are not copied into the tail view.
        return make_dataclass("Metadata", list(fields))(**fields)

    rows = torch.tensor([1, 4])
    x = torch.arange(1, 6, dtype=torch.float32).view(5, 1)
    positions = torch.tensor([6, 7, 40, 41, 42])
    slots = torch.arange(4, -1, -1)
    main = metadata(num_actual_tokens=5, max_query_len=3, slot_mapping=slots, block_table=torch.tensor([[10], [20]]))
    main.qsa_request_plan = object()
    side = metadata(
        num_actual_tokens=5,
        num_prefills=2,
        num_prefill_tokens=5,
        num_decodes=0,
        num_decode_tokens=0,
        max_query_len=3,
        decode_query_len=0,
        block_table=torch.tensor([[11], [21]]),
        token_to_req=torch.tensor([0, 0, 1, 1, 1]),
        logical_positions=positions,
        visible_blocks=positions // 4,
        query_start_loc=torch.tensor([0, 2, 5]),
        seq_lens=torch.tensor([8, 43]),
    )
    side.qsa_c8_qli_inputs = object()
    ctx = SimpleNamespace(attn_metadata={"main": main, "raw": side, "compressed": side})
    monkeypatch.setattr(qsa, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda name: None)
    saved = []
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda name, cache: saved.append(torch.cat(cache, 1)))

    def select(query, meta, out):
        assert meta.query_start_loc.tolist() == [0, 1, 2]
        assert meta.token_to_req.tolist() == [0, 1]
        assert meta.logical_positions.tolist() == [7, 42]
        assert meta.visible_blocks.tolist() == [1, 10]
        assert not hasattr(meta, "qsa_c8_qli_inputs")
        return out.copy_(query.int())

    def update(layer, k, v, cache, mapping):
        cache[0][mapping], cache[1][mapping] = k, v

    def attend(layer, query, cache, meta, output, **kwargs):
        assert not hasattr(meta, "qsa_request_plan")
        assert meta.num_actual_tokens == 2 and meta.max_query_len == 1
        assert meta.block_table.tolist() == [[10], [20]]
        assert kwargs["seq_lens"].tolist() == [8, 43]
        output.copy_(query)

    indexer = Mock(output_width=1, _select=select)
    indexer.raw_key_cache.prefix = "raw"
    indexer.compressed_key_cache.prefix = "compressed"
    indexer.project_qk.return_value = (x, x)
    owner = SimpleNamespace(
        layer_name="main",
        hisparse_cache=None,
        kv_cache=(torch.zeros_like(x), torch.zeros_like(x)),
        topk_indices_buffer=torch.full((5, 1), -999, dtype=torch.int32),
        impl=SimpleNamespace(do_kv_cache_update=update, forward=attend),
        indexer=indexer,
    )
    output = torch.empty_like(x[rows])
    qsa.AscendQwen4ExpQSAAttention._run_qsa(owner, x, positions, x, x, -x, output, select_rows=rows)
    indexer._update_and_compress.assert_called_once_with(x, positions, side, side)
    (cache,) = saved
    torch.testing.assert_close(cache[slots], torch.cat((x, -x), 1))
    torch.testing.assert_close(output, x[rows])
    torch.testing.assert_close(owner.topk_indices_buffer[rows], x[rows].int())
    assert side.query_start_loc.tolist() == [0, 2, 5] and main.num_actual_tokens == 5


@pytest.mark.parametrize("rank", [None, 0, 1])
def test_mtp_prefill_selects_residual_and_injection_before_moe(monkeypatch, rank):
    x = torch.arange(10, dtype=torch.float32).reshape(5, 2)
    rows = torch.tensor([0, 2, 4])
    tails = x[rows]
    sp = rank is not None

    def shard(t):
        if not sp:
            return t
        padded = torch.nn.functional.pad(t, (0, 0, 0, len(t) % 2))
        return padded.chunk(2)[rank]

    if sp:
        # Each TP rank contributes half the attention output. The final gather
        # includes one padded row for this odd number of requests.
        packed = torch.cat((4 * tails + 11, tails[:, :1] + 1), dim=-1)
        gathered = iter((x, x + 1, packed))

        def gather(local):
            full = next(gathered)
            valid = min(len(local), len(full) - rank * len(local))
            torch.testing.assert_close(local[:valid], shard(full)[:valid])
            return torch.nn.functional.pad(full, (0, 0, 0, len(full) % 2))

        monkeypatch.setattr(mtp, "sp_shard", shard)
        monkeypatch.setattr(mtp, "sp_reduce_scatter", lambda t: shard(t * 2))
        monkeypatch.setattr(mtp, "sp_all_gather", gather)

    layer = SimpleNamespace(
        attn_hyper_connection=SimpleNamespace(mix=lambda h: (h, h, h + 1)),
        self_attn=SimpleNamespace(forward_mtp_prefill=lambda pos, h, r: h[r] / 2 if sp else h[r]),
        mlp_hyper_connection=SimpleNamespace(combine_and_mix=lambda h, a, i: (h, h + a + i, i)),
        mlp=Mock(side_effect=lambda inputs, **kwargs: inputs + 10),
    )
    model = SimpleNamespace(
        layers=[layer],
        hidden_size=1,
        use_hc_sequence_parallel=sp,
        hyper_connection_mixer=SimpleNamespace(combine_and_mix=lambda h, b, i: (h + b, i[:, :1], None)),
    )
    sample, multi = mtp.AscendQwen4ExpMultiTokenPredictor._forward_prefill_rows(
        model, x, torch.arange(5), rows, rows.shape[0]
    )
    assert layer.mlp.call_args.kwargs.get("already_sequence_parallel", False) is sp
    torch.testing.assert_close(layer.mlp.call_args.args[0], shard(3 * tails + 1))
    torch.testing.assert_close(sample[rows], x[rows, :1] + 1)
    torch.testing.assert_close(multi[rows], 4 * x[rows] + 11)
    assert not sample[[1, 3]].any() and not multi[[1, 3]].any()


@pytest.mark.parametrize("fused", [False, True])
def test_step_lengths_optional_kernel_preserves_persistent_buffers(monkeypatch, fused):
    import sys
    from types import ModuleType

    ops = ModuleType("vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton")
    monkeypatch.setitem(sys.modules, ops.__name__, ops)

    calls = []

    def prepare(lengths, starts, compressed, residual, cumulative, requests, rows, ratio):
        calls.append("fused")
        compressed[:requests].copy_(lengths // ratio)
        residual[:requests].copy_(lengths % ratio)
        cumulative[: requests + 1].copy_(starts.clamp(max=rows))

    if fused:
        monkeypatch.setattr(ops, "prepare_qsa_lengths", prepare, raising=False)
    else:
        monkeypatch.delattr(ops, "prepare_qsa_lengths", raising=False)

    # Dispatch checks device.type, while torch.empty/full use the string for allocation.
    class _NpuDevice(str):
        type = "npu"

    class _NpuLengths(torch.Tensor):
        @property
        def device(self):
            return _NpuDevice("cpu")

    layer = SimpleNamespace(
        indexer=SimpleNamespace(
            compressed_key_cache=SimpleNamespace(prefix="compressed"),
            index_n_heads=2,
            index_head_dim=128,
            compress_ratio=4,
        )
    )
    builder = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={"main": layer}),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=4),
        )
    )
    compressed = SimpleNamespace(
        seq_lens=torch.tensor([0, 5, 11], dtype=torch.int32).as_subclass(_NpuLengths),
        query_start_loc=torch.tensor([0, 1, 3, 8], dtype=torch.int32),
    )
    metadata = {"main": SimpleNamespace(), "compressed": compressed}
    method = qsa.AscendQSAMetadataBuilder.prepare_step_metadata
    method(builder, metadata, ["main"], 5, set())
    pointer = compressed.qsa_compressed_lengths.data_ptr()
    torch.testing.assert_close(compressed.qsa_compressed_lengths[:3], torch.tensor([0, 1, 2], dtype=torch.int32))
    torch.testing.assert_close(compressed.qsa_residual_lengths[:3], torch.tensor([0, 1, 3], dtype=torch.int32))
    torch.testing.assert_close(compressed.qsa_cu_seqlens_q[:4], torch.tensor([0, 1, 3, 5], dtype=torch.int32))
    method(builder, metadata, ["main"], 5, set())
    assert compressed.qsa_compressed_lengths.data_ptr() == pointer
    assert calls == (["fused", "fused"] if fused else [])


def test_qsa_dispatch_only_clears_graph_padding(monkeypatch):
    seen = []

    def gbsa(*args, **kwargs):
        output = args[8]
        seen.append(output.clone())
        output.fill_(7)
        return output

    monkeypatch.setattr(qsa, "qsa_gbsa_attention", gbsa)
    impl = object.__new__(qsa.AscendQSAImpl)
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros(4, 8, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=4, compress_ratio=1),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=2,
        qsa_request_plan=None,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
    )
    output = torch.full((4, 1, 2), 3.0)

    result = impl._dispatch_qsa(
        layer,
        torch.zeros(4, 1, 2),
        (torch.zeros(1), torch.zeros(1)),
        metadata,
        output,
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4),
        torch.tensor([2], dtype=torch.int32),
    )

    torch.testing.assert_close(seen[0], torch.full_like(seen[0], 3.0))
    torch.testing.assert_close(result[:2], torch.full_like(result[:2], 7.0))
    torch.testing.assert_close(result[2:], torch.zeros_like(result[2:]))


def test_qsa_restores_before_updates_and_opens_prefetch_after_updates(monkeypatch):
    order = []
    main = SimpleNamespace(num_actual_tokens=2, slot_mapping=torch.arange(2))
    raw = SimpleNamespace(num_actual_tokens=2, token_to_req=None, logical_positions=None, seq_lens=None)
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"main": main, "raw": raw}))
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda name: order.append("load"))
    saved = []

    def save_cache(layer_name, cache):
        saved.append((layer_name, cache))
        order.append("save")

    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", save_cache)

    @contextmanager
    def window():
        order.append("gate_open")
        yield
        order.append("gate_close")

    monkeypatch.setattr(qsa, "attention_transfer_window", window)

    class Indexer:
        raw_key_cache = SimpleNamespace(prefix="raw")
        output_width = 4
        skip_topk = False

        def __call__(self, *args, **kwargs):
            order.append("indexer_update")
            selected = torch.zeros(2, self.output_width, dtype=torch.int32)
            return selected, None

    owner = SimpleNamespace(
        _can_fuse_main_kv_store=lambda *args: False,
        layer_name="main",
        hisparse_cache=None,
        kv_cache=(torch.zeros(1), torch.zeros(1)),
        indexer=Indexer(),
        topk_indices_buffer=torch.zeros(2, 4, dtype=torch.int32),
        impl=SimpleNamespace(
            do_kv_cache_update=lambda *args: order.append("main_kv_update"),
            forward_qsa=lambda *args, **kwargs: order.append("attention"),
            forward=lambda *args, **kwargs: order.append("attention"),
        ),
    )
    value = torch.zeros(2, 4)
    qsa.AscendQwen4ExpQSAAttention._run_qsa(owner, value, torch.arange(2), value, value, value, value)
    assert order == ["load", "indexer_update", "main_kv_update", "gate_open", "attention", "gate_close", "save"]
    assert saved[0][0] == "main"
    assert isinstance(saved[0][1], list)
    assert all(actual is expected for actual, expected in zip(saved[0][1], owner.kv_cache, strict=True))


def test_unsupported_compression_ratio_preserves_normalize_and_store_order(monkeypatch):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    layer.compress_ratio = 8
    layer._fused_norm_rope_eligible = lambda *args: len(args) == 2
    raw_cache = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16)
    compressed_cache = torch.zeros(1, 4, 1, 128, dtype=torch.bfloat16)
    layer.raw_key_cache = SimpleNamespace(key_cache=raw_cache, rope_position_cache=None)
    layer.compressed_key_cache = SimpleNamespace(kv_cache=compressed_cache)
    layer.k_layernorm = SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.rotary_emb = SimpleNamespace(_match_cos_sin_cache_dtype=lambda _: torch.zeros(129, 64, dtype=torch.bfloat16))
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        logical_positions=torch.arange(4),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        token_to_req=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4]),
        slot_mapping=torch.tensor([-1, -1, -1, 0]),
    )
    seen = []

    def compress(*args, **kwargs):
        assert args[8] == 8
        assert not kwargs
        seen.append("compress")
        return torch.zeros(1, 1, 128), torch.zeros(1, 1, 3)

    monkeypatch.setattr(qsa, "_compress_qsa_groups", compress)
    monkeypatch.setattr(
        qsa,
        "_store_qsa_cache_rows",
        lambda cache, *args: seen.append("compressed-store" if cache is compressed_cache else "raw-store"),
    )

    def normalize(pooled, positions):
        seen.append("normalize")
        return pooled

    layer.normalize_compressed_keys = normalize
    layer._update_and_compress(torch.zeros(4, 1, 128, dtype=torch.bfloat16), torch.arange(4), metadata, metadata)
    assert seen == ["compress", "normalize", "compressed-store", "raw-store"]


def test_qsa_empty_batch_clears_all_output():
    impl = object.__new__(qsa.AscendQSAImpl)
    output = torch.full((4, 1, 2), float("nan"))
    metadata = SimpleNamespace(num_actual_tokens=0, qsa_request_plan=None)
    result = impl._dispatch_qsa(None, None, None, metadata, output, None, None, None)
    torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=0)


def test_qsa_unknown_plan_retains_zero_for_unwritten_rows(monkeypatch):
    def dispatch(*args):
        output = args[8]
        output[0].fill_(7)
        return output

    monkeypatch.setattr(qsa, "dispatch_qsa_attention", dispatch)
    impl = object.__new__(qsa.AscendQSAImpl)
    output = torch.full((4, 1, 2), float("nan"))
    layer = SimpleNamespace(
        topk_indices_buffer=torch.zeros(4, 8, dtype=torch.int32),
        indexer=SimpleNamespace(token_topk=4, compress_ratio=1),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=2, qsa_request_plan=SimpleNamespace(), block_table=torch.zeros(1, 1, dtype=torch.int32)
    )
    result = impl._dispatch_qsa(
        layer,
        torch.zeros_like(output),
        (torch.zeros(1), torch.zeros(1)),
        metadata,
        output,
        torch.zeros(4, dtype=torch.int32),
        torch.arange(4),
        torch.tensor([2], dtype=torch.int32),
    )
    torch.testing.assert_close(result[0], torch.full_like(result[0], 7), rtol=0, atol=0)
    torch.testing.assert_close(result[1:], torch.zeros_like(result[1:]), rtol=0, atol=0)


@pytest.mark.parametrize("heads", [1, 2])
def test_main_store_flattens_dense_local_heads_without_copy(monkeypatch, heads):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    payload = torch.zeros(5, 2, heads, 8, dtype=torch.bfloat16)
    key, value = payload[:, 0], payload[:, 1]
    cache = torch.zeros(2, 8, 1, heads * 8, dtype=torch.bfloat16)
    eligible = qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store
    assert eligible(key, value, cache, 5, False)
    assert key.flatten(1).untyped_storage().data_ptr() == key.untyped_storage().data_ptr()
    assert not eligible(key, value, cache, 5, True)
    if heads > 1:
        assert not eligible(key, value, cache[..., :8], 5, False)


def test_main_store_rejects_non_dense_head_storage(monkeypatch):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    key = torch.zeros(5, 2, 16, dtype=torch.bfloat16)[..., ::2]
    cache = torch.zeros(2, 8, 1, 16, dtype=torch.bfloat16)
    assert not qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store(key, key, cache, 5, False)


@pytest.mark.parametrize("position_dims", [1, 2])
def test_canonical_text_positions_keep_compressed_cache_fused(monkeypatch, position_dims):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    layer.compress_ratio = 4
    layer._fused_norm_rope_eligible = lambda *args: True
    raw = torch.zeros(2, 8, 1, 128, dtype=torch.bfloat16)
    rope = torch.zeros(2, 8, 1, 3, dtype=torch.int64)
    layer.raw_key_cache = SimpleNamespace(key_cache=raw, rope_position_cache=rope)
    compressed = torch.zeros(2, 8, 1, 128, dtype=torch.bfloat16)
    layer.compressed_key_cache = SimpleNamespace(kv_cache=compressed)
    layer.k_layernorm = SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.rotary_emb = SimpleNamespace(_match_cos_sin_cache_dtype=lambda _: torch.zeros(32, 64))
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        logical_positions=torch.arange(4),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        token_to_req=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4]),
        slot_mapping=torch.tensor([-1, -1, -1, 0]),
    )
    calls = []

    def fused(*args, **kwargs):
        assert args[12] is compressed
        calls.append("compress")
        return True

    monkeypatch.setattr(qsa, "try_qsa_compress_groups_norm_rope_store", fused)
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(qsa, "qsa_store_key_position_rows_fused", lambda *args: calls.extend(("store", "store")))
    monkeypatch.setattr(qsa, "_store_qsa_cache_rows", lambda *args: calls.append("store"))
    layer.normalize_compressed_keys = lambda *args: pytest.fail("Supported text compression decomposed")
    positions = torch.arange(4)
    if position_dims == 2:
        positions = positions.repeat(3, 1)
    layer._update_and_compress(torch.zeros(4, 1, 128, dtype=torch.bfloat16), positions, metadata, metadata)
    assert calls == ["compress", "store", "store"]


@pytest.mark.parametrize("heads", [1, 2])
def test_joint_store_view_preserves_descriptor_storage_and_strides(monkeypatch, heads):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    # Multiple owners share each descriptor block; keep the noncompact block
    # stride and nonzero value-cache offset when flattening the head dimension.
    storage = torch.zeros(3, 2, 128, heads, 16, dtype=torch.bfloat16)
    key_cache, value_cache = storage[:, 0], storage[:, 1]
    key_view = qsa._qsa_cache_store_view(key_cache)
    value_view = qsa._qsa_cache_store_view(value_cache)
    for original, view in [(key_cache, key_view), (value_cache, value_view)]:
        assert view.shape == (3, 128, 1, heads * 16)
        assert view.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
        assert view.storage_offset() == original.storage_offset()
        assert view.stride(0) == original.stride(0)
        assert view.stride(1) == original.stride(1)
    rows = torch.zeros(4, heads, 16, dtype=torch.bfloat16)
    assert qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store(rows, rows, key_view, 4, False)


def test_joint_store_view_leaves_non_dense_heads_on_fallback():
    cache = torch.zeros(3, 2, 128, 16).transpose(1, 2)
    assert cache.shape == (3, 128, 2, 16)
    assert qsa._qsa_cache_store_view(cache) is cache


@pytest.mark.parametrize("heads", [1, 2])
def test_joint_store_view_leaves_hnd_on_fallback(monkeypatch, heads):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    storage = torch.zeros(3, 2, heads, 128, 16, dtype=torch.bfloat16)
    key_cache, value_cache = storage[:, 0], storage[:, 1]
    assert qsa._qsa_cache_store_view(key_cache) is key_cache
    assert qsa._qsa_cache_store_view(value_cache) is value_cache
    rows = torch.zeros(4, heads, 16, dtype=torch.bfloat16)
    assert not qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store(rows, rows, key_cache, 4, False)


def test_idle_pcp_rank_writes_gathered_global_kv(monkeypatch):
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(qsa, "_allow_qsa_source_row_map", lambda _: False)
    slots = torch.tensor([3, 7])
    context = SimpleNamespace(local_num_tokens=0, hidden_restore_idx=torch.arange(2))
    main = SimpleNamespace(num_actual_tokens=0, slot_mapping=slots)
    raw = SimpleNamespace(
        num_actual_tokens=0,
        pcp_context=context,
        token_to_req=torch.empty(0, dtype=torch.int32),
        logical_positions=torch.empty(0, dtype=torch.int64),
        seq_lens=torch.tensor([2]),
    )
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"main": main, "raw": raw}))
    gathered = torch.arange(8, dtype=torch.float32).view(2, 2, 1, 2) + 1
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: object())
    monkeypatch.setattr(qsa, "all_gather_async", lambda *_a, **_kw: (gathered, None))
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda _: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)
    caches = (torch.zeros(1, 128, 1, 2), torch.zeros(1, 128, 1, 2))

    def store(cache, mapping, rows):
        cache[0, mapping] = rows

    monkeypatch.setattr(qsa, "qsa_store_cache_rows_fused", store)
    indexer = Mock(return_value=(torch.empty(0, 4, dtype=torch.int32), None))
    indexer.raw_key_cache = SimpleNamespace(prefix="raw")
    indexer.output_width, indexer.skip_topk = 4, False
    owner = SimpleNamespace(
        layer_name="main",
        hisparse_cache=None,
        indexer=indexer,
        kv_cache=caches,
        topk_indices_buffer=torch.empty(0, 4, dtype=torch.int32),
        _can_fuse_main_kv_store=qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store,
        impl=qsa.AscendQSAImpl(1, 2, 1, 1, "auto"),
    )
    empty = torch.empty(0, 1, 2)
    qsa.AscendQwen4ExpQSAAttention._run_qsa(owner, empty, torch.empty(0), empty, empty, empty, empty)
    for i, cache in enumerate(caches):
        torch.testing.assert_close(cache[0, slots], gathered[:, i])
        assert torch.count_nonzero(cache) == 4
    assert indexer.call_args.kwargs["main_key"] is None


def test_qsa_store_kv_rows_remaps_source_rows_beyond_update_count(monkeypatch):
    def fake_kernel(
        key_cache,
        value_cache,
        slots,
        key_rows,
        value_rows,
        source_map,
        *_strides,
        PAGE_SIZE,
        KEY_WIDTH,
        POSITION_WIDTH,
        BLOCK_D,
        USE_SOURCE_ROW_MAP,
        POSITION_OFFSET,
        num_warps,
    ):
        num_rows, num_source_rows, _num_blocks = _strides[-3:]
        assert (PAGE_SIZE, KEY_WIDTH, POSITION_WIDTH, POSITION_OFFSET) == (128, 4, 4, 0)
        assert key_rows.shape[0] == value_rows.shape[0] == num_source_rows
        for row in range(num_rows):
            src = int(source_map[row]) if USE_SOURCE_ROW_MAP else row
            assert 0 <= src < num_source_rows
            slot = int(slots[row])
            key_cache[slot // PAGE_SIZE, slot % PAGE_SIZE, 0] = key_rows[src]
            value_cache[slot // PAGE_SIZE, slot % PAGE_SIZE, 0] = value_rows[src]

    monkeypatch.setattr(qsa._qsa_kernels, "_store_qsa_key_position_rows_kernel", {(3,): fake_kernel})
    key_cache = torch.zeros(1, 128, 1, 4, dtype=torch.bfloat16)
    value_cache = torch.zeros_like(key_cache)
    slots = torch.tensor([3, 7, 11], dtype=torch.int64)
    keys = torch.arange(16, dtype=torch.bfloat16).view(4, 1, 4) + 1
    values = keys + 100
    source_row_map = torch.tensor([3, 0, 2], dtype=torch.int64)

    qsa._qsa_kernels.qsa_store_kv_rows(key_cache, value_cache, slots, keys, values, source_row_map=source_row_map)

    torch.testing.assert_close(key_cache[0, slots, 0], keys[source_row_map, 0])
    torch.testing.assert_close(value_cache[0, slots, 0], values[source_row_map, 0])


@pytest.mark.parametrize("kv_format", [qsa.QSAKVCacheFormat.BF16, qsa.QSAKVCacheFormat.INT8_C8])
def test_pcp_union_prefill_bypasses_packed_topk_buffer(monkeypatch, kv_format):
    is_bf16 = kv_format is qsa.QSAKVCacheFormat.BF16
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: True)
    monkeypatch.setattr(qsa, "_allow_qsa_source_row_map", lambda _: True)
    slots = torch.tensor([1, 5, 9], dtype=torch.int64)
    restore = torch.tensor([2, 0, 3], dtype=torch.int64)
    context = SimpleNamespace(local_num_tokens=2, hidden_restore_idx=restore)
    plan = qsa.build_qsa_request_plan(torch.tensor([0, 2]), 2, torch.tensor([True]))
    main = SimpleNamespace(num_actual_tokens=2, slot_mapping=slots, qsa_request_plan=plan)
    raw = SimpleNamespace(
        num_actual_tokens=2,
        pcp_context=context,
        token_to_req=torch.zeros(2, dtype=torch.int32),
        logical_positions=torch.arange(2),
        seq_lens=torch.tensor([4]),
    )
    monkeypatch.setattr(qsa, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"main": main, "raw": raw}))
    gathered = torch.arange(16, dtype=torch.bfloat16).view(4, 2, 1, 2) + 1
    monkeypatch.setattr(qsa, "get_pcp_group", lambda: object())
    monkeypatch.setattr(qsa, "all_gather_async", lambda *_a, **_kw: (gathered, None))
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda _: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)

    blocks = torch.full((2, 8), 4, dtype=torch.int32)
    indexer = Mock(return_value=(blocks, None))
    indexer.raw_key_cache = SimpleNamespace(prefix="raw")
    indexer.token_topk, indexer.compress_ratio, indexer.output_width, indexer.skip_topk = 32, 4, 11, False
    dtype = torch.bfloat16 if is_bf16 else torch.int8
    cache = torch.zeros(1, 128, 1, 2, dtype=dtype)
    caches = (cache, cache.clone()) if is_bf16 else (cache, cache.clone(), torch.ones(1, 1, 128, 1))
    impl = SimpleNamespace(do_kv_cache_update=Mock(), forward=Mock())
    owner = SimpleNamespace(
        layer_name="main",
        qsa_kv_format=kv_format,
        is_mtp_qsa=False,
        hisparse_cache=None,
        indexer=indexer,
        kv_cache=caches,
        topk_indices_buffer=torch.full((2, 11), 99, dtype=torch.int32),
        _can_fuse_main_kv_store=qsa.AscendQwen4ExpQSAAttention._can_fuse_main_kv_store,
        impl=impl,
    )
    sample = torch.ones(2, 1, 2, dtype=torch.bfloat16)
    qsa.AscendQwen4ExpQSAAttention._run_qsa(owner, sample, torch.arange(2), sample, sample, sample, sample.clone())

    kwargs = indexer.call_args.kwargs
    assert kwargs["union_only"] is True
    assert impl.forward.call_args.kwargs["union_blocks"] is blocks
    assert (owner.topk_indices_buffer == 99).all()
    if is_bf16:
        assert torch.equal(kwargs["main_source_row_map"], restore)
        assert kwargs["main_key"].shape == (4, 2)
        impl.do_kv_cache_update.assert_not_called()
    else:
        assert kwargs["main_key"] is None
        impl.do_kv_cache_update.assert_called_once()
        torch.testing.assert_close(impl.do_kv_cache_update.call_args.args[1], gathered[restore, 0])


@pytest.mark.parametrize("pcp_rank", [0, 1])
def test_pcp_mtp_prefill_prunes_to_local_request_tails_or_dummy_row(monkeypatch, pcp_rank):
    import numpy as np

    from vllm_ascend.worker.v2.pcp_manager import AscendPCPAttentionContext

    def metadata(**fields):
        return make_dataclass("Metadata", list(fields))(**fields)

    monkeypatch.setattr(qsa, "get_pcp_group", lambda: SimpleNamespace(world_size=2, rank_in_group=pcp_rank))
    segments_by_rank = [
        [
            SimpleNamespace(
                global_batch_req_idx=0, global_batch_slice=slice(0, 2), rank_local_batch_slice=slice(0, 2), num_tokens=2
            ),
            SimpleNamespace(
                global_batch_req_idx=0, global_batch_slice=slice(6, 8), rank_local_batch_slice=slice(2, 4), num_tokens=2
            ),
        ],
        [
            SimpleNamespace(
                global_batch_req_idx=0, global_batch_slice=slice(2, 6), rank_local_batch_slice=slice(0, 4), num_tokens=4
            ),
        ],
    ]
    context = AscendPCPAttentionContext(
        global_batch=SimpleNamespace(
            num_reqs=1,
            num_tokens=8,
            is_prefilling_np=np.array([True]),
            query_start_loc_np=np.array([0, 8], dtype=np.int32),
        ),
        global_block_tables=(),
        global_slot_mappings=torch.arange(8).unsqueeze(0),
        hidden_restore_idx=torch.arange(8, dtype=torch.int64),
        local_num_tokens=4,
        segments_by_rank=segments_by_rank,
    )
    pcp_rows = qsa._build_pcp_mtp_prefill_rows(context)
    assert pcp_rows == ((3,) if pcp_rank == 0 else (), 4)

    slots = torch.arange(8)
    if pcp_rank == 0:
        main_tbl, side_tbl = torch.tensor([[10], [11]]), torch.tensor([[20], [21]])
        tok_to_req = torch.tensor([0, 0, 1, 1])
        pos = torch.tensor([0, 1, 6, 7])
        lens = torch.tensor([2, 8])
        q_starts = torch.tensor([0, 2, 4])
    else:
        main_tbl, side_tbl = torch.tensor([[12]]), torch.tensor([[22]])
        tok_to_req = torch.zeros(4, dtype=torch.int32)
        pos = torch.tensor([2, 3, 4, 5])
        lens = torch.tensor([6])
        q_starts = torch.tensor([0, 4])
    main = metadata(num_actual_tokens=4, max_query_len=4, slot_mapping=slots, block_table=main_tbl)
    main.mtp_pcp_prefill_rows = pcp_rows
    side = metadata(
        num_actual_tokens=4,
        num_prefills=len(lens),
        num_prefill_tokens=4,
        num_decodes=0,
        num_decode_tokens=0,
        max_query_len=4,
        decode_query_len=0,
        block_table=side_tbl,
        token_to_req=tok_to_req,
        logical_positions=pos,
        visible_blocks=pos // 4,
        query_start_loc=q_starts,
        seq_lens=lens,
    )
    side.pcp_context = context
    ctx = SimpleNamespace(
        attn_metadata={"main": main, "raw": side, "compressed": side},
        cudagraph_runtime_mode=qsa.CUDAGraphMode.NONE,
    )
    monkeypatch.setattr(qsa, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(qsa, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(qsa, "wait_for_kv_layer_from_connector", lambda _: None)
    monkeypatch.setattr(qsa, "maybe_save_kv_layer_to_connector", lambda *_: None)
    gathered_kv = torch.arange(16, dtype=torch.float32).view(8, 2, 1, 1) + 1
    monkeypatch.setattr(qsa, "all_gather_async", lambda *_a, **_kw: (gathered_kv, None))

    def select(query, meta, out):
        assert meta.num_actual_tokens == 1
        assert meta.query_start_loc.tolist() == [0, 1]
        assert meta.token_to_req.tolist() == [0]
        assert meta.seq_lens.tolist() == ([8] if pcp_rank == 0 else [6])
        assert meta.block_table.tolist() == ([[21]] if pcp_rank == 0 else [[22]])
        return out.copy_(query.view(-1, 1).int())

    indexer = Mock(output_width=1, skip_topk=False, _select=select)
    indexer.raw_key_cache.prefix, indexer.compressed_key_cache.prefix = "raw", "compressed"
    x = torch.arange(1, 5, dtype=torch.float32).view(4, 1)
    indexer.project_qk.return_value = (x, x)

    kv_written = []

    def attend(_layer, query, _cache, meta, output, **kwargs):
        assert meta.block_table.tolist() == ([[11]] if pcp_rank == 0 else [[12]])
        assert kwargs["seq_lens"].tolist() == ([8] if pcp_rank == 0 else [6])
        output.copy_(query)

    owner = SimpleNamespace(
        layer_name="main",
        hisparse_cache=None,
        kv_cache=(torch.zeros(8, 1), torch.zeros(8, 1)),
        topk_indices_buffer=torch.full((4, 1), -1, dtype=torch.int32),
        impl=SimpleNamespace(do_kv_cache_update=lambda _l, k, *_a, **_kw: kv_written.append(k), forward=attend),
        indexer=indexer,
    )
    exec_rows, valid_rows = qsa.AscendQwen4ExpQSAAttention.mtp_prefill_rows(owner, torch.tensor([7]), 4)
    assert (exec_rows.tolist(), valid_rows) == (([3], 1) if pcp_rank == 0 else ([0], 0))

    def forward_mtp_prefill(_pos, h, r):
        out = torch.empty_like(h[r]).unsqueeze(1)
        qsa.AscendQwen4ExpQSAAttention._run_qsa(
            owner, h, pos, h.unsqueeze(1), h.unsqueeze(1), h.unsqueeze(1), out, select_rows=r
        )
        return out.squeeze(1)

    mlp = Mock(side_effect=lambda inp, **_: inp + 10)
    mtp_layer = SimpleNamespace(
        attn_hyper_connection=SimpleNamespace(mix=lambda h: (h, h, None)),
        self_attn=SimpleNamespace(forward_mtp_prefill=forward_mtp_prefill),
        mlp_hyper_connection=SimpleNamespace(combine_and_mix=lambda h, a, _i: (h, h + a, None)),
        mlp=mlp,
    )
    predictor = SimpleNamespace(
        layers=[mtp_layer],
        hidden_size=1,
        use_hc_sequence_parallel=False,
        hyper_connection_mixer=SimpleNamespace(combine_and_mix=lambda h, b, _i: (h + b, b, None)),
    )
    sample, multi = mtp.AscendQwen4ExpMultiTokenPredictor._forward_prefill_rows(
        predictor, x, pos, exec_rows, valid_rows
    )

    assert len(kv_written) == 1 and kv_written[0].shape[0] == 8
    assert mlp.call_args.args[0].shape == (1, 1)
    if pcp_rank == 0:
        assert not sample[:3].any() and sample[3].item() == 18.0
        assert not multi[:3].any() and multi[3].item() == 22.0
    else:
        assert not sample.any() and not multi.any()


@pytest.mark.parametrize(
    ("position_dims", "cache_dtype", "pcp"),
    [
        (1, torch.bfloat16, False),
        (2, torch.bfloat16, False),
        (1, torch.int8, False),
        (2, torch.int8, False),
        (1, torch.int8, True),
    ],
)
def test_standalone_compression_retains_existing_fused_store(monkeypatch, position_dims, cache_dtype, pcp):
    layer = qsa.AscendQSAIndexer.__new__(qsa.AscendQSAIndexer)
    torch.nn.Module.__init__(layer)
    layer.compress_ratio, layer.index_head_dim = 4, 128
    raw = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16)
    rope = torch.zeros(1, 8, 1, 3, dtype=torch.int64)
    width = layer.index_head_dim + (qsa.INT8_C8_SCALE_BYTES if cache_dtype == torch.int8 else 0)
    compressed = torch.zeros(1, 128, 1, width, dtype=cache_dtype)
    layer.raw_key_cache = SimpleNamespace(key_cache=raw, rope_position_cache=rope)
    layer.compressed_key_cache = SimpleNamespace(kv_cache=compressed)
    layer.k_layernorm = SimpleNamespace(weight=torch.ones(128, dtype=torch.bfloat16), variance_epsilon=1e-6)
    layer.rotary_emb = SimpleNamespace(
        rotary_dim=64,
        is_neox_style=True,
        mrope_interleaved=True,
        mrope_section=[11, 11, 10],
        _match_cos_sin_cache_dtype=lambda _: torch.zeros(32, 64, dtype=torch.bfloat16),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=4,
        logical_positions=torch.arange(4),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        token_to_req=torch.zeros(4, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4]),
        slot_mapping=torch.tensor([-1, -1, -1, 0]),
    )
    events = []
    monkeypatch.setattr(qsa, "use_qsa_hotpath", lambda: pcp)
    monkeypatch.setattr(
        qsa,
        "try_qsa_compress_groups_norm_rope_store",
        lambda *_a, **_kw: pytest.fail("Optional cache kernel launched without the hardware capability"),
    )
    fused = Mock(side_effect=lambda *_a, **_kw: events.append("fused"))
    monkeypatch.setattr(qsa, "qsa_compress_groups_with_ratio_fused", fused)
    monkeypatch.setattr(qsa, "_store_qsa_cache_rows", lambda *_a, **_kw: events.append("ring"))
    layer.normalize_compressed_keys = Mock(side_effect=AssertionError("unnecessary decomposition"))
    if pcp:
        layer.skip_topk = False
        layer.raw_key_cache.rope_position_cache = None
        context = SimpleNamespace(local_num_tokens=2, hidden_restore_idx=torch.tensor([2, 0, 3, 1]))
        metadata = SimpleNamespace(pcp_context=context, write_metadata=metadata)
        monkeypatch.setattr(qsa, "get_pcp_group", lambda: object())
        monkeypatch.setattr(qsa, "all_gather_async", lambda x, *_a, **_kw: (torch.cat((x, x)), None))
    rows = 2 if pcp else 4
    positions = torch.arange(rows)
    if position_dims == 2:
        positions = positions.repeat(3, 1)
    layer._update_and_compress(torch.zeros(rows, 1, 128, dtype=torch.bfloat16), positions, metadata, metadata)
    if pcp:
        torch.testing.assert_close(fused.call_args.kwargs["source_row_map"], context.hidden_restore_idx)
    assert events == (["fused", "ring"] if pcp else ["fused", "ring", "ring"])
    assert fused.call_args.kwargs["compressed_cache"] is compressed
    layer.normalize_compressed_keys.assert_not_called()


@pytest.mark.parametrize("selection_width", [259, 131])
def test_step_metadata_prepares_new_union_contract_with_shared_lengths(monkeypatch, selection_width):
    import sys
    from types import ModuleType

    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_request_plan

    # The prepared-lengths op is optional: `prepare_step_metadata` keeps the
    # persistent buffers and the same integer semantics through its PyTorch
    # fallback when the module has no `prepare_qsa_lengths`, which is what the
    # without-device CI leg runs (the fused kernel needs Triton). Same stub
    # pattern as `test_step_lengths_optional_kernel_preserves_persistent_buffers`.
    ops = ModuleType("vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton")
    monkeypatch.setitem(sys.modules, ops.__name__, ops)

    layer = SimpleNamespace(
        indexer=SimpleNamespace(
            compressed_key_cache=SimpleNamespace(prefix="compressed"),
            index_n_heads=2,
            index_head_dim=128,
            compress_ratio=4,
            token_topk=1024,
        ),
        topk_indices_buffer=torch.empty(2, selection_width, dtype=torch.int32),
    )
    builder = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={"main": layer}),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=4),
        ),
        _prepare_request_layout=Mock(),
    )
    plan = build_qsa_request_plan(torch.tensor([0, 2]), 2, torch.tensor([True]))
    main = SimpleNamespace(qsa_request_plan=plan, block_table=torch.zeros(1, 2, dtype=torch.int32))
    compressed = SimpleNamespace(
        seq_lens=torch.tensor([9], dtype=torch.int32), query_start_loc=torch.tensor([0, 2], dtype=torch.int32)
    )
    prepared_ids: set[int] = set()
    qsa.AscendQSAMetadataBuilder.prepare_step_metadata(
        builder, {"main": main, "compressed": compressed}, ["main"], 2, prepared_ids
    )
    prepared = main.qsa_request_plan.prepared_union_batches[0]
    torch.testing.assert_close(prepared.sparse_counts, torch.full((1, 2), selection_width - 3, dtype=torch.int32))
    torch.testing.assert_close(prepared.cu_q, torch.tensor([0, 2], dtype=torch.int64))
    assert prepared.fixed_q_length == 2 and prepared.fixed_kv_length == 9
    torch.testing.assert_close(compressed.qsa_compressed_lengths[:1], torch.tensor([2], dtype=torch.int32))
    torch.testing.assert_close(compressed.qsa_residual_lengths[:1], torch.tensor([1], dtype=torch.int32))
    assert id(main) in prepared_ids
    builder._prepare_request_layout.assert_called_once()
