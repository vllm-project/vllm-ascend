# SPDX-License-Identifier: Apache-2.0
"""Exercise backend selection without loading a checkpoint or creating cache pages."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend import batch_invariant as bi
from vllm_ascend.attention.batch_invariant import gdn
from vllm_ascend.attention.batch_invariant import qsa as adapter
from vllm_ascend.device import device_config


def config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            quantization=None,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
    )


@pytest.mark.parametrize("name", ["gbsa", "gdn", "qsa", "ple"])
def test_disabled_keeps_native_without_import(monkeypatch, name):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", False)
    native = object()
    with patch.object(bi, "import_module") as load:
        assert bi.use_batch_invariant_impl(name)(native) is native
    load.assert_not_called()


def test_qsa_registration_keeps_native_base_classes(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    indexer, attention = SimpleNamespace(), SimpleNamespace()
    monkeypatch.setattr(adapter.qsa, "upstream_indexer", indexer)
    monkeypatch.setattr(adapter.qsa, "upstream_qsa", attention)
    selected = bi.use_batch_invariant_impl("qsa")(adapter.qsa.AscendQwen4ExpQSAAttention)
    assert selected is adapter.BatchInvariantQSAAttention
    assert issubclass(indexer.QSACompressedKeyCache, adapter.qsa.AscendQSACompressedKeyCache)
    assert issubclass(indexer.QSARawKeyCache, adapter.qsa.QSARawKeyCache)
    raw = object.__new__(indexer.QSARawKeyCache).get_attn_backend()
    assert raw is not adapter.qsa.QSAIndexerBackend
    assert raw.supports_batch_invariance()
    assert raw.get_builder_cls() is adapter.qsa.QSAIndexerBackend.get_builder_cls()
    assert issubclass(attention.QSAIndexer, adapter.qsa.AscendQSAIndexer)
    assert attention.Qwen4ExpQSABackend.get_builder_cls() is adapter.PackedMetadataBuilder
    assert adapter.qsa.AscendQSABackend.get_builder_cls() is adapter.qsa.AscendQSAMetadataBuilder


def test_qsa_constructor_does_not_require_checkpoint_identity(monkeypatch):
    def init(layer, *, vllm_config, prefix):
        layer.prefix = prefix
        layer.qsa_kv_format = adapter.qsa.QSAKVCacheFormat.BF16
        layer.indexer = SimpleNamespace(qsa_indexer_format=adapter.qsa.QSAIndexerFormat.BF16)

    monkeypatch.setattr(adapter.qsa.AscendQwen4ExpQSAAttention, "__init__", init)
    layer = object.__new__(adapter.BatchInvariantQSAAttention)
    layer.__init__(vllm_config=config(), prefix="test")
    assert layer.prefix == "test"


def test_cache_backend_preserves_layout_choice(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    from vllm_ascend.models.qwen4_exp import qsa

    cache = object.__new__(adapter._CompressedKeyCache)
    cache.cache_config = SimpleNamespace(block_size=128)
    cache.large_indexer_pages = True
    with patch.object(qsa.AscendQSACompressedKeyCache, "get_attn_backend", return_value=qsa.QSAIndexerBackend):
        assert cache.get_attn_backend() is adapter._SmallPageIndexBackend
        assert cache.get_attn_backend().supports_batch_invariance()
        assert cache.get_attn_backend().get_builder_cls() is adapter.IndexMetadataBuilder
    cache.cache_config.block_size = qsa.QSA_INDEXER_KERNEL_BLOCK_SIZE
    assert issubclass(cache.get_attn_backend(), qsa.AscendQSACompressedKeyBackend)
    assert cache.get_attn_backend().supports_batch_invariance()
    assert cache.get_attn_backend().get_builder_cls() is adapter.IndexMetadataBuilder


@pytest.mark.parametrize("mode", ["prefill", "decode", "replay", "capture"])
def test_packed_builder_uses_the_same_query_layout(monkeypatch, mode):
    builder = object.__new__(adapter.PackedMetadataBuilder)
    builder.vllm_config = config()
    builder.kv_cache_spec = None
    replay = mode == "replay"
    common = SimpleNamespace(is_prefilling=torch.tensor([False, mode == "prefill"]))
    meta = SimpleNamespace(qsa_request_plan=object(), qsa_request_cu_q=object(), qsa_graph_query_offsets=object())
    with (
        adapter.qsa.qsa_metadata_build_scope(full_graph=replay),
        patch.object(adapter.qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder, "build", return_value=meta) as base,
        patch.object(adapter.qsa.AscendQSAMetadataBuilder, "build", return_value=meta) as native,
    ):
        result = builder.build(0, common, for_capture=mode == "capture", is_runtime_idle_dp=True)
        if mode == "capture":
            native.assert_called_once_with(0, common, False, for_capture=True, is_runtime_idle_dp=True)
            base.assert_not_called()
        else:
            native.assert_not_called()
            base.assert_called_once_with(builder, 0, common, False)
            assert result.qsa_idle_eager == (not replay)
    assert result.qsa_request_plan is None
    assert result.qsa_graph_query_offsets is None
    assert result.qsa_request_cu_q is None
    assert not result.qsa_qli_decode


@pytest.mark.parametrize("dcp", [1, 2])
def test_packed_builder_never_captures_mixed_prefill(dcp):
    cfg = config()
    cfg.parallel_config.decode_context_parallel_size = dcp
    support = adapter.qsa.AttentionCGSupport
    actual = adapter.PackedMetadataBuilder.get_cudagraph_support(cfg, None)
    assert actual is (support.NEVER if dcp > 1 else support.UNIFORM_SINGLE_TOKEN_DECODE)


@pytest.mark.parametrize("quantized", [True, False])
def test_packed_builder_rejects_unsupported_layouts(monkeypatch, quantized):
    builder = object.__new__(adapter.PackedMetadataBuilder)
    monkeypatch.setattr(builder, "uses_quantized_cache", lambda: quantized)
    with pytest.raises(ValueError, match="BF16 cache" if quantized else "context parallelism"):
        builder.build(0, SimpleNamespace(pcp_context=object()))


@pytest.mark.parametrize(
    ("lengths", "replay", "isolate"),
    [([2, 3], False, True), ([4], False, False), ([1, 1], False, False), ([2, 3], True, False)],
)
def test_indexer_selection_uses_live_request_offsets(monkeypatch, lengths, replay, isolate):
    common = SimpleNamespace(
        num_reqs=len(lengths),
        max_query_len=max(lengths),
        query_start_loc_cpu=torch.tensor([0, *lengths, 9]).cumsum(0),
    )
    monkeypatch.setattr(adapter.qsa.QSAIndexerMetadataBuilder, "build", lambda *args: SimpleNamespace())
    builder = object.__new__(adapter.IndexMetadataBuilder)
    with adapter.qsa.qsa_metadata_build_scope(full_graph=not replay, use_triton_indexer=True):
        with adapter.qsa.qsa_metadata_build_scope(full_graph=replay, use_triton_indexer=False):
            metadata = builder.build(0, common)
        assert adapter.qsa._qsa_metadata_options.get() == (not replay, True)
    if isolate:
        assert metadata.qsa_bi_prefill_offsets == [0, 2, 5]
    else:
        assert not hasattr(metadata, "qsa_bi_prefill_offsets")


@pytest.mark.parametrize("quantized", [True, False])
def test_indexer_subclass_routes_only_unquantized_prefill(quantized):
    layer = object.__new__(adapter._Indexer)
    keys = torch.empty(1, 4, 1, 128, dtype=torch.int8 if quantized else torch.bfloat16)
    layer.compressed_key_cache = SimpleNamespace(kv_cache=keys)
    layer.token_topk, layer.compress_ratio = 2048, 4
    metadata = SimpleNamespace(qsa_bi_prefill_offsets=[0, 1, 3])
    with (
        patch.object(adapter.qsa.AscendQSAIndexer, "_select") as native,
        patch.object(adapter, "select_prefill") as isolated,
    ):
        if quantized:
            with pytest.raises(ValueError, match="indexer keys"):
                layer._select(None, metadata, None)
            isolated.assert_not_called()
            native.assert_not_called()
            return
        assert layer._select(None, metadata, None) is isolated.return_value
        assert isolated.call_args.args[0] == [0, 1, 3]
        native.assert_not_called()
        assert layer._select(None, SimpleNamespace(), None) is native.return_value


def test_gdn_other_devices_keep_native_scheduler_and_kernels(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(device_config, "is_950", lambda: False)
    native = gdn.gdn.AscendGatedDeltaNetAttention
    with patch.object(bi, "import_module") as load:
        assert bi.use_batch_invariant_impl("gdn")(native) is native
    load.assert_not_called()


def test_gdn_registration_and_worker_patch_share_decode(monkeypatch):
    monkeypatch.setattr(device_config, "is_950", lambda: True)
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    native = gdn.gdn.AscendGatedDeltaNetAttention
    selected = bi.use_batch_invariant_impl("gdn")(native)
    assert issubclass(selected, native)
    assert selected._forward_core is gdn.prefill_core
    assert selected.get_prefill_chunk_alignment(object.__new__(selected)) == 1
    assert native._forward_core is not gdn.prefill_core

    class Worker:
        _forward_core = selected._forward_core
        prefix = "linear"

    layer = Worker()
    for metadata in (None, {"linear": SimpleNamespace(num_prefills=0, num_spec_decodes=0)}):
        with (
            patch.object(gdn.gdn, "get_forward_context", return_value=SimpleNamespace(attn_metadata=metadata)),
            patch.object(native, "_forward_core") as decode,
        ):
            assert layer._forward_core(None, None, None, None) is decode.return_value
            assert decode.call_args.args[0] is layer
    metadata = {"linear": SimpleNamespace(num_prefills=1, num_spec_decodes=1)}
    with (
        patch.object(gdn.gdn, "get_forward_context", return_value=SimpleNamespace(attn_metadata=metadata)),
        pytest.raises(ValueError, match="speculative"),
    ):
        layer._forward_core(None, None, None, None)


@pytest.mark.parametrize("field", ["device", "checkpoint", "recover", "supported"])
def test_gdn_backend_capabilities(monkeypatch, field):
    monkeypatch.setattr(device_config, "is_950", lambda: field != "device")
    layer = SimpleNamespace(vllm_config=config(), _ascend_internal_checkpoint_enabled=field == "checkpoint")
    backend = object() if field == "recover" else gdn.gdn.AscendGDNFusedAttentionBackend
    with patch.object(gdn.gdn.AscendGatedDeltaNetAttention, "get_attn_backend", return_value=backend):
        if field == "supported":
            assert gdn.BatchInvariantGDN.get_attn_backend(layer) is backend
        else:
            with pytest.raises(ValueError, match="GDN batch invariance"):
                gdn.BatchInvariantGDN.get_attn_backend(layer)


@pytest.mark.parametrize("field", ["cache", "quantized", "dtype", "pcp", "dcp", "speculative", "hisparse"])
def test_unsupported_attention_configuration_fails_explicitly(monkeypatch, field):
    monkeypatch.setattr(device_config, "is_950", lambda: True)
    cfg = config()
    if field == "cache":
        cfg.cache_config.cache_dtype = "fp8"
    elif field == "quantized":
        cfg.model_config.quantization = "fp8"
    elif field == "dtype":
        cfg.model_config.dtype = torch.float16
    elif field == "pcp":
        cfg.parallel_config.prefill_context_parallel_size = 2
    elif field == "dcp":
        cfg.parallel_config.decode_context_parallel_size = 2
    elif field == "hisparse":
        cfg.attention_config.hisparse_config = object()
    else:
        cfg.speculative_config = object()
    layer = object.__new__(adapter.BatchInvariantQSAAttention)
    with pytest.raises(ValueError, match="QSA batch invariance"):
        layer.__init__(vllm_config=cfg)
    if field not in ("cache", "hisparse"):
        from vllm_ascend.attention.batch_invariant.ple import BatchInvariantPLELayer

        with pytest.raises(ValueError, match="PLE batch invariance"):
            BatchInvariantPLELayer(None, vllm_config=cfg)
        with pytest.raises(ValueError, match="GDN batch invariance"):
            gdn.BatchInvariantGDN.get_attn_backend(SimpleNamespace(vllm_config=cfg))


@pytest.mark.parametrize("capture", [False, True])
def test_qsa_uses_one_query_per_row(capture, monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)

    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    builder = adapter.BatchInvariantQSABackend.get_builder_cls()(None, ["main"], config, torch.device("cpu"))
    count = 2 if capture else 34
    common = SimpleNamespace(
        num_actual_tokens=count,
        num_reqs=2,
        max_query_len=count - 1,
        block_table_tensor=torch.tensor([[0], [1]], dtype=torch.int32),
        slot_mapping=torch.arange(count),
        query_start_loc=torch.tensor([0, 1, count]),
        graph_pad_size=count if capture else -1,
        is_prefilling=torch.tensor([False, not capture]),
    )
    meta = builder.build_for_cudagraph_capture(common) if capture else builder.build(0, common)
    assert meta.block_table is common.block_table_tensor
    assert meta.qsa_request_plan is None
    assert meta.qsa_request_cu_q is None
    assert getattr(meta, "qsa_graph_query_offsets", None) is None
    assert not meta.qsa_qli_decode

    # Exercise the original dispatch, including graph padding. The only
    # replacement at this boundary is the operator selected at import.
    owner = SimpleNamespace(
        indexer=SimpleNamespace(token_topk=8, compress_ratio=4),
        topk_indices_buffer=torch.zeros(count + 1, 5, dtype=torch.int32),
        qsa_kv_format=adapter.qsa.QSAKVCacheFormat.BF16,
    )
    query = torch.ones(count + 1, 1, 8, dtype=torch.bfloat16)
    output = torch.full_like(query, -1)
    cache = torch.zeros(2, 128, 1, 8, dtype=query.dtype)
    reqs = torch.ones(count, dtype=torch.int32)
    reqs[0] = 0
    with patch.object(adapter.qsa, "qsa_gbsa_attention") as packed:
        adapter.qsa.AscendQSAImpl._dispatch_qsa(
            SimpleNamespace(),
            owner,
            query,
            (cache, cache),
            meta,
            output,
            reqs,
            torch.arange(count),
            torch.tensor([1, count - 1]),
        )
    packed.assert_called_once()
    assert packed.call_args.args[0].shape[0] == packed.call_args.args[8].shape[0] == count
    assert "query_start_loc" not in packed.call_args.kwargs
    assert torch.count_nonzero(output[count:]) == 0
    assert torch.all(output[:count] == -1)
