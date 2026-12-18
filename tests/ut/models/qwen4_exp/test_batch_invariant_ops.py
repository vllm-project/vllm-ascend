# SPDX-License-Identifier: Apache-2.0
"""Check the constructor boundary without creating weights or cache pages."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend import batch_invariant as bi
from vllm_ascend.attention.batch_invariant import gdn
from vllm_ascend.attention.batch_invariant import qsa as adapter
from vllm_ascend.device import device_config
from vllm_ascend.models.qwen4_exp import batch_invariant as model_adapter


def config():
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"]),
            hf_text_config=SimpleNamespace(num_hidden_layers=40),
            dtype=torch.bfloat16,
            quantization=None,
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        speculative_config=None,
    )


class Layer:
    def _forward_core(self, *args, **kwargs):
        return "native"


class Model:
    def __init__(self, *, vllm_config, prefix=""):
        self.layers = [SimpleNamespace(linear_attn=Layer())]
        self.start_layer, self.end_layer = 0, 1
        self.prefix = prefix

    def modules(self):
        return iter(())


def test_disabled_returns_original_constructor(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", False)
    assert bi.batch_invariant(Model.__init__) is Model.__init__


def test_qsa_registration_keeps_native_base_classes(monkeypatch):
    indexer, attention = SimpleNamespace(), SimpleNamespace()
    monkeypatch.setattr(adapter.qsa, "upstream_indexer", indexer)
    monkeypatch.setattr(adapter.qsa, "upstream_qsa", attention)
    adapter.register_qsa_backends()
    assert issubclass(indexer.QSACompressedKeyCache, adapter.qsa.AscendQSACompressedKeyCache)
    assert issubclass(attention.QSAIndexer, adapter.qsa.AscendQSAIndexer)
    assert attention.Qwen4ExpQSABackend.get_builder_cls() is adapter.PackedMetadataBuilder
    assert adapter.qsa.AscendQSABackend.get_builder_cls() is adapter.qsa.AscendQSAMetadataBuilder


def test_cache_backend_preserves_layout_choice(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    from vllm_ascend.models.qwen4_exp import qsa

    cache = object.__new__(adapter._CompressedKeyCache)
    cache.cache_config = SimpleNamespace(block_size=128)
    cache.large_indexer_pages = True
    cache.small_page_backend = adapter._SmallPageIndexBackend
    with patch.object(qsa.AscendQSACompressedKeyCache, "get_attn_backend", return_value=qsa.QSAIndexerBackend):
        assert cache.get_attn_backend() is adapter._SmallPageIndexBackend
        assert cache.get_attn_backend().get_builder_cls() is adapter.IndexMetadataBuilder
    cache.cache_config.block_size = qsa.QSA_INDEXER_KERNEL_BLOCK_SIZE
    assert issubclass(cache.get_attn_backend(), qsa.AscendQSACompressedKeyBackend)
    assert cache.get_attn_backend().get_builder_cls() is adapter.IndexMetadataBuilder


def test_disabled_uses_native_metadata_builders(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", False)
    assert adapter.qsa.AscendQSABackend.get_builder_cls() is adapter.qsa.AscendQSAMetadataBuilder
    assert adapter._PackedBackend.get_builder_cls() is adapter.PackedMetadataBuilder
    assert adapter.PackedMetadataBuilder.build is not adapter.qsa.AscendQSAMetadataBuilder.build


@pytest.mark.parametrize("path", ["quantized", "dcp", "pcp_graph", "capture", "hisparse"])
def test_packed_builder_delegates_special_layouts(monkeypatch, path):
    builder = object.__new__(adapter.PackedMetadataBuilder)
    builder.vllm_config = config()
    if path == "hisparse":
        builder.vllm_config.attention_config.hisparse_config = object()
    common = SimpleNamespace()
    layout = (path == "dcp", None, path == "pcp_graph")
    monkeypatch.setattr(adapter.qsa, "_qsa_cp_layout", lambda *_: layout)
    monkeypatch.setattr(builder, "uses_quantized_cache", lambda: path == "quantized")
    with patch.object(adapter.qsa.AscendQSAMetadataBuilder, "build") as native:
        result = builder.build(7, common, True, for_capture=path == "capture", is_runtime_idle_dp=True)
        native.assert_called_once_with(7, common, True, for_capture=path == "capture", is_runtime_idle_dp=True)
        assert result is native.return_value


@pytest.mark.parametrize("mode", ["prefill", "pcp", "decode", "replay", "invalid_offsets", "missing_phases"])
def test_packed_builder_skips_union_and_preserves_scheduler_metadata(monkeypatch, mode):
    builder = object.__new__(adapter.PackedMetadataBuilder)
    builder.vllm_config = config()
    builder.kv_cache_spec = None
    replay = mode in ("replay", "invalid_offsets")
    common = SimpleNamespace(
        num_reqs=2,
        query_start_loc_cpu=torch.tensor([0, 1, 4 if mode == "invalid_offsets" else 3]),
        query_start_loc=object(),
        is_prefilling=None if mode == "missing_phases" else torch.tensor([False, mode != "decode"]),
        pcp_cache_group_idx=0,
        graph_pad_size=-1,
    )
    if mode == "pcp":
        common.pcp_context = SimpleNamespace(
            local_token_indices=object(),
            global_slot_mappings=[torch.arange(5)],
            global_batch=SimpleNamespace(num_tokens=3),
        )
    meta = SimpleNamespace(block_table=torch.empty(2, 1), num_actual_tokens=3)
    monkeypatch.setattr(adapter.qsa, "_qsa_full_graph_replay", SimpleNamespace(get=lambda: replay))
    with (
        patch.object(adapter.qsa.upstream_qsa.Qwen4ExpQSAMetadataBuilder, "build", return_value=meta) as base,
        patch.object(
            adapter.qsa.AscendQSAMetadataBuilder, "build", side_effect=AssertionError("unexpected Union plan")
        ),
    ):
        if mode == "missing_phases":
            with pytest.raises(ValueError, match="is_prefilling"):
                builder.build(0, common)
            return
        result = builder.build(0, common, is_runtime_idle_dp=True)
        base.assert_called_once_with(builder, 0, common, False)
    assert result.qsa_request_plan is None
    assert result.qsa_idle_eager == (not replay)
    assert result.qsa_qli_decode == (mode == "decode")
    assert getattr(result, "qsa_graph_query_offsets", None) is (common.query_start_loc if mode == "replay" else None)
    if mode == "pcp":
        torch.testing.assert_close(result.slot_mapping, torch.arange(3))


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
    monkeypatch.setattr(adapter.qsa, "_qsa_full_graph_replay", SimpleNamespace(get=lambda: replay))
    builder = object.__new__(adapter.IndexMetadataBuilder)
    metadata = builder.build(0, common)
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
        result = layer._select(None, metadata, None)
        if quantized:
            assert result is native.return_value
            isolated.assert_not_called()
        else:
            assert result is isolated.return_value
            assert isolated.call_args.args[0] == [0, 1, 3]
            native.assert_not_called()
        assert layer._select(None, SimpleNamespace(), None) is native.return_value


def test_override_is_instance_local_and_delegates_native_decode(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(device_config, "is_950", lambda: True)
    init = bi.batch_invariant(Model.__init__)
    model = Model.__new__(Model)
    init(model, vllm_config=config(), prefix="target")
    active = model.layers[0].linear_attn
    assert model.prefix == "target"
    assert active._forward_core.__func__ is gdn.prefill_core
    assert Layer()._forward_core.__func__ is Layer._forward_core
    active.prefix = "linear"
    for metadata in (
        None,
        {"linear": SimpleNamespace(num_prefills=0)},
        {"linear": SimpleNamespace(num_prefills=1, num_spec_decodes=1)},
    ):
        with patch.object(gdn.gdn, "get_forward_context", return_value=SimpleNamespace(attn_metadata=metadata)):
            assert active._forward_core(None, None, None, None) == "native"

    other = config()
    other.model_config.quantization = "fp8"
    fallback = Model.__new__(Model)
    init(fallback, vllm_config=other)
    assert fallback.layers[0].linear_attn._forward_core() == "native"
    assert fallback.layers[0].linear_attn._forward_core.__func__ is Layer._forward_core
    assert active._forward_core.__func__ is gdn.prefill_core


def test_fixed_dispatch_only_overrides_eligible_instances(monkeypatch):
    monkeypatch.setattr(device_config, "is_950", lambda: True)

    class Attention:
        def __init__(self):
            self.impl = SimpleNamespace(_dispatch_qsa=object())
            self.qsa_kv_format = adapter.qsa.QSAKVCacheFormat.BF16
            self.indexer = SimpleNamespace(raw_key_cache=SimpleNamespace(), compressed_key_cache=SimpleNamespace())

    monkeypatch.setattr(adapter.qsa, "AscendQwen4ExpQSAAttention", Attention)
    model = Model(vllm_config=config())
    active, native = Attention(), Attention()
    dispatch = native.impl._dispatch_qsa
    model.modules = lambda: iter((active,))
    model_adapter.install(model, config())
    assert active.impl._dispatch_qsa.__func__ is adapter._dispatch_fixed_gbsa
    assert native.impl._dispatch_qsa is dispatch
    output = torch.ones(3, 1, 8)
    meta = SimpleNamespace(num_actual_tokens=0)
    active.impl._dispatch_qsa(active, None, None, meta, output, None, None, None)
    assert torch.count_nonzero(output) == 0
    meta.num_actual_tokens = 2
    meta.block_table = torch.zeros(1, 1)
    output.fill_(1)
    data = torch.arange(3)
    with (
        patch.object(adapter.qsa, "canonicalize_singleton_dim_strides", side_effect=lambda x: x),
        patch.object(adapter.qsa, "_compact_qsa_indices", return_value=data[:2]),
        patch.object(adapter, "batch_invariant_gbsa") as packed,
    ):
        active.impl._dispatch_qsa(active, output, (data, data), meta, output, data, data, data)
        assert packed.call_args.kwargs["fixed_width"]
        assert packed.call_args.args[0].shape[0] == 2
        assert torch.all(output[:2] == 1) and torch.count_nonzero(output[2:]) == 0
    assert active.indexer.compressed_key_cache.small_page_backend is adapter._SmallPageIndexBackend
    assert not hasattr(native.indexer.compressed_key_cache, "small_page_backend")


@pytest.mark.parametrize("field", ["cache", "layers", "pcp", "speculative"])
def test_unsupported_configuration_retains_native_operators(monkeypatch, field):
    monkeypatch.setattr(device_config, "is_950", lambda: True)
    cfg = config()
    if field == "cache":
        cfg.cache_config.cache_dtype = "fp8"
    elif field == "layers":
        cfg.model_config.hf_text_config.num_hidden_layers = 8
    elif field == "pcp":
        cfg.parallel_config.prefill_context_parallel_size = 2
    else:
        cfg.speculative_config = object()
    assert not model_adapter.supports_batch_invariance(cfg)


def test_unrelated_architecture_does_not_import_adapter(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    cfg = config()
    cfg.model_config.hf_config.architectures = ["OtherForCausalLM"]
    model = Model.__new__(Model)
    with patch.object(bi, "import_module") as load:
        bi.batch_invariant(Model.__init__)(model, vllm_config=cfg)
    load.assert_not_called()
    assert model.layers[0].linear_attn._forward_core.__func__ is Layer._forward_core


@pytest.mark.parametrize("capture", [False, True])
def test_qsa_uses_one_query_per_row(capture, monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    from tests.ut.models.qwen4_exp.test_attention_dispatch import _common

    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    builder = adapter.BatchInvariantQSABackend.get_builder_cls()(None, ["main"], config, torch.device("cpu"))
    common = _common([1, 1] if capture else [1, 33], pad_size=2 if capture else -1)
    common.is_prefilling = torch.tensor([False, not capture])
    meta = builder.build_for_cudagraph_capture(common) if capture else builder.build(0, common)
    assert meta.block_table is common.block_table_tensor
    assert meta.qsa_request_plan is None
    assert meta.qsa_request_cu_q is None
    assert getattr(meta, "qsa_graph_query_offsets", None) is None
    assert not meta.qsa_qli_decode
