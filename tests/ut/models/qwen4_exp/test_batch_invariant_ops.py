# SPDX-License-Identifier: Apache-2.0
"""Check the constructor boundary without creating weights or cache pages."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend import batch_invariant as bi
from vllm_ascend.device import device_config
from vllm_ascend.models.qwen4_exp import batch_invariant as adapter
from vllm_ascend.ops.batch_invariant import gdn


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


def test_cache_backend_preserves_layout_choice(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    from vllm_ascend.models.qwen4_exp import qsa

    cache = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=128),
        large_indexer_pages=True,
        small_page_backend=adapter._SmallPageIndexBackend,
    )
    get_backend = qsa.AscendQSACompressedKeyCache.get_attn_backend
    assert get_backend(cache) is adapter._SmallPageIndexBackend
    assert get_backend(cache).get_builder_cls() is adapter.IndexMetadataBuilder
    cache.cache_config.block_size = qsa.QSA_INDEXER_KERNEL_BLOCK_SIZE
    assert get_backend(cache) is qsa.AscendQSACompressedKeyBackend
    assert get_backend(cache).get_builder_cls() is adapter.IndexMetadataBuilder


def test_disabled_uses_native_metadata_builders(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", False)
    assert adapter.qsa.AscendQSABackend.get_builder_cls() is adapter.qsa.AscendQSAMetadataBuilder
    assert adapter.qsa.AscendQSACompressedKeyBackend.get_builder_cls() is adapter.qsa.QSAIndexerMetadataBuilder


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
        assert metadata.qsa_prefill_indexer.func is adapter.index_prefill_requests
        assert metadata.qsa_prefill_indexer.args == ([0, 2, 5],)
    else:
        assert not hasattr(metadata, "qsa_prefill_indexer")


def test_enabled_is_instance_local_and_preserves_native_forward(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(device_config, "is_950", lambda: True)
    init = bi.batch_invariant(Model.__init__)
    model = Model.__new__(Model)
    init(model, vllm_config=config(), prefix="target")
    active = model.layers[0].linear_attn
    assert model.prefix == "target"
    assert active.gdn_prefill_op is gdn.recurrent_prefill_op
    assert active._forward_core.__func__ is Layer._forward_core
    assert not hasattr(Layer(), "gdn_prefill_op")

    other = config()
    other.model_config.quantization = "fp8"
    fallback = Model.__new__(Model)
    init(fallback, vllm_config=other)
    assert fallback.layers[0].linear_attn._forward_core() == "native"
    assert not hasattr(fallback.layers[0].linear_attn, "gdn_prefill_op")
    assert active.gdn_prefill_op is gdn.recurrent_prefill_op


def test_gbsa_replacement_preserves_dispatch(monkeypatch):
    monkeypatch.setattr(device_config, "is_950", lambda: True)

    class Attention:
        def __init__(self):
            self.impl = SimpleNamespace(_dispatch_qsa=object())
            self.qsa_kv_format = adapter.qsa.QSAKVCacheFormat.BF16
            self.indexer = SimpleNamespace(raw_key_cache=SimpleNamespace(), compressed_key_cache=SimpleNamespace())

    monkeypatch.setattr(adapter.qsa, "AscendQwen4ExpQSAAttention", Attention)
    model = Model(vllm_config=config())
    active, native = Attention(), Attention()
    dispatch = active.impl._dispatch_qsa
    model.modules = lambda: iter((active,))
    adapter.install(model, config())
    assert active.impl.gbsa_op.func is adapter.qsa_gbsa_attention
    packed = active.impl.gbsa_op.keywords["packed_op"]
    assert packed.func is adapter.batch_invariant_gbsa and packed.keywords["fixed_width"]
    assert active.impl._dispatch_qsa is dispatch
    assert active.indexer.compressed_key_cache.small_page_backend is adapter._SmallPageIndexBackend
    assert not hasattr(native.indexer.compressed_key_cache, "small_page_backend")
    assert not hasattr(native.impl, "gbsa_op")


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
    assert not adapter.supports_batch_invariance(cfg)


def test_unrelated_architecture_does_not_import_adapter(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    cfg = config()
    cfg.model_config.hf_config.architectures = ["OtherForCausalLM"]
    model = Model.__new__(Model)
    with patch.object(bi, "import_module") as load:
        bi.batch_invariant(Model.__init__)(model, vllm_config=cfg)
    load.assert_not_called()
    assert not hasattr(model.layers[0].linear_attn, "gdn_prefill_op")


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
