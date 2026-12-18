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
    from vllm_ascend.models.qwen4_exp import qsa

    class Standard:
        @classmethod
        def supports_batch_invariance(cls):
            return False

    class LargePage(Standard):
        pass

    class Cache:
        large = False

        def get_attn_backend(self):
            return LargePage if self.large else Standard

    monkeypatch.setattr(qsa, "QSAIndexerBackend", Standard)
    monkeypatch.setattr(qsa, "AscendQSACompressedKeyBackend", LargePage)
    layer = Cache()
    regular = adapter._index_backend(layer)
    assert regular is adapter._index_backend(layer)
    assert regular.supports_batch_invariance()
    layer.large = True
    large = adapter._index_backend(layer)
    assert issubclass(large, LargePage)
    assert large.__qualname__ != regular.__qualname__
    assert not layer.get_attn_backend().supports_batch_invariance()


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
    assert active.impl.gbsa_op.func is adapter.batch_invariant_gbsa
    assert active.impl._dispatch_qsa is dispatch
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
def test_qsa_uses_one_query_per_row(capture):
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
