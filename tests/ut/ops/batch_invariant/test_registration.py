# SPDX-License-Identifier: Apache-2.0
"""Check the constructor boundary without creating weights or cache pages."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend import batch_invariant as bi
from vllm_ascend.device import device_config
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
    assert bi.batch_invariant("qwen4")(Model.__init__) is Model.__init__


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
    regular = bi._index_backend(layer)
    assert regular is bi._index_backend(layer)
    assert regular.supports_batch_invariance()
    layer.large = True
    large = bi._index_backend(layer)
    assert issubclass(large, LargePage)
    assert large.__qualname__ != regular.__qualname__
    assert not layer.get_attn_backend().supports_batch_invariance()


def test_enabled_is_instance_local_and_delegates_decode(monkeypatch):
    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(device_config, "is_950", lambda: True)
    init = bi.batch_invariant("qwen4")(Model.__init__)
    model = Model.__new__(Model)
    init(model, vllm_config=config(), prefix="target")
    active = model.layers[0].linear_attn
    assert model.prefix == "target"
    assert active._forward_core.__func__ is gdn.prefill_core
    assert Layer()._forward_core() == "native"
    active.prefix = "a"
    with patch.object(
        gdn.gdn,
        "get_forward_context",
        return_value=SimpleNamespace(attn_metadata={"a": SimpleNamespace(num_prefills=0)}),
    ):
        assert active._forward_core(None, None, None, None) == "native"

    other = config()
    other.model_config.quantization = "fp8"
    fallback = Model.__new__(Model)
    init(fallback, vllm_config=other)
    assert fallback.layers[0].linear_attn._forward_core() == "native"
    assert active._forward_core.__func__ is gdn.prefill_core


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
    assert not bi._supports_qwen4_bi(cfg)
