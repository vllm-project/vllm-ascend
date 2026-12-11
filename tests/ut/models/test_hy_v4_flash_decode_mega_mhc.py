# SPDX-License-Identifier: Apache-2.0
"""MegaMHC eligibility, graph-constant lifetime and numerical contracts."""

import gc
import weakref
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

if find_spec("vllm_ascend.models.hy_v4_flash.engram") is None:
    pytest.skip("requires the minimal target PR #25711", allow_module_level=True)

import torch

from vllm_ascend.models.hy_v4_flash import native_model as model
from vllm_ascend.models.hy_v4_flash.native_model import _mega_mhc_identity


@pytest.mark.parametrize("tokens", [0, 1, 6, 48, 192, 2048])
@pytest.mark.parametrize("mode", ["off", "decode", "prefill"])
def test_mega_mhc_batch_dispatch(tokens, mode, monkeypatch):
    decode = mode == "decode"
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.sequence_parallel = False
    layer._mega_mhc_params = object()
    layer._use_mega_mhc_decode = decode
    layer._use_mega_mhc_prefill = mode == "prefill"
    layer.self_attn = SimpleNamespace(layer_name="layer")
    metadata = SimpleNamespace(prefill_reqs=[not decode], decode_seq_lens=torch.tensor([32]) if decode else None)
    monkeypatch.setattr(model, "get_flash_attention_metadata", lambda name: metadata)
    hidden = torch.empty(tokens, 4, 3072, dtype=torch.bfloat16)
    assert layer._can_use_mega_mhc(hidden) == ((decode and tokens >= 1) or (mode == "prefill" and tokens >= 2048))
    layer.sequence_parallel = True
    assert not layer._can_use_mega_mhc(hidden)


@pytest.mark.parametrize("prefill_reqs,decode_seq_lens", [([True], None), ([True, False], None), ([True], [32])])
def test_mega_mhc_decode_does_not_enable_prefill_or_mixed_batches(monkeypatch, prefill_reqs, decode_seq_lens):
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.sequence_parallel = False
    layer._mega_mhc_params = object()
    layer._use_mega_mhc_decode = True
    layer.self_attn = SimpleNamespace(layer_name="layer")
    monkeypatch.setattr(
        model,
        "get_flash_attention_metadata",
        lambda name: SimpleNamespace(prefill_reqs=prefill_reqs, decode_seq_lens=decode_seq_lens),
    )
    assert not layer._can_use_mega_mhc(torch.empty(6, 4, 3072, dtype=torch.bfloat16))


@pytest.mark.parametrize("role,expected", [("kv_producer", True), ("kv_consumer", True), (None, True)])
@pytest.mark.parametrize("family", ["hy_v4_flash", "other"])
def test_native_clamped_silu_role(role, expected, family, monkeypatch):
    from vllm_ascend.models.hy_v4_flash import config
    from vllm_ascend.quantization.methods.w4a8 import w4a8_mxfp4 as quant

    current = SimpleNamespace(
        quant_config=SimpleNamespace(quant_description={"group_size": 32}),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type=family)),
        parallel_config=SimpleNamespace(enable_eplb=False),
        kv_transfer_config=SimpleNamespace(kv_role=role) if role else None,
    )
    monkeypatch.setattr(quant, "get_current_vllm_config", lambda: current)
    monkeypatch.setattr(quant, "require_mx_weight_format", lambda format: None)
    monkeypatch.setattr(config, "is_950", lambda: True)
    method = quant.AscendW4A8MXFPDynamicFusedMoEMethod()
    assert method.fused_clamped_silu == (expected and family == "hy_v4_flash")


@pytest.mark.parametrize(
    "prefill,decode_enabled,prefill_enabled,expected",
    [
        (False, True, False, True),
        (True, True, False, False),
        (True, False, True, False),
        (False, False, True, False),
    ],
)
def test_mega_mhc_mixed_batch_selection(monkeypatch, prefill, decode_enabled, prefill_enabled, expected):
    cls = model.AscendHYV4FlashDecoderLayer
    layer = SimpleNamespace(
        sequence_parallel=False,
        _mega_mhc_params=object(),
        _use_mega_mhc_decode=decode_enabled,
        _use_mega_mhc_prefill=prefill_enabled,
        self_attn=SimpleNamespace(layer_name="attention"),
    )
    monkeypatch.setattr(model, "get_flash_attention_metadata", lambda _: SimpleNamespace(decode_seq_lens=object()))
    monkeypatch.setattr(model, "is_prefill_batch", lambda _: prefill)
    assert cls._has_mega_mhc_batch(layer) is expected


def test_identity_storage_survives_all_decode_capture_buckets():
    # Default HY4 capture order: largest first, six verification rows/request.
    requests = (128, 64, 32, 16, 8, 7, 6, 5, 4, 3, 2, 1)
    device = torch.device("cpu")
    references = []
    _mega_mhc_identity.cache_clear()
    try:
        for batch in requests:
            value = _mega_mhc_identity(device, 0, batch * 6)
            references.append((weakref.ref(value), value.data_ptr()))
        del value
        gc.collect()
        for batch, (reference, pointer) in zip(requests, references):
            # A graph keeps an address, which does not own the tensor's storage.
            assert reference() is not None, f"constant evicted for batch {batch}"
            actual = _mega_mhc_identity(device, 0, batch * 6)
            assert actual.data_ptr() == pointer
            torch.testing.assert_close(actual, torch.eye(4).expand_as(actual), rtol=0, atol=0)
    finally:
        _mega_mhc_identity.cache_clear()
