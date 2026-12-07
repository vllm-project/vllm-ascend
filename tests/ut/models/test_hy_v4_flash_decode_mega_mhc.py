# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.hy_v4_flash import model


@pytest.mark.parametrize("tokens", [0, 1, 6, 48, 192, 2048])
@pytest.mark.parametrize("decode", [False, True])
def test_mega_mhc_batch_dispatch(tokens, decode, monkeypatch):
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.sequence_parallel = False
    layer._mega_mhc_params = object()
    layer._use_mega_mhc_decode = decode
    layer._use_mega_mhc_prefill = not decode
    layer.self_attn = SimpleNamespace(layer_name="layer")
    metadata = SimpleNamespace(prefill_reqs=[not decode], decode_seq_lens=torch.tensor([32]) if decode else None)
    monkeypatch.setattr(model, "get_flash_attention_metadata", lambda name: metadata)
    hidden = torch.empty(tokens, 4, 3072, dtype=torch.bfloat16)
    assert layer._can_use_mega_mhc(hidden) == (tokens >= (1 if decode else 2048))
    layer.sequence_parallel = True
    assert not layer._can_use_mega_mhc(hidden)


def test_mega_mhc_decode_does_not_enable_mixed_batches(monkeypatch):
    layer = object.__new__(model.AscendHYV4FlashDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.sequence_parallel = False
    layer._mega_mhc_params = object()
    layer._use_mega_mhc_decode = True
    layer.self_attn = SimpleNamespace(layer_name="layer")
    monkeypatch.setattr(
        model,
        "get_flash_attention_metadata",
        lambda name: SimpleNamespace(prefill_reqs=[True, False], decode_seq_lens=None),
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
