from types import SimpleNamespace

import pytest
from vllm_ascend.models.hy_v4_flash import model


@pytest.mark.parametrize(
    "prefill,decode_enabled,prefill_enabled,expected",
    [
        (False, True, False, True),
        (True, True, False, False),
        (True, False, True, True),
        (False, False, True, False),
    ],
)
def test_mega_mhc_mixed_batch_selection(monkeypatch, prefill, decode_enabled, prefill_enabled, expected):
    cls = next(c for c in vars(model).values() if isinstance(c, type) and "_has_mega_mhc_batch" in c.__dict__)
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
