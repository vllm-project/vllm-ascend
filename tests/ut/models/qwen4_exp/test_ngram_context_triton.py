from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState
from vllm_ascend.models.qwen4_exp import model_state as ms_mod


def test_prepare_ngram_context_cpu_fallback_matches_reference():
    state = object.__new__(ms_mod.AscendQwen4ExpModelState)
    state.ngram_context_len = 2
    state.ngram_eos_token_id = 999
    state.ngram_context = torch.full((4, 2), 999, dtype=torch.int32)
    state.ngram_context_offsets = torch.arange(-2, 0, dtype=torch.int64)

    all_tokens = torch.arange(32, dtype=torch.int32).reshape(4, 8)
    req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=torch.tensor([0, 1, 5, 3], dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=all_tokens),
    )
    input_batch = SimpleNamespace(
        num_reqs=3,
        num_reqs_after_padding=4,
        idx_mapping=torch.tensor([2, 0, 1, 3], dtype=torch.int32),
    )

    out = state._prepare_ngram_context(input_batch, req_states)
    expected = torch.tensor(
        [
            [19, 20],  # req 2: ctx_end=5 -> [3, 4] -> 2*8+3, 2*8+4
            [999, 999],  # req 0: ctx_end=0 -> [-2, -1] -> eos
            [999, 8],  # req 1: ctx_end=1 -> [-1, 0] -> eos, 1*8+0
            [999, 999],  # padded row
        ],
        dtype=torch.int32,
    )
    assert torch.equal(out, expected)


def test_prepare_ngram_context_npu_dispatch(monkeypatch: pytest.MonkeyPatch):
    captured = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            captured["grid"] = grid
            return lambda *args, **kwargs: captured.update({"args": args, "kwargs": kwargs})

    class _FakeDevice:
        type = "npu"

    class _FakeTensor:
        def __init__(self, shape, strides):
            self.shape = shape
            self._strides = strides
            self.device = _FakeDevice()

        def stride(self, dim):
            return self._strides[dim]

        def __getitem__(self, item):
            if isinstance(item, slice):
                stop = self.shape[0] if item.stop is None else item.stop
                return _FakeTensor((stop, *self.shape[1:]), self._strides)
            return self

    state = object.__new__(ms_mod.AscendQwen4ExpModelState)
    state.ngram_context_len = 2
    state.ngram_eos_token_id = 999
    state.ngram_context = _FakeTensor((8, 2), (2, 1))

    req_states = SimpleNamespace(
        num_computed_tokens=SimpleNamespace(gpu=_FakeTensor((8,), (1,))),
        all_token_ids=SimpleNamespace(gpu=_FakeTensor((8, 16), (16, 1))),
    )
    input_batch = SimpleNamespace(
        num_reqs=3,
        num_reqs_after_padding=4,
        idx_mapping=_FakeTensor((8,), (1,)),
    )

    monkeypatch.setattr(ms_mod, "HAS_TRITON", True)
    monkeypatch.setattr(ms_mod, "_prepare_ngram_context_kernel", _FakeKernel())
    out = state._prepare_ngram_context(input_batch, req_states)
    assert out.shape == (4, 2)
    assert captured["grid"] == (1,)
    assert captured["kwargs"]["NGRAM_LEN"] == 2
    assert captured["kwargs"]["BLOCK_R"] == 16
    assert captured["kwargs"]["BLOCK_C"] == 2
