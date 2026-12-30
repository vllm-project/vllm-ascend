# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from vllm_ascend.ops.triton import fused_vocab_parallel_embed as fvpe
from vllm_ascend.ops.vocab_parallel_embedding import AscendVocabParallelEmbedding


def test_fused_vocab_parallel_embed_empty_input(monkeypatch):
    kernel = MagicMock()
    monkeypatch.setattr(fvpe, "_vocab_parallel_embed_kernel", kernel)

    input_ids = torch.empty((0, 4), dtype=torch.int64)
    weight = torch.zeros((16, 256), dtype=torch.bfloat16)
    out = fvpe.fused_vocab_parallel_embed_lookup(input_ids, weight, 0, 16)

    assert out.shape == (0, 4, 256)
    assert out.dtype == torch.bfloat16
    kernel.__getitem__.assert_not_called()


@pytest.mark.parametrize(
    ("shape", "hidden_size", "expected_bh", "num_vc", "expected_grid"),
    [
        ((8,), 4096, 1024, 48, (32,)),
        ((2, 16), 4096, 1024, 48, (48,)),
        ((4,), 768, 256, 40, (12,)),
        ((4,), 1024, 1024, -1, (4,)),
    ],
)
def test_fused_vocab_parallel_embed_launch_params(monkeypatch, shape, hidden_size, expected_bh, num_vc, expected_grid):
    captured = {}

    class _FakeLauncher:
        def __getitem__(self, grid):
            captured["grid"] = grid

            def _launch(*args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs

            return _launch

    monkeypatch.setattr(fvpe, "_vocab_parallel_embed_kernel", _FakeLauncher())
    monkeypatch.setattr(fvpe, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(fvpe, "get_vectorcore_num", lambda: num_vc)

    input_ids = torch.arange(int(torch.tensor(shape).prod().item()), dtype=torch.int64).reshape(shape)
    weight = torch.zeros((32, hidden_size), dtype=torch.bfloat16)
    out = fvpe.fused_vocab_parallel_embed_lookup(input_ids, weight, 16, 48)

    assert out.shape == (*shape, hidden_size)
    assert out.dtype == torch.bfloat16
    assert captured["grid"] == expected_grid
    assert captured["kwargs"] == {"H": hidden_size, "BH": expected_bh}
    assert captured["args"][3] == input_ids.numel()
    assert captured["args"][4] == 16
    assert captured["args"][5] == 48
    assert captured["args"][6] == weight.stride(0)


def test_forward_standard_can_use_fused_triton_guard():
    layer = object.__new__(AscendVocabParallelEmbedding)
    layer.tp_size = 8
    layer.shard_indices = SimpleNamespace(
        org_vocab_start_index=0,
        org_vocab_end_index=1024,
        added_vocab_start_index=1024,
        added_vocab_end_index=1024,
    )
    layer.quant_method = UnquantizedEmbeddingMethod()
    layer.weight = torch.zeros((1024, 4096), dtype=torch.bfloat16)

    # CPU tensors must stay on eager fallback path.
    cpu_ids = torch.tensor([0, 1, 2], dtype=torch.int64)
    assert not layer._can_use_fused_triton_embed(cpu_ids)
