# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the pack wrapper contract, without executing device kernels."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


@pytest.fixture
def packing():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/qsa.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack_qsa_group_indices_npu")
    launch = MagicMock()
    namespace = {"torch": torch, "HAS_TRITON": True, "_pack_qsa_group_indices_kernel": launch}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[function.name], launch


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("strided", [False, True])
def test_sequence_length_layout_contract(packing, dtype, strided):
    pack, launch = packing
    storage = torch.tensor([4, 0, 8, 0], dtype=dtype)
    lengths = storage[::2] if strided else storage[1:3]
    # Only the blocks' device metadata is mocked; lengths are real tensor views.
    blocks = SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(2, 2), stride=lambda dim: (2, 1)[dim])
    positions = torch.tensor([3, 7], dtype=torch.int32)
    owners = torch.tensor([0, 1], dtype=torch.int32)
    output = torch.empty(2, 5, dtype=torch.int32)
    assert pack(blocks, positions, lengths, owners, 4, 8, output) is output
    launch.__getitem__.assert_called_once_with((2,))
    launch.__getitem__.return_value.assert_called_once()
    args = launch.__getitem__.return_value.call_args.args
    assert args[2] is lengths
    assert args[7] == lengths.stride(0) == (2 if strided else 1)


@pytest.mark.parametrize("strided", [False, True])
def test_persistent_pack_dispatch_and_non_pow2_fallback(strided):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/qsa.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pack_qsa_group_indices_npu")
    legacy = MagicMock()
    persistent = MagicMock()
    namespace = {
        "torch": torch,
        "HAS_TRITON": True,
        "_pack_qsa_group_indices_kernel": legacy,
        "_pack_qsa_group_indices_persistent_kernel": persistent,
        "_get_num_vector_cores": lambda: 48,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    pack = namespace["pack_qsa_group_indices_npu"]

    storage = torch.tensor([64, 0, 128, 0], dtype=torch.int32)
    lengths = storage[::2] if strided else storage[1:3]

    # Power-of-2 block_topk=512, rows=128 -> persistent kernel with grid=(48,)
    blocks_p2 = SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(128, 512), stride=lambda dim: (512, 1)[dim])
    out_p2 = torch.empty(128, 515, dtype=torch.int32)
    positions = torch.zeros(128, dtype=torch.int32)
    owners = torch.zeros(128, dtype=torch.int32)
    assert pack(blocks_p2, positions, lengths, owners, 4, 2048, out_p2) is out_p2
    persistent.__getitem__.assert_called_once_with((48,))
    p_args = persistent.__getitem__.return_value.call_args.args
    assert p_args[2] is lengths
    assert p_args[6] == lengths.stride(0) == (2 if strided else 1)
    assert p_args[10] == 48
    legacy.__getitem__.assert_not_called()

    # Non-power-of-2 block_topk=3 -> fallback to legacy kernel
    blocks_np2 = SimpleNamespace(device=SimpleNamespace(type="npu"), shape=(2, 3), stride=lambda dim: (3, 1)[dim])
    out_np2 = torch.empty(2, 6, dtype=torch.int32)
    pack(blocks_np2, positions[:2], lengths, owners[:2], 4, 12, out_np2)
    legacy.__getitem__.assert_called_once_with((2,))


def test_persistent_compress_dispatch_and_unfused_fallback(monkeypatch):
    from vllm_ascend.ops.triton.qwen4_exp import qsa

    class _FakeNpuTensor:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
            self.device = SimpleNamespace(type="npu")

        def __getitem__(self, idx):
            return _FakeNpuTensor(self._t[idx])

        def contiguous(self):
            return _FakeNpuTensor(self._t.contiguous())

        def __getattr__(self, name: str):
            return getattr(self._t, name)

    persistent = MagicMock()
    legacy = MagicMock()
    monkeypatch.setattr(qsa, "HAS_TRITON", True)
    monkeypatch.setattr(qsa, "_compress_qsa_groups_persistent_fused_kernel", persistent)
    monkeypatch.setattr(qsa, "_compress_qsa_groups_kernel", legacy)
    monkeypatch.setattr(qsa, "_get_num_vector_cores", lambda: 48)
    _orig_empty = torch.empty
    monkeypatch.setattr(qsa.torch, "empty", lambda shape, dtype=None, device=None: _orig_empty(shape, dtype=dtype))

    raw_keys = _FakeNpuTensor(torch.zeros((64, 1, 128), dtype=torch.bfloat16))
    raw_pos = _FakeNpuTensor(torch.zeros((64, 1, 3), dtype=torch.int64))
    cs_cache = _FakeNpuTensor(torch.zeros((4, 16, 1, 128), dtype=torch.bfloat16))
    rope_cache = _FakeNpuTensor(torch.zeros((4, 16, 1, 3), dtype=torch.int64))
    cs_bt = _FakeNpuTensor(torch.zeros((2, 1), dtype=torch.int32))
    t2r = _FakeNpuTensor(torch.zeros(64, dtype=torch.int32))
    qsl = _FakeNpuTensor(torch.tensor([0, 32, 64], dtype=torch.int32))
    lpos = _FakeNpuTensor(torch.arange(64, dtype=torch.int32))
    cslots = _FakeNpuTensor(torch.full((64,), -1, dtype=torch.int32))
    norm_w = _FakeNpuTensor(torch.ones(128, dtype=torch.bfloat16))
    rot_cache = _FakeNpuTensor(torch.zeros((128, 64), dtype=torch.bfloat16))
    ccache = _FakeNpuTensor(torch.zeros((4, 16, 1, 128), dtype=torch.bfloat16))

    # Fused path dispatches persistent kernel with min(64, 48) == 48 programs
    qsa.qsa_compress_groups_with_ratio(
        raw_keys,
        raw_pos,
        cs_cache,
        cs_bt,
        t2r,
        qsl,
        lpos,
        cslots,
        4,
        rope_cache,
        norm_weight=norm_w,
        norm_eps=1e-6,
        rotary_cache=rot_cache,
        compressed_cache=ccache,
    )
    persistent.__getitem__.assert_called_once_with((48,))
    legacy.__getitem__.assert_not_called()

    # Unfused path (norm_weight=None) falls back to legacy kernel
    qsa.qsa_compress_groups_with_ratio(
        raw_keys,
        raw_pos,
        cs_cache,
        cs_bt,
        t2r,
        qsl,
        lpos,
        cslots,
        4,
        rope_cache,
    )
    legacy.__getitem__.assert_called_once_with((64,))
