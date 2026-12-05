# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware_profile import GDNRecoverSSMTileLangFamily
from vllm_ascend.ops.tilelang.qwen.gdn_recoverssm import GDNRecoverSSMContract, resolve_tilelang_ops


@pytest.fixture
def a3_modules(monkeypatch):
    if "tilelang" not in sys.modules:
        tl = ModuleType("tilelang")
        tl_lang = ModuleType("tilelang.language")
        tl.language = tl_lang
        monkeypatch.setitem(sys.modules, "tilelang", tl)
        monkeypatch.setitem(sys.modules, "tilelang.language", tl_lang)
    base = "vllm_ascend.ops.tilelang.qwen.gdn_recoverssm.a3"
    return (
        importlib.import_module(f"{base}.commit"),
        importlib.import_module(f"{base}.compact"),
        importlib.import_module(f"{base}.verify"),
    )


@pytest.mark.parametrize("hk,hv", [(4, 16), (2, 8)])
def test_a3_verify_preserves_fp32_storage(monkeypatch, a3_modules, hk, hv):
    _, _, a3_verify = a3_modules
    q = torch.zeros(1, 4, hk, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, 4, hv, 128, dtype=torch.bfloat16)
    h = torch.zeros(3, hv, 128, 128)
    replay = torch.zeros(3, hv, 4, 257)
    gate = torch.zeros(4, hv, dtype=torch.bfloat16)
    launch = Mock()
    factory = Mock(return_value=object())
    monkeypatch.setattr(a3_verify, "launch_a3", launch)
    monkeypatch.setattr(a3_verify, "_fp32_verify_kernel", factory)
    result = a3_verify.verify_fp32(
        torch.zeros(hv),
        gate,
        gate,
        torch.zeros(hv, dtype=torch.bfloat16),
        q,
        q,
        v,
        checkpoint_state=h,
        replay_cache=replay,
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        state_indices=torch.tensor([1], dtype=torch.int32),
        spec_query_len=4,
        use_qk_l2norm_in_kernel=False,
    )
    assert result.shape == v.shape
    assert launch.call_args.args[8] is h
    assert launch.call_args.args[9] is replay
    assert h.dtype == torch.float32


def test_dispatcher_resolves_a3_fp32_and_rejects_unsupported(a3_modules):
    a3_commit, a3_compact, a3_verify = a3_modules
    a3_fp32 = resolve_tilelang_ops(
        GDNRecoverSSMContract(
            family=GDNRecoverSSMTileLangFamily.A3,
            local_num_k_heads=4,
            local_num_v_heads=16,
            state_dtype="float32",
        )
    )
    assert a3_fp32.verify is a3_verify.verify_fp32
    assert a3_fp32.commit is a3_commit.commit_fp32
    assert a3_fp32.compact is a3_compact.compact_a3
    assert a3_fp32.supports_fused_norm is False

    with pytest.raises(ValueError, match="float32"):
        resolve_tilelang_ops(
            GDNRecoverSSMContract(
                family=GDNRecoverSSMTileLangFamily.A3,
                local_num_k_heads=8,
                local_num_v_heads=24,
                state_dtype="bfloat16",
            )
        )


@pytest.mark.parametrize(
    ("channels", "history", "align", "expected"),
    [
        (10240, 9, True, 2560),
        (5120, 3, True, 2560),
        (3072, 3, True, 1024),
        (1536, 3, True, 512),
        (100, 3, False, None),
    ],
)
def test_select_compact_tile_respects_ub_and_divisibility(a3_modules, channels, history, align, expected):
    _, a3_compact, _ = a3_modules
    assert a3_compact.select_compact_tile(channels, history, align) == expected
