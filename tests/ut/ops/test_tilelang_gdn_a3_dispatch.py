# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import sys
from types import ModuleType

import pytest

from vllm_ascend.device.hardware_profile import GDNRecoverSSMTileLangFamily
from vllm_ascend.ops.tilelang.qwen.gdn_recoverssm import GDNRecoverSSMContract, resolve_tilelang_ops
from vllm_ascend.ops.tilelang.qwen.gdn_recoverssm.a3 import compact as a3_compact


def test_unified_dispatcher_routes_a3_bf16_and_a5(monkeypatch):
    tl = ModuleType("tilelang")
    tl_lang = ModuleType("tilelang.language")
    tl_ascend = ModuleType("tilelang.ascend")
    tl_ascend_lang = ModuleType("tilelang.ascend.language")
    tl.language = tl_lang
    tl.ascend = tl_ascend
    tl_ascend.language = tl_ascend_lang
    for name, mod in (
        ("tilelang", tl),
        ("tilelang.language", tl_lang),
        ("tilelang.ascend", tl_ascend),
        ("tilelang.ascend.language", tl_ascend_lang),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    a3_bf16 = resolve_tilelang_ops(
        GDNRecoverSSMContract(
            family=GDNRecoverSSMTileLangFamily.A3,
            local_num_k_heads=8,
            local_num_v_heads=24,
            state_dtype="bfloat16",
            commit_order="backward",
        )
    )
    assert a3_bf16.supports_fused_norm is True
    assert a3_bf16.needs_exp_a_log is True
    assert a3_bf16.needs_step_meta is True
    assert a3_bf16.wrap_commit is not None and a3_bf16.wrap_compact is not None

    with pytest.raises(ValueError, match="BF16"):
        resolve_tilelang_ops(
            GDNRecoverSSMContract(
                family=GDNRecoverSSMTileLangFamily.A3,
                local_num_k_heads=4,
                local_num_v_heads=16,
                state_dtype="float32",
            )
        )

    a5_ops = resolve_tilelang_ops(
        GDNRecoverSSMContract(
            family=GDNRecoverSSMTileLangFamily.A5,
            local_num_k_heads=8,
            local_num_v_heads=24,
            state_dtype="bfloat16",
        )
    )
    assert a5_ops.supports_fused_norm is False
    assert a5_ops.bind_commit is not None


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
def test_select_compact_tile_respects_ub_and_divisibility(channels, history, align, expected):
    assert a3_compact.select_compact_tile(channels, history, align) == expected
