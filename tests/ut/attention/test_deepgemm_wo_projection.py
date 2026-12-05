# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from vllm_ascend.models.deepseek_v41.input_projections import scan_projection_kernels


def test_wo_build_and_lookup_use_the_same_single_tile_keys(monkeypatch):
    native = Mock()
    native.get_num_sms.return_value = 32
    native.get_dry_run.return_value = False
    dg = Mock(_C=native)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(device=lambda _: nullcontext()), raising=False)

    for cache_only in (False, True):
        scan_projection_kernels(dg, 0, cache_only=cache_only, c2_rows=0, qkv_rows=0, wo=True)

    calls = dg.experimental.v41f_wv_o_proj.call_args_list
    rows = list(range(16, 257, 16))
    assert [call.args[0][0].shape[0] for call in calls] == rows + rows
    for call in calls:
        (_, scale), wa, wb, out = call.args
        assert scale.stride(0) == 1 and out.device.type == "meta"
        assert wa[1].stride() == (64 * 1024, 1, 1024)
        assert wb[1].stride() == (1, 5120)
    assert [call.args for call in native.set_projection_cache_only.call_args_list] == [
        (False,),
        (False,),
        (True,),
        (False,),
    ]
