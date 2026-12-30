# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.attention.dsa_v41_flashmla import AscendDSAV41FlashMLAImpl
from vllm_ascend.models.deepseek_v41 import flashinfer_mla_3op as fi3op


def test_as_int32_step_tensor_reuses_cast_and_scopes_shared_buffers():
    step_cache = {}
    int32_src = torch.arange(8, dtype=torch.int32)
    assert fi3op._as_int32_step_tensor("cu_q", int32_src, 4, step_cache).data_ptr() == int32_src.data_ptr()
    assert step_cache == {}

    int64_src = torch.arange(8, dtype=torch.int64)
    first = fi3op._as_int32_step_tensor("idx", int64_src, 4, step_cache, shape=(4, 1), scope=0)
    second = fi3op._as_int32_step_tensor("idx", int64_src, 4, step_cache, shape=(4, 1), scope=0)
    other_scope = fi3op._as_int32_step_tensor("idx", int64_src, 4, step_cache, shape=(4, 1), scope=4)
    assert first is second
    assert other_scope is not first
    assert first.dtype == torch.int32 and tuple(first.shape) == (4, 1)


def test_project_wo_allows_zero_copy_none_output():
    projector = SimpleNamespace(
        wo_a=SimpleNamespace(weight=torch.empty(1), _fi3op_wo_scale=torch.empty(1)),
        wo_b=SimpleNamespace(weight=torch.empty(1), _fi3op_wo_scale=torch.empty(1)),
    )
    returned = torch.empty(2, 5120, dtype=torch.bfloat16)
    epilogue = MagicMock(return_value=returned)
    rope = torch.empty(2, 64)
    with patch.object(fi3op, "load_flashinfer_mla_3op", return_value=(None, None, epilogue)):
        res = fi3op.project_wo(projector, torch.empty(2, 64, 512), rope, rope, None)
    assert res is returned
    assert epilogue.call_args.kwargs["out"] is None
    assert epilogue.call_args.kwargs["backend"] == "catlass_dsl"


def test_flashmla_forward_uses_zero_copy_epilogue_for_eager_prefill():
    impl = AscendDSAV41FlashMLAImpl.__new__(AscendDSAV41FlashMLAImpl)
    impl.role = SimpleNamespace(has_long_context=False, compress_ratio=1)
    projector = SimpleNamespace(wo_a=SimpleNamespace(_flashmla_fused_wo=False), _use_flashinfer_3op=True)
    attn = SimpleNamespace(
        v41_layer_name="layer0",
        rotary_emb=SimpleNamespace(layername="rope"),
        dsa_attn=SimpleNamespace(
            dsa_attn=SimpleNamespace(impl=projector),
            swa_cache_layer=SimpleNamespace(kv_cache=torch.empty(1)),
        ),
    )
    swa = SimpleNamespace(num_actual_tokens=4, num_prefills=1, is_runtime_idle_dp=False)
    metadata = SimpleNamespace(
        swa=swa,
        positions=torch.arange(4),
        rope=lambda _name, n: (torch.empty(n, 64), torch.empty(n, 64)),
    )
    impl._get_layer_metadata = lambda _m: metadata
    impl._pure_decode = lambda _swa: False
    impl._prepare_inputs_and_caches = lambda *_a, **_kw: (torch.empty(4, 64, 512), None)
    impl._select_sparse_indices = lambda *_a, **_kw: None

    epilogue_out = torch.ones(4, 5120, dtype=torch.bfloat16)
    ctx = SimpleNamespace(attn_metadata=object(), cudagraph_runtime_mode=CUDAGraphMode.NONE)
    project_wo_mock = MagicMock(return_value=epilogue_out)

    with (
        patch("vllm_ascend.attention.dsa_v41_flashmla.get_forward_context", return_value=ctx),
        patch("vllm_ascend.attention.dsa_v41_flashmla.wait_for_kv_layer_from_connector"),
        patch("vllm_ascend.attention.dsa_v41_flashmla.maybe_save_kv_layer_to_connector"),
        patch.object(fi3op, "sparse_attention", return_value=torch.empty(4, 64, 512)),
        patch.object(fi3op, "project_wo", project_wo_mock),
    ):
        result = impl.forward(attn, None, torch.zeros(4, 5120, dtype=torch.bfloat16), output=None)

    assert result is epilogue_out
    assert project_wo_mock.call_args.args[4] is None
