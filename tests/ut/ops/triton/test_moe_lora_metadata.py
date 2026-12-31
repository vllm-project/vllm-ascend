# SPDX-License-Identifier: Apache-2.0
import inspect
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_ascend.ops.triton.moe_lora_metadata as mlm
from vllm_ascend.lora import fused_moe, triton_ops
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.utils import AscendDeviceType

M_OPS = ("scatter_permute_lora_indices", "build_allgather_moe_lora_indices", "build_moe_lora_indices_inplace")


def _z(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype)


def _punica() -> PunicaWrapperNPU:
    w = PunicaWrapperNPU.__new__(PunicaWrapperNPU)
    w._use_torch_ops, w._use_triton_lora, w._single_lora_slot = False, True, True
    w._max_num_batched_tokens, w.no_lora = 16, False
    w.bgmv_shrink = triton_ops.bgmv_shrink
    w.bgmv_expand_slice = triton_ops.bgmv_expand_slice
    w._token_lora_indices, w._single_lora_mask = torch.zeros(16, dtype=torch.long), torch.ones((16, 1))
    return w


def test_triton_metadata_ops_guards_and_grid_cap() -> None:
    assert all(hasattr(torch.ops.vllm, name) for name in M_OPS)
    assert "all_slot0_active" not in inspect.signature(mlm.build_allgather_moe_lora_indices).parameters
    i64, f32 = torch.int64, torch.float32
    idx = _z(4, dtype=i64)
    assert torch.equal(mlm.scatter_permute_lora_indices(_z(0, dtype=i64), idx[:2]), torch.tensor([-1, -1]))
    with pytest.raises(ValueError, match="adapter_enabled must have"):
        mlm.build_moe_lora_indices_inplace(
            _z(1, dtype=i64),
            _z(1, dtype=i64),
            torch.ones(1, dtype=f32),
            _z(1, dtype=i64),
            _z(1, dtype=i64),
            _z(2, dtype=i64),
            1,
            False,
            False,
            False,
        )
    tr = SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d, next_power_of_2=lambda n: 1 << max(n - 1, 0).bit_length())
    fk = MagicMock()
    with ExitStack() as st:
        st.enter_context(patch.object(mlm, "HAS_TRITON", False))
        with pytest.raises(RuntimeError):
            mlm.scatter_permute_lora_indices(idx, idx, 1)
        st.enter_context(patch.object(mlm, "HAS_TRITON", True))
        st.enter_context(patch.object(mlm, "triton", tr, create=True))
        st.enter_context(patch.object(mlm, "get_ascend_device_type", return_value=AscendDeviceType.A2))
        with pytest.raises(NotImplementedError):
            mlm.scatter_permute_lora_indices(idx, idx, 1)
        st.enter_context(patch.object(mlm, "get_ascend_device_type", return_value=AscendDeviceType.A3))
        st.enter_context(patch.object(mlm, "_scatter_permute_lora_indices_kernel", fk, create=True))
        mlm.scatter_permute_lora_indices(_z(4, dtype=i64), _z(4_200_000, dtype=i64), 1)
        assert fk.__getitem__.call_args.args == ((65535,),)


def test_fused_padding_mask_skips_masked_fill_on_a3() -> None:
    """Fused AllGather path forwards raw token slots + is_padding directly without calling masked_fill."""
    w = _punica()
    w._token_lora_indices, w.indices_len = torch.tensor([0, 0, 0, 0], dtype=torch.int64), [4, 0, 0, 0]
    pad = torch.tensor([False, True, False, True], dtype=torch.bool)
    ctx = SimpleNamespace(
        punica_wrapper=w,
        use_ep=True,
        dp_size=1,
        pcp_size=1,
        ep_rank=0,
        local_num_experts=2,
        top_k=1,
        adapter_enabled=torch.tensor([1], dtype=torch.int64),
        w13_lora_a_stacked=(_z(1, 2, 4, 8),),
        w13_lora_b_stacked=(_z(1, 2, 8, 4),),
        precomputed_moe_lora_indices=None,
    )
    captured: dict[str, object] = {}

    def _fake_op(*args):
        captured["token_lora"] = args[2]
        captured["padding_mask"] = args[18]

    fm = "vllm_ascend.lora.fused_moe"
    with ExitStack() as st:
        st.enter_context(
            patch.object(w, "_get_moe_lora_meta_buffer", lambda n, _d: torch.full((n,), -1, dtype=torch.int64))
        )
        st.enter_context(patch(f"{fm}._is_a3_triton_moe_lora_ready", return_value=True))
        st.enter_context(patch(f"{fm}.is_forward_context_available", return_value=True))
        st.enter_context(patch(f"{fm}.get_forward_context", return_value=SimpleNamespace(is_padding=pad)))
        st.enter_context(patch.object(torch.Tensor, "masked_fill", side_effect=AssertionError("MaskedFill called!")))
        st.enter_context(patch.object(torch.ops.vllm, "build_allgather_moe_lora_indices", side_effect=_fake_op))
        fused_moe._recover_ep_allgather_rows(
            ctx, torch.arange(4, dtype=torch.int64), torch.zeros(4, 1, dtype=torch.int64)
        )
    assert captured["token_lora"] is not None and captured["padding_mask"] is pad
    with (
        pytest.raises(ValueError, match="padding_mask must have"),
        patch.object(mlm, "HAS_TRITON", True),
        patch.object(mlm, "get_ascend_device_type", return_value=AscendDeviceType.A3),
    ):
        mlm.build_allgather_moe_lora_indices(
            torch.arange(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.ones(1, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            torch.zeros(4, dtype=torch.int64),
            1,
            0,
            2,
            False,
            False,
            False,
            False,
            None,
            1,
            torch.zeros(2, dtype=torch.float32),
        )


def test_alltoall_padding_a3_boundary_and_packed_parity() -> None:
    torch.manual_seed(0)
    w = _punica()
    w._token_lora_indices, w.indices_len = torch.tensor([0, 0, -1, 1, -1], dtype=torch.long), [5, 0, 0, 0]
    npu_t = MagicMock(spec=torch.Tensor, device=SimpleNamespace(type="npu"), shape=(5,), ndim=1, dtype=torch.long)
    npu_t.numel.return_value, npu_t.is_contiguous.return_value = 5, True
    a3, a2, a5, fm = AscendDeviceType.A3, AscendDeviceType.A2, AscendDeviceType.A5, "vllm_ascend.lora.fused_moe"
    cases = ((a3, True, [0, 0, -1, 1], [-1] * 4), (a2, False, [0, 0, -1], [1, -1]), (a5, False, [0, 0, -1], [1, -1]))
    e0, tk, rp, neg4 = _z(0, dtype=torch.long), _z(2, 2), torch.arange(4), torch.full((4,), -1)
    with patch(f"{fm}.HAS_TRITON", True):
        for dev, exp_ok, r0, r1 in cases:
            with patch(f"{fm}.get_ascend_device_type", return_value=dev):
                assert fused_moe._is_a3_triton_moe_lora_ready(npu_t) is exp_ok
                for rank, exp_slots in ((0, r0), (1, r1)):
                    c = SimpleNamespace(punica_wrapper=w)
                    fused_moe.prepare_lora_indices(c, num_tokens=8, pad_size=0, tp_size=2, tp_rank=rank)
                    assert torch.equal(c.split_lora_indices, torch.tensor(exp_slots))
                ec = SimpleNamespace(split_lora_indices=e0, exchanged_lora_indices=e0)
                fused_moe.preprocess_lora_indices(ec, topk_ids=tk, reversed_permutation_mapping=rp)
                fused_moe.postprocess_lora_indices(ec, reversed_permutation_mapping=rp)
                exp_e = neg4 if dev == a3 else e0
                assert torch.equal(ec.permuted_lora_indices, exp_e) and torch.equal(ec.exchanged_lora_indices, exp_e)

    bf16 = torch.bfloat16
    a_p, b_p = torch.randn(1, 2, 2, 4, 16, dtype=bf16), torch.randn(1, 2, 2, 6, 4, dtype=bf16)
    x, y_p = torch.randn(3, 16, dtype=bf16), torch.randn(3, 12, dtype=bf16)
    y_ref, y_a2, en = y_p.clone(), y_p.clone(), torch.tensor([1])
    kw = {"expert_ids": torch.tensor([0, 1, 0]), "adapter_enabled": en, "token_lora_mapping": torch.tensor([0, -1, 0])}
    a_s, b_s = (a_p[:, :, 0], a_p[:, :, 1]), (b_p[:, :, 0], b_p[:, :, 1])
    a_c, b_c = (a_s[0].contiguous(), a_s[1].contiguous()), (b_s[0].contiguous(), b_s[1].contiguous())
    with patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=a2):
        assert w.add_lora_fused_moe(y_a2, x, a_c, b_c, **kw) is not None
    with ExitStack() as st:
        st.enter_context(patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=a3))
        st.enter_context(patch(f"{fm}.get_ascend_device_type", return_value=a3))
        built = w.add_lora_fused_moe(y_p, x, a_s, b_s, lora_a_packed=a_p, lora_b_packed=b_p, **kw)
        w.add_lora_fused_moe(y_ref, x, a_s, b_s, **kw)
        torch.testing.assert_close(y_p, y_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(y_p, y_a2, atol=2e-2, rtol=2e-2)
        assert built is not None and built[3] == 2 and built[2] is not None and built[2].numel() == 6
        a2a = SimpleNamespace(punica_wrapper=w, local_num_experts=2, adapter_enabled=en, w13_lora_a_stacked=a_c)
        a2a.w13_lora_b_stacked, a2a.precomputed_moe_lora_indices, gl2 = b_c, None, torch.tensor([2, 1])
        for ex, exp_nz in ((torch.zeros(3, dtype=torch.long), True), (torch.full((3,), -1, dtype=torch.long), False)):
            a2a.exchanged_lora_indices, yf = ex, torch.zeros(3, 12, dtype=bf16)
            rf = fused_moe._recover_moe_lora_routing_all2all(a2a, gl2)
            assert a2a.precomputed_moe_lora_indices is None and torch.equal(a2a.exchanged_lora_indices, ex)
            fused_moe.moe_lora_apply_w13(a2a, gate_up_out=yf, hidden_states=x, lora_routing=rf)
            assert bool(torch.count_nonzero(yf) > 0) is exp_nz and a2a.precomputed_moe_lora_indices is not None
