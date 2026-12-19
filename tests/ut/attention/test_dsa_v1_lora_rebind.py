# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.lora.layers import ColumnParallelLinearWithShardedLoRA
from vllm.lora.layers.base import BaseLayerWithLoRA

from tests.ut.base import TestBase
from vllm_ascend.attention.dsa_v1 import AscendDSAImpl, _is_lora_wrapped

DSA_MOD = "vllm_ascend.attention.dsa_v1"


class _StubLoRA(BaseLayerWithLoRA):
    pass


class _StubShardedLoRA(ColumnParallelLinearWithShardedLoRA):
    pass


def _lora_wrapper(delta_fn=None, *, sharded: bool = False, **attrs) -> BaseLayerWithLoRA:
    wrapper = object.__new__(_StubShardedLoRA if sharded else _StubLoRA)
    torch.nn.Module.__init__(wrapper)
    for k, v in dict(
        quant_method=None, gather_output=False, _apply_lora_to_output=delta_fn or (lambda _x, out: out), **attrs
    ).items():
        object.__setattr__(wrapper, k, v)
    return wrapper


def _plain_layer() -> MagicMock:
    layer = MagicMock(quant_method=None, gather_output=False)
    layer.__class__ = MagicMock
    return layer


class TestDsaLoRAProjectionRebind(TestBase):
    PROJECTIONS = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")

    def setUp(self):
        super().setUp()
        p = patch(f"{DSA_MOD}.oproj_tp_enable", return_value=False)
        p.start()
        self.addCleanup(p.stop)

    def _impl(self, n_local_groups=1):
        impl = object.__new__(AscendDSAImpl)
        for name in self.PROJECTIONS:
            setattr(impl, name, _plain_layer())
        impl.cv_wq_a, impl.cv_wkv, impl.cv_wq_b = MagicMock(), MagicMock(), MagicMock()
        impl.n_local_groups, impl.multistream_dsv4_dsa_overlap = n_local_groups, True
        return impl

    def test_rebind_idempotency_and_pcp_overlap_disable(self):
        self.assertFalse(_is_lora_wrapped(_plain_layer()))
        self.assertTrue(_is_lora_wrapped(_lora_wrapper()))
        impl = self._impl()
        impl.pcp_q_projection_overlap = True
        patched = SimpleNamespace(**{n: _lora_wrapper() for n in self.PROJECTIONS})
        impl.sync_projection_layers(patched)
        for n in self.PROJECTIONS:
            self.assertIs(getattr(impl, n), getattr(patched, n))
        for n in ("cv_wq_a", "cv_wkv", "cv_wq_b"):
            self.assertIs(getattr(impl, n).linear, getattr(impl, n.removeprefix("cv_")))
        self.assertFalse(impl.pcp_q_projection_overlap)
        cv_refs = [getattr(impl, n) for n in ("cv_wq_a", "cv_wkv", "cv_wq_b")]
        impl.sync_projection_layers(patched)
        self.assertEqual([getattr(impl, n) for n in ("cv_wq_a", "cv_wkv", "cv_wq_b")], cv_refs)

    def test_wo_a_delta_skip_small_m_and_runtime_guards(self):
        x, out = torch.zeros(4, 2, 8), torch.zeros(4, 2, 8)
        self.assertIs(self._impl()._add_wo_a_lora_delta(x, out), out)
        impl_idle = self._impl(n_local_groups=2)
        impl_idle.wo_a = _lora_wrapper(punica_wrapper=SimpleNamespace(no_lora=True))
        with patch(f"{DSA_MOD}.oproj_tp_enable", return_value=True):
            self.assertIs(impl_idle._add_wo_a_lora_delta(x, out), out)

        # A wq_a-only adapter activates the batch (no_lora=False) while wo_a has no loaded slot.
        impl_wq_only = self._impl(n_local_groups=2)
        impl_wq_only.wo_a = _lora_wrapper(
            punica_wrapper=SimpleNamespace(no_lora=False, active_lora_slots={0}),
            _lora_slots=set(),
        )
        self.assertIs(impl_wq_only._add_wo_a_lora_delta(x, out), out)
        impl_wq_only.wo_a._lora_slots = {1}
        self.assertIs(impl_wq_only._add_wo_a_lora_delta(x, out), out)

        small_impl = self._impl(n_local_groups=1)
        small_impl.support_fp8_attention = False
        small_impl.wo_a = _lora_wrapper(
            lambda _xi, oi: oi + 2.0,
            punica_wrapper=SimpleNamespace(no_lora=False),
            weight=torch.ones(1, 8, 6),
            weight_scale=None,
        )
        torch.testing.assert_close(small_impl._wo_a_bmm(torch.ones(4, 1, 8)), torch.full((4, 1, 6), 10.0))

        for n_g, otp, sharded, msg in (
            (2, False, False, "n_local_groups"),
            (1, True, False, "o_proj TP"),
            (1, False, True, "fully-sharded-loras"),
        ):
            bad = self._impl(n_local_groups=n_g)
            bad.wo_a = _lora_wrapper(sharded=sharded, punica_wrapper=SimpleNamespace(no_lora=False))
            with (
                patch(f"{DSA_MOD}.oproj_tp_enable", return_value=otp),
                self.assertRaisesRegex(NotImplementedError, msg),
            ):
                bad._add_wo_a_lora_delta(x, out)

    def test_prolog_lora_disables_overlap_w8a8_prequant_and_wo_b_bypass(self):
        from vllm_ascend.quantization.methods.w8a8 import AscendW8A8DynamicLinearMethod

        impl = self._impl()
        self.assertTrue(not impl._prolog_uses_lora() and impl._dsv4_overlap_enabled())
        impl.indexer = SimpleNamespace(wq_b=_lora_wrapper())
        self.assertTrue(impl._prolog_uses_lora() and not impl._dsv4_overlap_enabled())

        impl.wq_a = MagicMock(return_value=torch.ones(2, 8, dtype=torch.bfloat16), quant_method=None)
        impl.wkv = MagicMock(quant_method=None)
        impl.wq_b = MagicMock(
            return_value=torch.ones(2, 16, dtype=torch.bfloat16),
            quant_method=SimpleNamespace(quant_method=object.__new__(AscendW8A8DynamicLinearMethod)),
        )
        impl.q_norm = MagicMock(side_effect=lambda t: t + 1.0)
        impl.__dict__.update(
            eps=1e-6, n_local_heads=2, head_dim=8, nope_head_dim=4, q_norm_without_weight=False, rope_head_dim=4
        )
        fake_c = SimpleNamespace(
            npu_rms_norm_dynamic_quant=MagicMock(side_effect=AssertionError("must not pre-quantize qr")),
            inplace_partial_rotary_mul=MagicMock(),
        )
        with (
            patch(f"{DSA_MOD}.DeviceOperator.apply_dsa_q_rms", side_effect=lambda q, *_: q),
            patch.object(torch.ops, "_C_ascend", fake_c, create=True),
        ):
            q, qr, qr_scale = impl._mla_prolog_single_stream(
                torch.ones(2, 8, dtype=torch.bfloat16),
                torch.ones(2, 4, dtype=torch.bfloat16),
                torch.zeros(2, 4, dtype=torch.bfloat16),
                swa_kv_cache=None,
                slot_mapping=None,
                write_swa_cache=False,
            )
        fake_c.npu_rms_norm_dynamic_quant.assert_not_called()
        self.assertEqual((qr_scale, qr.dtype, tuple(q.shape)), (None, torch.bfloat16, (2, 2, 8)))

        wo_b = _lora_wrapper(
            custom_op=SimpleNamespace(apply_into=MagicMock(side_effect=AssertionError("must not bypass"))),
            forward=MagicMock(side_effect=lambda t: t + 3.0),
        )
        impl_b = self._impl(n_local_groups=1)
        impl_b.wo_b, impl_b._wo_a_bmm = wo_b, MagicMock(side_effect=lambda t: t)
        self.assertFalse(impl_b._can_bypass_module_call(wo_b))
        torch.testing.assert_close(
            impl_b._forward_o_proj(torch.ones(2, 1, 4), torch.zeros(2, 4)), torch.full((2, 4), 4.0)
        )
        wo_b.custom_op.apply_into.assert_not_called()
