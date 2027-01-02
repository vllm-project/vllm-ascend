# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.models.minimax_m3 import dspark_kv
from vllm_ascend.models.minimax_m3 import minimax_m3_dspark as adapter


def _projection(weight, *, merged=False):
    scheme = SimpleNamespace(group_size=32, dynamic_mx_quant_scale_alg=0)
    proj = Mock(
        input_size=64,
        disable_tp=merged,
        return_bias=not merged,
        gather_output=False,
        bias=None,
        custom_op=None,
        quant_method=SimpleNamespace(quant_method=scheme),
        _already_called_process_weights_after_loading=True,
        _mxfp8_gmm_nz_layout=False,
        mxfp8_tp_padding=(0, 0),
        weight=weight.to(torch.float8_e4m3fn),
        weight_scale=torch.full((1, weight.shape[1], 2), 127, dtype=torch.uint8),
    )

    def project(x):
        # CPU reference for two 32-element groups with E8M0 scales.
        scales = torch.exp2(proj.weight_scale[0].T.float() - 127).repeat_interleave(32, dim=0)
        out = (x.float() @ (proj.weight.float() * scales)).bfloat16()
        return out if merged else (out, None)

    proj.side_effect = project
    return proj


class TestDSparkKV(TestCase):
    def setUp(self):
        for override in (
            patch.object(dspark_kv, "_is_native_mxfp8", return_value=True),
            patch.object(adapter, "PREFILL_ROWS", 3),
        ):
            override.start()
            self.addCleanup(override.stop)
        self.states = torch.arange(192).reshape(3, 64).bfloat16()
        self.positions = torch.arange(6)[::2]
        self.slots = [torch.arange(3, dtype=torch.int32) + i * 3 for i in range(5)]
        self.rope = Mock(
            head_size=4,
            rotary_dim=2,
            is_neox_style=True,
            cos_sin_cache=torch.ones(8, 2, dtype=torch.bfloat16),
            side_effect=lambda pos, keys, _: (keys + pos[:, None], None),
        )
        # Each K/V column selects a distinct signed input feature. Q is unused.
        columns = torch.cat([torch.eye(64), -torch.eye(64)[:, :16]], dim=1)
        self.merged = _projection(columns, merged=True)
        self.attns = [
            SimpleNamespace(
                num_kv_heads=2,
                head_dim=4,
                q_size=16,
                kv_size=8,
                qkv_proj=_projection(torch.cat([torch.zeros(64, 16), kv], dim=1)),
                k_norm=lambda x, i=i: x * (i + 1),
                rotary_emb=self.rope,
                attn=SimpleNamespace(impl=Mock(), kv_cache=object()),
            )
            for i, kv in enumerate(columns.split(16, dim=1))
        ]
        self.model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=a) for a in self.attns],
            hidden_norm=lambda x: x + 1,
            quant_config=object(),
            _full_pp_prefill=True,
            _can_build_dspark_kv=True,
            _context_kv_proj=self.merged,
            _context_kv_offsets=[0, 16, 32, 48, 64, 80],
        )
        adapter.MiniMaxFlashDSparkModel._build_fused_kv_buffers(self.model)
        self.assertIsNotNone(self.model._dspark_kv)

    def _store(self, slots):
        adapter.MiniMaxFlashDSparkModel.precompute_and_store_context_kv(self.model, self.states, self.positions, slots)

    def test_full_prefill_matches_layerwise_fallback(self):
        self.model._full_pp_prefill = False
        self._store(self.slots)
        reference = []
        self.merged.assert_not_called()
        for attn in self.attns:
            attn.qkv_proj.assert_called_once()
            update = attn.attn.impl.do_kv_cache_update
            update.assert_called_once()
            reference.append(update.call_args.args[1:3])
            update.reset_mock()
            attn.qkv_proj.reset_mock()
        self.rope.reset_mock()

        self.model._full_pp_prefill = True
        self._store(self.slots)
        self.merged.assert_called_once()
        torch.testing.assert_close(self.merged.call_args.args[0], self.states + 1)
        self.rope.assert_called_once()
        self.assertTrue(self.rope.call_args.args[0].is_contiguous())
        for i, attn in enumerate(self.attns):
            attn.qkv_proj.assert_not_called()
            update = attn.attn.impl.do_kv_cache_update
            update.assert_called_once()
            inner, key, value, cache, slots = update.call_args.args
            self.assertIs(inner, attn.attn)
            self.assertIs(cache, attn.attn.kv_cache)
            self.assertIs(slots, self.slots[i])
            torch.testing.assert_close((key, value), reference[i], atol=0, rtol=0)

    def test_short_batch_uses_layerwise_projection(self):
        self.states, self.positions = self.states[:2], self.positions[:2]
        self._store(self.slots[0][:2])
        self.merged.assert_not_called()
        for attn in self.attns:
            attn.qkv_proj.assert_called_once()
            attn.attn.impl.do_kv_cache_update.assert_called_once()

    def test_incomplete_mapping_fails_before_writing_but_none_skips_only_one_layer(self):
        with self.assertRaisesRegex(ValueError, "slot mapping"):
            self._store(self.slots[:-1])
        for attn in self.attns:
            attn.attn.impl.do_kv_cache_update.assert_not_called()
        self.slots[-1] = None
        self._store(self.slots)
        self.merged.assert_not_called()
        for attn in self.attns[:-1]:
            attn.attn.impl.do_kv_cache_update.assert_called_once()
        self.attns[-1].attn.impl.do_kv_cache_update.assert_not_called()

    def test_rejects_tp_padding_at_post_load(self):
        self.attns[-1].qkv_proj.mxfp8_tp_padding = (0, 16)
        adapter.MiniMaxFlashDSparkModel._build_fused_kv_buffers(self.model)
        self.assertIsNone(self.model._dspark_kv)

    def test_scale_change_invalidates_projection_before_any_write(self):
        self.attns[2].qkv_proj.weight_scale.fill_(128)
        args = self.model, self.states, self.positions, self.slots[0]
        self.assertFalse(dspark_kv.try_store_dspark_kv(*args, is_full_batch=True))
        self.assertIsNone(self.model._dspark_kv)
        self.merged.assert_not_called()
        for attn in self.attns:
            attn.attn.impl.do_kv_cache_update.assert_not_called()

        self.merged.weight_scale[:, 32:48].fill_(128)
        adapter.MiniMaxFlashDSparkModel._build_fused_kv_buffers(self.model)
        self._store(self.slots[0])
        self.merged.assert_called_once()
        for attn in self.attns:
            update = attn.attn.impl.do_kv_cache_update
            update.assert_called_once()
            self.assertIs(update.call_args.args[-1], self.slots[0])
        values = self.attns[2].attn.impl.do_kv_cache_update.call_args.args[2]
        torch.testing.assert_close(values.flatten(1), (self.states[:, 40:48] + 1) * 2)
