# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from vllm_ascend.models.minimax_m3 import dspark_kv


def _projection(width):
    scheme = SimpleNamespace(group_size=32, dynamic_mx_quant_scale_alg=0)
    return Mock(
        input_size=64,
        disable_tp=True,
        return_bias=False,
        gather_output=False,
        bias=None,
        custom_op=None,
        quant_method=SimpleNamespace(quant_method=scheme),
        _already_called_process_weights_after_loading=True,
        _mxfp8_gmm_nz_layout=False,
        mxfp8_tp_padding=(0, 0),
        weight=torch.empty(64, width, dtype=torch.float8_e4m3fn),
        weight_scale=torch.zeros(1, width, 2, dtype=torch.uint8),
    )


class TestDSparkKV(TestCase):
    def setUp(self):
        native = patch.object(dspark_kv, "_is_native_mxfp8", return_value=True)
        native.start()
        self.addCleanup(native.stop)
        self.states = torch.ones(3, 64, dtype=torch.bfloat16)
        self.positions = torch.arange(6)[::2]
        self.slots = [torch.arange(3, dtype=torch.int32) + i * 3 for i in range(5)]
        self.rope = Mock(
            head_size=4,
            rotary_dim=2,
            is_neox_style=True,
            cos_sin_cache=torch.ones(8, 2, dtype=torch.bfloat16),
            side_effect=lambda pos, keys, _: (keys + pos[:, None], None),
        )
        self.merged = _projection(80)
        self.merged.return_value = torch.arange(240, dtype=torch.bfloat16).reshape(3, 80)
        self.attns = [
            SimpleNamespace(
                num_kv_heads=2,
                head_dim=4,
                q_size=16,
                kv_size=8,
                qkv_proj=_projection(32),
                k_norm=lambda x, i=i: x - i,
                rotary_emb=self.rope,
                attn=SimpleNamespace(impl=Mock(), kv_cache=object()),
            )
            for i in range(5)
        ]
        self.model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=a) for a in self.attns],
            quant_config=object(),
            _can_build_dspark_kv=True,
            _context_kv_proj=self.merged,
            _context_kv_offsets=[0, 16, 32, 48, 64, 80],
        )
        self.model._dspark_kv = dspark_kv.build_dspark_kv(self.model)

    def test_single_projection_and_rope_preserve_each_layers_keys_values_and_slots(self):
        self.assertTrue(
            dspark_kv.try_store_dspark_kv(self.model, self.states, self.positions, self.slots, is_full_batch=True)
        )
        self.merged.assert_called_once_with(self.states)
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
            raw = self.merged.return_value[:, i * 16 : (i + 1) * 16]
            torch.testing.assert_close(key, (raw[:, :8] - i + self.positions[:, None]).reshape(3, 2, 4))
            torch.testing.assert_close(value, raw[:, 8:].reshape(3, 2, 4))

    def test_declines_padding_missing_last_slot_and_incompatible_layout_before_writing(self):
        for full, slots in [(False, self.slots), (True, [*self.slots[:-1], None])]:
            self.assertFalse(
                dspark_kv.try_store_dspark_kv(self.model, self.states, self.positions, slots, is_full_batch=full)
            )
        self.attns[-1].qkv_proj.mxfp8_tp_padding = (0, 16)
        self.assertIsNone(dspark_kv.build_dspark_kv(self.model))
        self.merged.assert_not_called()
        for attn in self.attns:
            attn.attn.impl.do_kv_cache_update.assert_not_called()

    def test_in_place_scale_update_requires_fresh_post_load_validation(self):
        self.attns[2].qkv_proj.weight_scale.fill_(127)
        args = self.model, self.states, self.positions, self.slots[0]
        self.assertFalse(dspark_kv.try_store_dspark_kv(*args, is_full_batch=True))
        self.merged.assert_not_called()
        self.merged.weight_scale[:, 32:48].fill_(127)
        self.model._dspark_kv = dspark_kv.build_dspark_kv(self.model)
        self.assertTrue(dspark_kv.try_store_dspark_kv(*args, is_full_batch=True))
        for attn in self.attns:
            self.assertIs(attn.attn.impl.do_kv_cache_update.call_args.args[-1], self.slots[0])
