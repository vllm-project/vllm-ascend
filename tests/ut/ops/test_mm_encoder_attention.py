from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from vllm.config import CompilationConfig, VllmConfig
from vllm.config.vllm import get_cached_compilation_config
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from tests.ut.base import TestBase
from vllm_ascend.ops.mm_encoder_attention import (
    MAX_PAD_SIZE,
    SWA_INT_MAX,
    AscendMMEncoderAttention,
)
from vllm_ascend.worker import encoder_acl_graph
from vllm_ascend.worker.encoder_acl_graph import (
    get_encoder_graph_params,
    set_encoder_forward_context,
    set_encoder_graph_params,
)


class FIAMockMixin(TestBase):
    captured: dict[str, Any]

    def _install_vllm_config_mock(self):
        mock_vllm_config = MagicMock(spec=VllmConfig)
        mock_vllm_config.compilation_config = CompilationConfig()
        patcher = patch(
            "vllm.config.vllm.get_current_vllm_config",
            return_value=mock_vllm_config,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        get_cached_compilation_config.cache_clear()
        self.addCleanup(get_cached_compilation_config.cache_clear)

    def _make_layer(self, num_heads=4, num_kv_heads=4, head_size=72, scale=None):
        return AscendMMEncoderAttention(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
        )

    def _capture_fia_kwargs(self, mode, kwargs):
        self.captured = {
            "mode": mode,
            "q_shape": kwargs["query"].shape,
            "key": kwargs["key"],
            "value": kwargs["value"],
            "key_shape": kwargs["key"].shape,
            "value_shape": kwargs["value"].shape,
            "input_layout": kwargs["input_layout"],
            "actual_seq_lengths": kwargs["actual_seq_lengths"],
            "actual_seq_lengths_kv": kwargs["actual_seq_lengths_kv"],
            "num_key_value_heads": kwargs["num_key_value_heads"],
            "num_heads": kwargs["num_heads"],
            "atten_mask": kwargs["atten_mask"],
            "block_table": kwargs["block_table"],
            "sparse_mode": kwargs["sparse_mode"],
            "pre_tokens": kwargs["pre_tokens"],
            "next_tokens": kwargs["next_tokens"],
            "scale": kwargs["scale"],
        }

    @staticmethod
    def _reference_tnd_attention(kwargs):
        query = kwargs["query"]
        key = kwargs["key"]
        value = kwargs["value"]
        num_heads = kwargs["num_heads"]
        num_kv_heads = kwargs["num_key_value_heads"]
        if kwargs["input_layout"] != "TND":
            raise AssertionError("expected TND FIA input")
        if kwargs["sparse_mode"] != 0 or kwargs["atten_mask"] is not None or kwargs["block_table"] is not None:
            raise AssertionError("expected non-causal FIA without mask or paging")
        if kwargs["pre_tokens"] != SWA_INT_MAX or kwargs["next_tokens"] != SWA_INT_MAX:
            raise AssertionError("expected full non-causal attention range")
        if query.shape[1] != num_heads:
            raise AssertionError(f"FIA got {query.shape[1]} query heads but num_heads={num_heads}")
        if key.shape != value.shape or key.shape[0] != query.shape[0] or key.shape[2] != query.shape[2]:
            raise AssertionError(f"unexpected Q/K/V shapes: {query.shape}, {key.shape}, {value.shape}")
        if key.shape[1] != num_kv_heads:
            raise AssertionError(f"FIA got {key.shape[1]} KV heads but num_key_value_heads={num_kv_heads}")
        if not key.is_contiguous() or not value.is_contiguous():
            raise AssertionError("FIA requires contiguous key and value")
        output = torch.zeros_like(query)
        q_start = 0
        kv_start = 0
        for q_end, kv_end in zip(kwargs["actual_seq_lengths"], kwargs["actual_seq_lengths_kv"], strict=True):
            if q_end > q_start:
                q = query[q_start:q_end].transpose(0, 1).unsqueeze(0)
                k = key[kv_start:kv_end].transpose(0, 1).unsqueeze(0)
                v = value[kv_start:kv_end].transpose(0, 1).unsqueeze(0)
                segment = torch.nn.functional.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    dropout_p=0.0,
                    is_causal=False,
                    scale=kwargs["scale"],
                    enable_gqa=num_heads > num_kv_heads,
                )
                output[q_start:q_end] = segment.squeeze(0).transpose(0, 1)
            q_start = q_end
            kv_start = kv_end
        return output

    @staticmethod
    def _sdpa_reference(query, key, value, cu_seqlens, scale):
        bsz, q_len, num_heads, head_size = query.shape
        num_kv_heads = key.shape[2]
        endpoints = cu_seqlens.tolist()[1:]
        expected = FIAMockMixin._reference_tnd_attention(
            {
                "query": query.reshape(bsz * q_len, num_heads, head_size),
                "key": key.reshape(bsz * q_len, num_kv_heads, head_size),
                "value": value.reshape(bsz * q_len, num_kv_heads, head_size),
                "num_heads": num_heads,
                "num_key_value_heads": num_kv_heads,
                "input_layout": "TND",
                "sparse_mode": 0,
                "atten_mask": None,
                "block_table": None,
                "pre_tokens": SWA_INT_MAX,
                "next_tokens": SWA_INT_MAX,
                "scale": scale,
                "actual_seq_lengths": endpoints,
                "actual_seq_lengths_kv": endpoints,
            }
        )
        return expected.reshape(bsz, q_len, num_heads, head_size)

    def _fake_fia(self, **kwargs):
        self._capture_fia_kwargs("functional", kwargs)
        if getattr(self, "reference_fia", False):
            return self._reference_tnd_attention(kwargs), None
        return torch.zeros_like(kwargs["query"]), None

    def _fake_fia_out(self, *, workspace, out, **kwargs):
        self._capture_fia_kwargs("out", kwargs)
        self.captured["softmax_lse"] = out[1]
        if getattr(self, "reference_fia", False):
            out[0].copy_(self._reference_tnd_attention(kwargs))
        else:
            out[0].zero_()

    def _fake_workspace(self, **kwargs):
        self.workspace_calls.append(kwargs)
        return torch.zeros(1)

    def _install_fia_mocks(self, *, capture: bool):
        self.captured = {}
        self.workspace_calls = []
        self.reference_fia = False
        mock_fia = MagicMock(side_effect=self._fake_fia)
        mock_fia.out = self._fake_fia_out

        patch_targets: list[tuple[str, Any]] = [
            (
                "vllm_ascend.ops.mm_encoder_attention.torch_npu.npu_fused_infer_attention_score",
                mock_fia,
            ),
            (
                "vllm_ascend.ops.mm_encoder_attention.torch_npu._npu_fused_infer_attention_score_get_max_workspace",
                MagicMock(side_effect=self._fake_workspace),
            ),
        ]
        if capture:
            self.mock_graph_begin = MagicMock()
            self.mock_graph_end = MagicMock(return_value=42)
            mock_event = MagicMock()
            patch_targets.extend(
                [
                    (
                        "vllm_ascend.ops.mm_encoder_attention.weak_ref_tensors",
                        lambda tensors: tensors,
                    ),
                    (
                        "vllm_ascend.ops.mm_encoder_attention.torch_npu.npu.current_stream",
                        MagicMock(return_value=MagicMock()),
                    ),
                    (
                        "vllm_ascend.ops.mm_encoder_attention.torch.npu.ExternalEvent",
                        MagicMock(return_value=mock_event),
                    ),
                    (
                        "vllm_ascend.ops.mm_encoder_attention.torch.npu.graph_task_group_begin",
                        self.mock_graph_begin,
                    ),
                    (
                        "vllm_ascend.ops.mm_encoder_attention.torch.npu.graph_task_group_end",
                        self.mock_graph_end,
                    ),
                ]
            )

        for target, replacement in patch_targets:
            patcher = patch(target, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)


class TestAscendMMEncoderAttentionEager(FIAMockMixin):
    def setUp(self):
        self._install_vllm_config_mock()
        self._install_fia_mocks(capture=False)

    def test_cpu_metadata_factory_and_eager_fia(self):
        # Exercise the upstream OOT dispatch too: calling only the Ascend
        # override would miss an accidental fallback to async_tensor_h2d.
        boundaries = np.array([0, 3, 10, 12], dtype=np.int32)
        with (
            patch(
                "vllm.model_executor.layers.attention.mm_encoder_attention.maybe_get_oot_by_class",
                return_value=AscendMMEncoderAttention,
            ),
            patch(
                "vllm.model_executor.layers.attention.mm_encoder_attention.async_tensor_h2d",
                side_effect=AssertionError("FIA sequence metadata must stay on CPU"),
            ),
        ):
            cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
                AttentionBackendEnum.TORCH_SDPA, boundaries, 1152, 4, torch.device("meta")
            )
        self.assertEqual(cu_seqlens.device.type, "cpu")
        self.assertEqual(cu_seqlens.dtype, torch.int32)
        boundaries[1] = 99
        self.assertEqual(cu_seqlens.tolist(), [0, 3, 10, 12])
        layer = self._make_layer(head_size=72)
        query = torch.randn(1, 12, 4, 72)
        layer.forward_oot(query, query, query, cu_seqlens=cu_seqlens)
        self.assertEqual(self.captured["actual_seq_lengths"], [3, 10, 12])

    def test_cpu_metadata_accepts_none_and_copies_tensor(self):
        backend = AttentionBackendEnum.TORCH_SDPA
        device = torch.device("meta")
        self.assertIsNone(AscendMMEncoderAttention.maybe_recompute_cu_seqlens(backend, None, 1152, 4, device))
        boundaries = torch.tensor([0, 4, 8], dtype=torch.int32)
        result = AscendMMEncoderAttention.maybe_recompute_cu_seqlens(backend, boundaries, 1152, 4, device)
        boundaries[1] = 7
        torch.testing.assert_close(result, torch.tensor([0, 4, 8], dtype=torch.int32))

    def test_cpu_metadata_preserves_empty_and_padded_boundaries(self):
        for endpoints in ([], [0], [0, 4, 8, 8]):
            with self.subTest(endpoints=endpoints):
                result = AscendMMEncoderAttention.maybe_recompute_cu_seqlens(
                    AttentionBackendEnum.TORCH_SDPA,
                    np.array(endpoints, dtype=np.int32),
                    1152,
                    4,
                    torch.device("meta"),
                )
                self.assertEqual(result.device.type, "cpu")
                self.assertEqual(result.tolist(), endpoints)

    def test_forward_oot_basic(self):
        layer = self._make_layer(num_heads=4, num_kv_heads=4, head_size=128)
        bsz, q_len = 2, 4
        query = torch.randn(bsz, q_len, layer.num_heads * layer.head_size)
        key = query.clone()
        value = query.clone()
        cu_seqlens = torch.arange(0, (bsz + 1) * q_len, step=q_len, dtype=torch.int32)

        out = layer.forward_oot(query, key, value, cu_seqlens=cu_seqlens)

        self.assertEqual(out.shape, (bsz, q_len, layer.num_heads * layer.head_size))
        self.assertEqual(self.captured["mode"], "functional")
        self.assertEqual(self.captured["input_layout"], "TND")

    def test_forward_oot_seqlens(self):
        layer = self._make_layer(num_heads=4, num_kv_heads=4, head_size=72)
        seq_lens = [3, 7, 2]
        cu_seqlens = torch.tensor([0, 3, 10, 12], dtype=torch.int32, device="cpu")
        max_q_len = max(seq_lens)
        query = torch.randn(len(seq_lens), max_q_len, layer.num_heads, 72, dtype=torch.bfloat16)
        key = torch.randn_like(query)
        value = torch.randn_like(query)

        out = layer.forward_oot(query, key, value, cu_seqlens=cu_seqlens)

        self.assertEqual(out.shape, query.shape)
        self.assertEqual(self.captured["actual_seq_lengths"], [3, 10, 12])
        self.assertEqual(self.captured["q_shape"], (len(seq_lens) * max_q_len, 4, MAX_PAD_SIZE))

    def test_forward_oot_gqa_matches_sdpa_reference(self):
        num_heads = 8
        head_size = 72
        seq_lens = [3, 7, 2]
        max_q_len = max(seq_lens)
        bsz = len(seq_lens)
        cu_seqlens = torch.tensor([0, 3, 10, 12], dtype=torch.int32)
        self.reference_fia = True

        for num_kv_heads in (8, 4, 2, 1):
            with self.subTest(num_heads=num_heads, num_kv_heads=num_kv_heads):
                layer = self._make_layer(num_heads=num_heads, num_kv_heads=num_kv_heads, head_size=head_size)
                query = torch.randn(bsz, max_q_len, num_heads, head_size)
                key = torch.randn(bsz, max_q_len, num_kv_heads, head_size)
                value = torch.randn(bsz, max_q_len, num_kv_heads, head_size)
                expected = self._sdpa_reference(query, key, value, cu_seqlens, scale=layer.scale)

                out = layer.forward_oot(query, key, value, cu_seqlens=cu_seqlens)

                torch.testing.assert_close(out, expected)
                self.assertEqual(out.shape, query.shape)
                self.assertEqual(self.captured["input_layout"], "TND")
                self.assertEqual(self.captured["actual_seq_lengths"], [3, 10, 12])
                self.assertEqual(self.captured["actual_seq_lengths_kv"], [3, 10, 12])
                self.assertEqual(self.captured["num_key_value_heads"], num_kv_heads)
                self.assertEqual(self.captured["key_shape"], (bsz * max_q_len, num_kv_heads, MAX_PAD_SIZE))
                self.assertEqual(self.captured["value_shape"], (bsz * max_q_len, num_kv_heads, MAX_PAD_SIZE))
                self.assertTrue(self.captured["key"].is_contiguous())
                self.assertTrue(self.captured["value"].is_contiguous())


class TestAscendMMEncoderAttentionCapture(FIAMockMixin):
    def setUp(self):
        self._install_vllm_config_mock()
        set_encoder_graph_params([2048])
        self._install_fia_mocks(capture=True)

    def tearDown(self):
        encoder_acl_graph._encoder_graph_params = None
        encoder_acl_graph._reset_encoder_forward_context()

    def test_forward_oot_basic(self):
        layer = self._make_layer(num_heads=4, num_kv_heads=4, head_size=72)
        bsz, q_len = 2, 4
        query = torch.randn(bsz, q_len, layer.num_heads, 72, dtype=torch.bfloat16)
        key = torch.randn_like(query)
        value = torch.randn_like(query)
        cu_seqlens = torch.arange(0, (bsz + 1) * q_len, step=q_len, dtype=torch.int32)

        with set_encoder_forward_context(2048, True):
            layer.forward_oot(query, key, value, cu_seqlens=cu_seqlens)

        params = get_encoder_graph_params()
        self.assertIsNotNone(params)
        self.assertEqual(len(params.attn_params[("default", 2048)]), 1)
        self.assertEqual(len(params.handles[("default", 2048)]), 1)
        self.assertEqual(self.captured["mode"], "out")
        self.mock_graph_begin.assert_called_once()
        self.mock_graph_end.assert_called_once()

    def test_capture_gqa_graph_params_match_actual_kv_heads(self):
        num_heads = 8
        head_size = 72
        bsz, q_len = 3, 7
        cu_seqlens = torch.arange(0, (bsz + 1) * q_len, step=q_len, dtype=torch.int32)
        self.reference_fia = True

        for num_kv_heads in (8, 4, 2, 1):
            with self.subTest(num_heads=num_heads, num_kv_heads=num_kv_heads):
                set_encoder_graph_params([2048])
                self.workspace_calls.clear()
                layer = self._make_layer(num_heads=num_heads, num_kv_heads=num_kv_heads, head_size=head_size)
                query = torch.randn(bsz, q_len, num_heads, head_size)
                key = torch.randn(bsz, q_len, num_kv_heads, head_size)
                value = torch.randn(bsz, q_len, num_kv_heads, head_size)
                expected = self._sdpa_reference(query, key, value, cu_seqlens, scale=layer.scale)

                with set_encoder_forward_context(2048, True):
                    out = layer.forward_oot(query, key, value, cu_seqlens=cu_seqlens)

                torch.testing.assert_close(out, expected)
                self.assertEqual(self.captured["mode"], "out")
                self.assertEqual(self.captured["input_layout"], "TND")
                self.assertEqual(self.captured["actual_seq_lengths"], [7, 14, 21])
                self.assertEqual(self.captured["actual_seq_lengths_kv"], [7, 14, 21])
                self.assertEqual(self.captured["num_key_value_heads"], num_kv_heads)
                self.assertEqual(self.captured["num_heads"], num_heads)
                self.assertEqual(self.captured["key_shape"], (bsz * q_len, num_kv_heads, MAX_PAD_SIZE))
                self.assertEqual(self.captured["value_shape"], (bsz * q_len, num_kv_heads, MAX_PAD_SIZE))
                self.assertTrue(self.captured["key"].is_contiguous())
                self.assertTrue(self.captured["value"].is_contiguous())

                self.assertEqual(len(self.workspace_calls), 1)
                workspace_call = self.workspace_calls[0]
                self.assertEqual(workspace_call["input_layout"], "TND")
                self.assertEqual(workspace_call["actual_seq_lengths"], [7, 14, 21])
                self.assertEqual(workspace_call["num_key_value_heads"], num_kv_heads)
                self.assertEqual(workspace_call["key"].shape, (bsz * q_len, num_kv_heads, MAX_PAD_SIZE))
                self.assertTrue(workspace_call["key"].is_contiguous())
                self.assertTrue(workspace_call["value"].is_contiguous())

                params = get_encoder_graph_params()
                self.assertIsNotNone(params)
                self.assertEqual(len(params.handles[("default", 2048)]), 1)
                packed = params.attn_params[("default", 2048)][0]
                self.assertEqual(packed[6], num_kv_heads)
                self.assertEqual(packed[7], num_heads)
                self.assertEqual(packed[1].shape, (bsz * q_len, num_kv_heads, MAX_PAD_SIZE))
                self.assertEqual(packed[2].shape, (bsz * q_len, num_kv_heads, MAX_PAD_SIZE))

    def test_capture_state_isolated_by_path(self):
        set_encoder_graph_params({"global": [2048], "local": [2048]})
        layer = self._make_layer(num_heads=4, num_kv_heads=4, head_size=72)
        query = torch.randn(2, 4, layer.num_heads, 72, dtype=torch.bfloat16)
        cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32)

        for path in ("global", "local"):
            with set_encoder_forward_context(2048, True, path=path):
                layer.forward_oot(query, query, query, cu_seqlens=cu_seqlens)

        params = get_encoder_graph_params()
        self.assertIsNotNone(params)
        self.assertEqual(len(params.handles[("global", 2048)]), 1)
        self.assertEqual(len(params.handles[("local", 2048)]), 1)
        self.assertIsNot(params.events[("global", 2048)], params.events[("local", 2048)])

    def test_capture_retains_the_contiguous_fia_inputs(self):
        layer = self._make_layer(num_heads=4, num_kv_heads=4, head_size=72)
        query = torch.randn(8, 4, 72, dtype=torch.bfloat16)
        key = torch.randn(8, 4, 72, 2, dtype=torch.bfloat16)[..., 0]
        value = torch.randn(8, 4, 72, 2, dtype=torch.bfloat16)[..., 0]
        self.assertFalse(key.is_contiguous())
        self.assertFalse(value.is_contiguous())

        with set_encoder_forward_context(2048, True):
            layer._forward_capture_fia(
                query,
                key,
                value,
                cu_seqlens=torch.tensor([0, 4, 8], dtype=torch.int32),
                is_reshaped=False,
                bsz=2,
                q_len=4,
            )

        params = get_encoder_graph_params()
        packed = params.attn_params[("default", 2048)][0]
        captured_key = self.captured["key"]
        captured_value = self.captured["value"]
        self.assertTrue(captured_key.is_contiguous())
        self.assertTrue(captured_value.is_contiguous())
        self.assertEqual(packed[1].data_ptr(), captured_key.data_ptr())
        self.assertEqual(packed[2].data_ptr(), captured_value.data_ptr())

    def test_forward_oot_seqlens(self):
        layer = self._make_layer(num_heads=4, num_kv_heads=4, head_size=72)
        seq_lens = [3, 7, 2]
        cu_seqlens = torch.tensor([0, 3, 10, 12], dtype=torch.int32, device="cpu")
        max_q_len = max(seq_lens)
        query = torch.randn(len(seq_lens), max_q_len, layer.num_heads, 72, dtype=torch.bfloat16)
        key = torch.randn_like(query)
        value = torch.randn_like(query)

        captured_lengths: list[Any] = []

        def capture_workspace(**kwargs):
            captured_lengths.append(kwargs.get("actual_seq_lengths"))
            return torch.zeros(1)

        with (
            patch(
                "vllm_ascend.ops.mm_encoder_attention.torch_npu._npu_fused_infer_attention_score_get_max_workspace",
                side_effect=capture_workspace,
            ),
            set_encoder_forward_context(2048, True),
        ):
            layer.forward_oot(query, key, value, cu_seqlens=cu_seqlens)

        self.assertEqual(captured_lengths[-1], [7, 14, 21])
