from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from vllm.config import CompilationConfig, VllmConfig
from vllm.config.vllm import get_cached_compilation_config
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from tests.ut.base import TestBase
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.mm_encoder_attention import (
    MAX_PAD_SIZE,
    NATIVE_D72_MAX_SEQ_LEN,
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

    def _make_d72_layer(self, *, enabled=True, device=AscendDeviceType.A5):
        with (
            patch("vllm_ascend.ops.mm_encoder_attention.get_ascend_config") as config,
            patch(
                "vllm_ascend.ops.mm_encoder_attention.get_current_hardware_profile",
                return_value=get_hardware_profile(device),
            ),
        ):
            config.return_value.enable_mm_encoder_native_head_size = enabled
            return self._make_layer(num_heads=16, num_kv_heads=16, scale=72**-0.5)

    def _fake_fia(self, **kwargs):
        self.captured = {
            "mode": "functional",
            "q_shape": kwargs["query"].shape,
            "kv_dims": (kwargs["key"].shape[-1], kwargs["value"].shape[-1]),
            "scale": kwargs["scale"],
            "input_layout": kwargs["input_layout"],
            "actual_seq_lengths": kwargs["actual_seq_lengths"],
        }
        return torch.zeros_like(kwargs["query"]), None

    def _fake_fia_out(self, *, workspace, out, **kwargs):
        self.captured = {
            "mode": "out",
            "key": kwargs["key"],
            "value": kwargs["value"],
            "softmax_lse": out[1],
        }
        out[0].zero_()

    def _install_fia_mocks(self, *, capture: bool):
        self.captured = {}
        mock_fia = MagicMock(side_effect=self._fake_fia)
        mock_fia.out = self._fake_fia_out

        patch_targets: list[tuple[str, Any]] = [
            (
                "vllm_ascend.ops.mm_encoder_attention.torch_npu.npu_fused_infer_attention_score",
                mock_fia,
            ),
            (
                "vllm_ascend.ops.mm_encoder_attention.torch_npu._npu_fused_infer_attention_score_get_max_workspace",
                MagicMock(return_value=torch.zeros(1)),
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

    def test_native_d72_eager_dispatch(self):
        for enabled, device, dtype, expected_dim in (
            (True, AscendDeviceType.A5, torch.bfloat16, 72),
            (False, AscendDeviceType.A5, torch.bfloat16, MAX_PAD_SIZE),
            (True, AscendDeviceType.A3, torch.bfloat16, MAX_PAD_SIZE),
            (True, AscendDeviceType.A5, torch.float16, MAX_PAD_SIZE),
        ):
            with self.subTest(enabled=enabled, device=device, dtype=dtype):
                layer = self._make_d72_layer(enabled=enabled, device=device)
                q, k, v = torch.randn(1, 12, 3, 16, 72, dtype=dtype).unbind(dim=2)
                out = layer.forward_oot(q, k, v, cu_seqlens=torch.tensor([0, 4, 12]))
                self.assertEqual(out.shape, q.shape)
                self.assertEqual(self.captured["q_shape"], (12, 16, expected_dim))
                self.assertEqual(self.captured["kv_dims"], (expected_dim, expected_dim))
                self.assertEqual(self.captured["actual_seq_lengths"], [4, 12])
                self.assertEqual(self.captured["scale"], 72**-0.5)

    def test_native_d72_limits_each_packed_sequence(self):
        limit = NATIVE_D72_MAX_SEQ_LEN
        for endpoints, total, expected in (
            ([limit, limit + 4], limit + 4, True),
            ([4, limit + 5], limit + 5, False),
            ([limit + 1, limit + 5], limit + 5, False),
            ([4, 4], 4, False),
            ([4], 8, False),
            ([], 0, False),
        ):
            with self.subTest(endpoints=endpoints):
                self.assertEqual(AscendMMEncoderAttention._supports_native_d72_lengths(endpoints, total), expected)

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


class TestAscendMMEncoderAttentionCapture(FIAMockMixin):
    def setUp(self):
        self._install_vllm_config_mock()
        set_encoder_graph_params([2048])
        self._install_fia_mocks(capture=True)

    def tearDown(self):
        encoder_acl_graph._encoder_graph_params = None
        encoder_acl_graph._reset_encoder_forward_context()

    def test_native_d72_opt_in_keeps_capture_padded(self):
        layer = self._make_d72_layer()
        x = torch.randn(1, 4, 16, 72, dtype=torch.bfloat16)
        with set_encoder_forward_context(2048, True):
            out = layer.forward_oot(x, x, x)
        self.assertEqual(self.captured["key"].shape[-1], MAX_PAD_SIZE)
        self.assertEqual(out.shape, x.shape)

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
