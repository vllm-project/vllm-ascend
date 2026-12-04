from types import SimpleNamespace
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
from vllm_ascend.ops.mm_encoder_attention import (
    MAX_PAD_SIZE,
    AscendMMEncoderAttention,
    _compiled_mm_encoder_attention_fia,
    _get_fused_fia_seq_lengths,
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

    def _make_layer(self, num_heads=4, num_kv_heads=4, head_size=72, scale=None, prefix=""):
        return AscendMMEncoderAttention(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            num_kv_heads=num_kv_heads,
            prefix=prefix,
        )

    def _fake_fia(self, **kwargs):
        self.captured = {
            "mode": "functional",
            "q_shape": kwargs["query"].shape,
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

    @patch(
        "vllm_ascend.ops.mm_encoder_attention.get_encoder_forward_context",
        return_value=SimpleNamespace(capturing=False),
    )
    @patch("vllm_ascend.ops.mm_encoder_attention.HAS_TRITON", True)
    @patch("vllm_ascend.ops.mm_encoder_attention.get_ascend_device_type", return_value=AscendDeviceType.A2)
    def test_fused_qkv_rope_pad_guard_accepts_supported_contract(
        self,
        _mock_device_type,
        _mock_forward_context,
    ):
        layer = self._make_layer(num_heads=8, num_kv_heads=8, head_size=72)
        device = SimpleNamespace(type="npu")

        qkv = MagicMock(ndim=3, shape=(41, 1, 1728), dtype=torch.bfloat16, device=device)
        cos = MagicMock(shape=(41, 36), dtype=torch.bfloat16, device=device)
        sin = MagicMock(shape=(41, 36), dtype=torch.bfloat16, device=device)
        for tensor in (qkv, cos, sin):
            tensor.is_contiguous.return_value = True

        for boundaries, accepted in (([0, 41], True), ([0, 20, 41], True), ([[0, 41]], False)):
            with self.subTest(boundaries=boundaries):
                self.assertEqual(
                    layer._can_use_fused_qkv_rope_pad_fia(qkv, cos, sin, torch.tensor(boundaries, dtype=torch.int32)),
                    accepted,
                )

        with patch("vllm_ascend.ops.mm_encoder_attention.get_ascend_device_type", return_value=AscendDeviceType.A3):
            self.assertFalse(
                layer._can_use_fused_qkv_rope_pad_fia(qkv, cos, sin, torch.tensor([0, 41], dtype=torch.int32))
            )

        layer.head_size = 80
        self.assertFalse(layer._can_use_fused_qkv_rope_pad_fia(qkv, cos, sin, torch.tensor([0, 41], dtype=torch.int32)))
        layer.head_size = 72
        qkv.dtype = torch.float16
        self.assertFalse(layer._can_use_fused_qkv_rope_pad_fia(qkv, cos, sin, torch.tensor([0, 41], dtype=torch.int32)))


class TestFusedQkvRopePadHostLengths(TestBase):
    def test_convert_packed_lengths(self):
        boundaries = torch.tensor([0, 100, 240, 400, 400], dtype=torch.int32)
        self.assertEqual(_get_fused_fia_seq_lengths(boundaries, 400), [100, 240, 400, 400])

    def test_invalid_boundaries_are_ineligible(self):
        for values in ([0, 240], [12, 400], [0, 100, 240], [0, 240, 100, 400], [0, -1, 400]):
            with self.subTest(values=values):
                self.assertIsNone(_get_fused_fia_seq_lengths(torch.tensor(values), 400))
        self.assertIsNone(_get_fused_fia_seq_lengths(torch.tensor([0, 400], dtype=torch.float32), 400))
        self.assertIsNone(_get_fused_fia_seq_lengths(torch.tensor([0, 0]), 0))

    def test_reused_inference_metadata_reflects_in_place_updates(self):
        with torch.inference_mode():
            boundaries = torch.tensor([0, 100, 240, 400], dtype=torch.int32)
            self.assertEqual(_get_fused_fia_seq_lengths(boundaries, 400), [100, 240, 400])
            boundaries[1] = 120
            self.assertEqual(_get_fused_fia_seq_lengths(boundaries, 400), [120, 240, 400])


class TestFusedQkvRopePadForward(FIAMockMixin):
    def setUp(self):
        self._install_vllm_config_mock()
        for name, value in (
            ("get_ascend_device_type", AscendDeviceType.A2),
            ("get_encoder_forward_context", SimpleNamespace(capturing=False)),
        ):
            mock = patch(f"vllm_ascend.ops.mm_encoder_attention.{name}", return_value=value)
            mock.start()
            self.addCleanup(mock.stop)
        triton = patch("vllm_ascend.ops.mm_encoder_attention.HAS_TRITON", True)
        triton.start()
        self.addCleanup(triton.stop)

    def _make_fused_layer(self):
        return self._make_layer(num_heads=8, num_kv_heads=8, head_size=72)

    def _make_forward_mocks(self, token_count: int, boundaries: list[int]):
        device = SimpleNamespace(type="npu")
        qkv = MagicMock(
            ndim=3,
            shape=(token_count, 1, 1728),
            dtype=torch.bfloat16,
            device=device,
        )
        qkv.is_contiguous.return_value = True
        cos = MagicMock(shape=(token_count, 36), dtype=torch.bfloat16, device=device)
        cos.is_contiguous.return_value = True
        sin = MagicMock(shape=(token_count, 36), dtype=torch.bfloat16, device=device)
        sin.is_contiguous.return_value = True
        cu_seqlens = torch.tensor(boundaries, dtype=torch.int32)
        return qkv, cos, sin, cu_seqlens

    @patch.dict("os.environ", {"VLLM_ASCEND_ENABLE_VIT_FUSED_QKV_ROPE_PAD": "0"})
    def test_forward_uses_real_lengths_with_removed_switch_disabled(self):
        layer = self._make_fused_layer()
        with (
            patch(
                "vllm_ascend.ops.triton.vision_qkv_rope_pad.vision_qkv_rope_pad",
                return_value=(MagicMock(), MagicMock(), MagicMock()),
            ) as mock_kernel,
            patch.object(layer, "_run_vit_fia", return_value=MagicMock()) as mock_fia,
        ):
            for boundaries in ([0, 257], [0, 100, 240, 400]):
                with self.subTest(boundaries=boundaries):
                    qkv, cos, sin, cu_seqlens = self._make_forward_mocks(boundaries[-1], boundaries)
                    context = layer.forward_qkv_rope_pad_fia(qkv, cos, sin, cu_seqlens=cu_seqlens)
                    self.assertIsNotNone(context)
                    self.assertEqual(mock_fia.call_args.args[3:], (boundaries[1:], boundaries[1:]))
            self.assertEqual(mock_kernel.call_count, 2)

    def test_forward_invalid_boundaries_fall_back(self):
        layer = self._make_fused_layer()

        with patch(
            "vllm_ascend.ops.triton.vision_qkv_rope_pad.vision_qkv_rope_pad",
        ) as mock_kernel:
            for boundaries in ([0, 399], [0, 100, 240]):
                with self.subTest(boundaries=boundaries):
                    qkv, cos, sin, cu_seqlens = self._make_forward_mocks(400, boundaries)
                    self.assertIsNone(layer.forward_qkv_rope_pad_fia(qkv, cos, sin, cu_seqlens=cu_seqlens))
        mock_kernel.assert_not_called()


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

    def test_compiled_custom_op_uses_capture_path(self):
        layer = self._make_layer(num_heads=4, num_kv_heads=4, head_size=72, prefix="visual.blocks.0.attn")
        query = torch.randn(2, 4, layer.num_heads, layer.head_size, dtype=torch.bfloat16)
        cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32)

        # This is the Python implementation called behind the opaque custom-op
        # boundary emitted by a fullgraph-compiled vision block. The capture
        # context must still select graph-task capture at runtime.
        with set_encoder_forward_context(2048, True):
            output = _compiled_mm_encoder_attention_fia(
                query,
                query,
                query,
                cu_seqlens,
                None,
                None,
                layer._compiled_fia_layer_key,
            )

        self.assertEqual(output.shape, query.shape)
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
