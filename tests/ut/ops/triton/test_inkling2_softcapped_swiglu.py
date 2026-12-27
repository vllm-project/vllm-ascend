# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.activation import inkling2_softcapped_swiglu as op_mod
from vllm_ascend.ops.triton.activation.inkling2_softcapped_swiglu import inkling2_softcapped_swiglu


def _reference_softcapped_swiglu(
    x: torch.Tensor,
    gamma: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    value = gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate)
    return value * up_cap * torch.tanh(up / up_cap) * gamma.float().unsqueeze(-1)


class _FakeDeviceTensor:
    """Minimal tensor wrapper exposing a custom device.type for host-dispatch tests."""

    def __init__(self, tensor: torch.Tensor, device_type: str = "npu"):
        self._t = tensor
        self.device = type(
            "_Dev", (), {"type": device_type, "__eq__": lambda s, o: getattr(o, "type", None) == s.type}
        )()

    def __getattr__(self, name):
        return getattr(self._t, name)

    def contiguous(self):
        return _FakeDeviceTensor(self._t.contiguous(), self.device.type)


class TestInkling2SoftcappedSwiglu(unittest.TestCase):
    def test_cpu_fallback_matches_independent_reference(self):
        generator = torch.Generator().manual_seed(7)
        for num_rows, intermediate_size in ((8, 1152), (17, 144), (4, 2560)):
            x = torch.randn((num_rows, 2 * intermediate_size), generator=generator, dtype=torch.bfloat16) * 2.5
            gamma = torch.rand((num_rows,), generator=generator, dtype=torch.float32) * 8.0
            ref = _reference_softcapped_swiglu(x, gamma, 4.0, 25.0)

            out, scale = inkling2_softcapped_swiglu(x, gamma, 4.0, 25.0, need_quant=False)
            self.assertIsNone(scale)
            self.assertEqual(out.dtype, torch.bfloat16)
            torch.testing.assert_close(out, ref.to(torch.bfloat16), rtol=1e-2, atol=1e-2)

            out_q, out_s = inkling2_softcapped_swiglu(x, gamma, 4.0, 25.0, need_quant=True)
            self.assertEqual(out_q.dtype, torch.int8)
            assert out_s is not None
            self.assertEqual(out_s.dtype, torch.float32)
            ref_s = (ref.abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
            ref_qf = ref / ref_s.unsqueeze(-1)
            ref_q = torch.where(ref_qf >= 0.0, torch.floor(ref_qf + 0.5), -torch.floor(-ref_qf + 0.5))
            ref_q = ref_q.clamp(-127.0, 127.0).to(torch.int8)
            torch.testing.assert_close(out_s, ref_s, rtol=1e-5, atol=1e-7)
            self.assertEqual(int((out_q.to(torch.int16) - ref_q.to(torch.int16)).abs().max().item()), 0)
            deq = out_q.float() * out_s.unsqueeze(-1)
            cos = torch.nn.functional.cosine_similarity(deq.flatten(), ref.flatten(), dim=0)
            self.assertGreater(cos.item(), 0.999)

    def test_empty_and_zero_rows_and_validation(self):
        out, scale = inkling2_softcapped_swiglu(
            torch.empty((0, 64), dtype=torch.bfloat16),
            torch.empty((0,), dtype=torch.float32),
            4.0,
            25.0,
            need_quant=True,
        )
        assert scale is not None
        self.assertEqual(tuple(out.shape), (0, 32))
        self.assertEqual(tuple(scale.shape), (0,))

        out_z, scale_z = inkling2_softcapped_swiglu(
            torch.zeros((3, 64), dtype=torch.bfloat16),
            torch.ones((3,), dtype=torch.float32),
            4.0,
            25.0,
            need_quant=True,
        )
        assert scale_z is not None
        self.assertTrue(torch.isfinite(scale_z).all())
        self.assertTrue((out_z == 0).all())

        with self.assertRaisesRegex(ValueError, "even last dim"):
            inkling2_softcapped_swiglu(torch.zeros((2, 3)), torch.ones((2,)), 4.0, 25.0)
        with self.assertRaisesRegex(ValueError, "1D gamma"):
            inkling2_softcapped_swiglu(torch.zeros((2, 4)), torch.ones((3,)), 4.0, 25.0)
        with self.assertRaisesRegex(ValueError, "same device"):
            inkling2_softcapped_swiglu(
                torch.zeros((2, 4)),
                torch.empty((2,), device="meta"),
                4.0,
                25.0,
            )
        with self.assertRaisesRegex(ValueError, "caps must be positive"):
            inkling2_softcapped_swiglu(torch.zeros((2, 4)), torch.ones((2,)), 0.0, 25.0)

    def test_host_dispatch_grid_padding_and_fallback_boundaries(self):
        launches: list[tuple[str, tuple[int, ...], tuple, dict]] = []

        class _MockKernel:
            def __init__(self, name: str):
                self.name = name

            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    launches.append((self.name, grid, args, kwargs))

                return _call

        real_empty = torch.empty

        def _fake_empty(shape, *, dtype=None, device=None):
            return real_empty(shape, dtype=dtype, device="cpu")

        with (
            patch.object(op_mod, "HAS_TRITON", True),
            patch.object(op_mod, "init_device_properties_triton"),
            patch.object(op_mod, "get_vectorcore_num", return_value=40),
            patch.object(op_mod, "_inkling2_softcapped_swiglu_kernel", _MockKernel("act"), create=True),
            patch.object(op_mod, "_inkling2_softcapped_swiglu_quant_kernel", _MockKernel("quant"), create=True),
            patch.object(op_mod.torch, "empty", side_effect=_fake_empty),
        ):
            # TP=8 I=144 quantized -> 32B padded stride_out=160, cropped back to 144, grid=min(17, 40)=17
            x_144 = _FakeDeviceTensor(torch.zeros((17, 288), dtype=torch.bfloat16))
            g_17 = _FakeDeviceTensor(torch.ones((17,), dtype=torch.float32))
            out_q, out_s = inkling2_softcapped_swiglu(x_144, g_17, 4.0, 25.0, need_quant=True)
            assert out_s is not None
            self.assertEqual(tuple(out_q.shape), (17, 144))
            self.assertEqual(tuple(out_s.shape), (17,))
            name, grid, args, kw = launches[-1]
            self.assertEqual(name, "quant")
            self.assertEqual(grid, (17,))
            self.assertEqual(args[7], 160)  # stride_out padded to 32B boundary
            self.assertEqual(kw["BLOCK_N"], 256)

            # I=1152 quantized -> naturally 32B aligned (no padding), grid capped at 40 cores
            x_1152 = _FakeDeviceTensor(torch.zeros((512, 2304), dtype=torch.bfloat16))
            g_512 = _FakeDeviceTensor(torch.ones((512,), dtype=torch.float32))
            out_q2, _ = inkling2_softcapped_swiglu(x_1152, g_512, 4.0, 25.0, need_quant=True)
            self.assertEqual(tuple(out_q2.shape), (512, 1152))
            name, grid, args, kw = launches[-1]
            self.assertEqual((name, grid, args[7], kw["BLOCK_N"]), ("quant", (40,), 1152, 2048))

            # I=2560 > 2048: need_quant=False uses multi-tile Triton (BLOCK_N=2048); need_quant=True falls back
            x_2560 = _FakeDeviceTensor(torch.zeros((4, 5120), dtype=torch.bfloat16))
            g_4 = _FakeDeviceTensor(torch.ones((4,), dtype=torch.float32))
            out_act, sc_none = inkling2_softcapped_swiglu(x_2560, g_4, 4.0, 25.0, need_quant=False)
            self.assertIsNone(sc_none)
            self.assertEqual(tuple(out_act.shape), (4, 2560))
            name, grid, _, kw = launches[-1]
            self.assertEqual((name, grid, kw["BLOCK_N"]), ("act", (4,), 2048))

            count_before = len(launches)
            with patch.object(op_mod, "_inkling2_softcapped_swiglu_torch", return_value=("fb_q", "fb_s")) as mock_fb:
                res = inkling2_softcapped_swiglu(x_2560, g_4, 4.0, 25.0, need_quant=True)
                self.assertEqual(res, ("fb_q", "fb_s"))
                mock_fb.assert_called_once()
                # fp64 gamma also falls back rather than entering Triton
                g_f64 = _FakeDeviceTensor(torch.ones((4,), dtype=torch.float64))
                inkling2_softcapped_swiglu(x_2560, g_f64, 4.0, 25.0, need_quant=False)
                self.assertEqual(mock_fb.call_count, 2)
            self.assertEqual(len(launches), count_before)
