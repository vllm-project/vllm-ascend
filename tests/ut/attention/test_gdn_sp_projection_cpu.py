# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only routing checks; these do not emulate NPU arithmetic or collectives."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class Tensor:
    def __init__(self, shape):
        self.shape, self.dtype, self.device = shape, "bf16", "npu"
        self.ndim = len(shape)

    def is_contiguous(self):
        return True

    def t(self):
        return "transposed-weight"


class TestSPProjectionRoute(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).parents[3] / "vllm_ascend/attention/gdn_sp_projection.py"
        nodes = [node for node in ast.parse(source.read_text()).body if isinstance(node, ast.FunctionDef)]
        self.torch = SimpleNamespace(
            Tensor=Tensor,
            bfloat16="bf16",
            device=lambda value: value,
            npu=SimpleNamespace(is_current_stream_capturing=MagicMock(return_value=False)),
            is_grad_enabled=MagicMock(return_value=False),
            nn=SimpleNamespace(functional=SimpleNamespace(linear=MagicMock(return_value="fallback"))),
        )
        backend = MagicMock()
        backend.get_hccl_comm_name.return_value = "test-comm"
        self.group = SimpleNamespace(
            world_size=4, rank_in_group=0, device_group=SimpleNamespace(_get_backend=lambda _: backend)
        )
        self.npu = SimpleNamespace(
            get_npu_format=MagicMock(return_value=2),
            npu_all_gather_base_mm=MagicMock(return_value=("fused", None)),
        )
        self.gather, self.policy = MagicMock(), MagicMock(return_value=True)
        namespace = dict(
            torch=self.torch,
            torch_npu=self.npu,
            get_tp_group=lambda: self.group,
            get_ascend_device_type=lambda: "a3",
            AscendDeviceType=SimpleNamespace(A3="a3"),
            get_forward_context=lambda: SimpleNamespace(attn_metadata={}),
            is_exact_prefill=self.policy,
            sp_all_gather=self.gather,
        )
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
        self.projection = namespace["_projection"]
        self.x, self.weight = Tensor((3270, 2048)), Tensor((3088, 2048))
        self.positions = Tensor((3, 13080))  # MRoPE uses the last axis.
        self.context = SimpleNamespace(in_profile_run=False, is_draft_model=False)

    def call(self):
        with patch.dict(
            "sys.modules", {"vllm_ascend.ascend_forward_context": SimpleNamespace(_EXTRA_CTX=self.context)}
        ):
            return self.projection(self.x, self.weight, self.positions)

    def test_exact_prefill_uses_fused_collective(self):
        self.assertEqual(self.call(), "fused")
        self.gather.assert_not_called()
        self.npu.npu_all_gather_base_mm.assert_called_once_with(
            self.x, "transposed-weight", "test-comm", 4, gather_output=True, comm_mode="ai_cpu"
        )
        self.policy.assert_called_once_with({}, 13080)

    def test_fallbacks_gather_once_and_trim(self):
        for reason in ("capture", "metadata", "format", "padding", "short", "profile", "grad"):
            with self.subTest(reason=reason):
                self.setUp()
                if reason == "capture":
                    self.torch.npu.is_current_stream_capturing.return_value = True
                elif reason == "metadata":
                    self.policy.return_value = False
                elif reason == "format":
                    self.npu.get_npu_format.return_value = 29
                elif reason == "padding":
                    self.positions = Tensor((13079,))
                elif reason == "short":
                    self.x, self.positions = Tensor((1, 2048)), Tensor((1,))
                elif reason == "profile":
                    self.context.in_profile_run = True
                else:
                    self.torch.is_grad_enabled.return_value = True
                self.assertEqual(self.call(), "fallback")
                self.npu.npu_all_gather_base_mm.assert_not_called()
                self.gather.assert_called_once_with(self.x)
                self.gather.return_value.__getitem__.assert_called_once_with(slice(None, self.positions.shape[-1]))
                self.torch.nn.functional.linear.assert_called_once_with(
                    self.gather.return_value.__getitem__.return_value, self.weight
                )


if __name__ == "__main__":
    unittest.main()
