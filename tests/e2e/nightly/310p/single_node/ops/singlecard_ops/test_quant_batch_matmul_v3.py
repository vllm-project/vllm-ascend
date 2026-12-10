import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend._310p.ops.quant_batch_matmul import quant_batch_matmul
from vllm_ascend.utils import enable_custom_op, nd_to_zn


@pytest.mark.parametrize("m", [1, 17])
def test_pertoken_scale_before_fp16_rounding(m):
    enable_custom_op()
    k, n = 5120, 256
    x = torch.full((m, k), 127, dtype=torch.int8)
    weight = torch.full((n, k), 127, dtype=torch.int8)
    weight[1::2].neg_()
    scale = torch.full((n,), 0.001, dtype=torch.float32)
    pt = torch.tensor([0.001, -0.002, 0.0, 0.003], dtype=torch.float32)[torch.arange(m) % 4]

    # The per-channel product exceeds the FP16 limit before the row scale
    # brings it back into range. Include both signs and a zero row.
    acc = x.int() @ weight.int().T
    expected = (acc.float() * scale * pt[:, None]).half()
    assert expected[0, 0].item() == 82.5625
    actual = quant_batch_matmul(x.npu(), nd_to_zn(weight.npu()), scale.npu(), pertoken_scale=pt.npu()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0.001, atol=0)
