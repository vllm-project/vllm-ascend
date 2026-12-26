# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.gdn_prepare import load_prepare


@pytest.mark.skipif(not is_950(), reason="Requires Ascend 950")
@pytest.mark.parametrize("n,hk,hv", [(1, 1, 1), (3, 2, 6), (128, 8, 24), (97, 16, 48), (33, 48, 48)])
@torch.inference_mode()
def test_ascendc_prepare_padded_projections(n, hk, hv):
    """Projection rows may be strided, including sub-block BF16 gate widths."""
    torch.manual_seed(19)
    width = (2 * hk + hv) * 128
    x = torch.randn(n, width + hv * 128 + 64, dtype=torch.bfloat16, device="npu")[:, 16:-48]
    ba = torch.randn(n, hv * 2 + 12, dtype=torch.bfloat16, device="npu")[:, 2:-10]
    op = load_prepare()
    qkv, z, b, a, out = op(x, ba, hv)
    assert all(t.is_contiguous() for t in (qkv, z, b, a, out))
    assert torch.equal(qkv.cpu(), x.cpu()[:, :width])
    assert torch.equal(z.cpu(), x.cpu()[:, width:].reshape(n, hv, 128))
    assert torch.equal(b.cpu(), ba.cpu()[:, :hv])
    assert torch.equal(a.cpu(), ba.cpu()[:, hv:])
    assert out.shape == z.shape and not out.cpu().count_nonzero()
    with pytest.raises(RuntimeError, match="Expected packed BF16"):
        op(x[:, :-1], ba, hv)
