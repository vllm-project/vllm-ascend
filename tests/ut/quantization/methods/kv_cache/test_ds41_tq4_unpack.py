# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 TQ4 read path: 258B rows <-> BF16 rotated latents.

Pure CPU: no NPU, no ops-nn, no ops-transformer. The fused TurboQuant channel
rejects V4.1's ``cmp_ratio`` in (1, 2), so the read path expands the packed
rows with ``unpack_dsa_tq4`` and runs the plain BF16 operator. These tests pin
the byte layout and the numerics of that expansion.
"""

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.turboquant import latent as latent_module
from vllm_ascend.quantization.methods.kv_cache.turboquant.latent import (
    CENTROIDS,
    TurboQuantLatent,
    unpack_dsa_tq4,
)

# V4.1: head_dim 512 -> 256 code bytes + one FP16 scale.
HEAD_DIM = 512
CODE_BYTES = HEAD_DIM // 2
ROW_BYTES = CODE_BYTES + 2


def _quantize_reference(latent, centroids):
    """Same reference the ops-nn ``turbo_quant`` binding is held to."""
    norm = (latent.square().sum(-1) + 1e-16).sqrt()
    unit = latent / norm[:, None]
    codes = (unit[:, :, None] >= ((centroids[:-1] + centroids[1:]) / 2)).sum(-1)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    return packed, norm.half()


def _row(low, high, scale):
    """Build one packed row from explicit nibble codes and an FP16 scale."""
    low = torch.as_tensor(low, dtype=torch.int32)
    high = torch.as_tensor(high, dtype=torch.int32)
    codes = (low | (high << 4)).to(torch.uint8)
    return torch.cat((codes, scale.to(torch.float16).reshape(1).view(torch.uint8)), dim=0)


def test_row_geometry_matches_the_measured_slot():
    assert CODE_BYTES == 256
    assert ROW_BYTES == 258
    # One byte carries two 4-bit codes, so 258B rows decode to 512 dims.
    assert 2 * CODE_BYTES == HEAD_DIM


def test_nibble_order_is_interleaved():
    centroids = torch.tensor(CENTROIDS, dtype=torch.float32)
    low = torch.full((CODE_BYTES,), 3, dtype=torch.int32)
    high = torch.full((CODE_BYTES,), 11, dtype=torch.int32)
    row = _row(low, high, torch.tensor(1.0)).reshape(1, 1, ROW_BYTES)
    out = unpack_dsa_tq4(row, centroids)
    assert out.shape == (1, 1, HEAD_DIM)
    # Dim 2j comes from the low nibble, dim 2j + 1 from the high nibble.
    torch.testing.assert_close(out[0, 0, 0::2], torch.full((CODE_BYTES,), CENTROIDS[3]))
    torch.testing.assert_close(out[0, 0, 1::2], torch.full((CODE_BYTES,), CENTROIDS[11]))


def test_scale_is_applied_to_every_dim():
    centroids = torch.tensor(CENTROIDS, dtype=torch.float32)
    row = _row(
        torch.full((CODE_BYTES,), 0, dtype=torch.int32),
        torch.full((CODE_BYTES,), 0, dtype=torch.int32),
        torch.tensor(2.5),
    ).reshape(1, 1, ROW_BYTES)
    out = unpack_dsa_tq4(row, centroids)
    torch.testing.assert_close(out, torch.full((1, 1, HEAD_DIM), CENTROIDS[0] * 2.5, dtype=torch.float32))


@pytest.mark.parametrize("rows", [1, 17])
def test_round_trip_preserves_norm(rows):
    torch.manual_seed(7)
    latent = torch.randn(rows, 1, HEAD_DIM)
    store = TurboQuantLatent(legacy_hadamard=True)
    with patch.object(latent_module, "_get_turbo_quant_op", return_value=_quantize_reference):
        packed = store.compress(latent)
    assert packed.shape == (rows, 1, ROW_BYTES)
    rotated = store.unpack(packed)
    assert rotated.shape == latent.shape
    torch.testing.assert_close(
        rotated.norm(dim=-1),
        latent.reshape(rows, HEAD_DIM).norm(dim=-1).view(rows, 1),
        atol=2e-3,
        rtol=1e-2,
    )


def test_round_trip_is_close_after_inverse_rotation():
    torch.manual_seed(11)
    latent = torch.randn(23, 1, HEAD_DIM)
    store = TurboQuantLatent(legacy_hadamard=True)
    with patch.object(latent_module, "_get_turbo_quant_op", return_value=_quantize_reference):
        packed = store.compress(latent)
    restored = store.inverse(store.unpack(packed))
    relative = (restored - latent).norm() / latent.norm()
    # 4-bit Lloyd-Max on a 512-dim rotated latent: the existing latent tests
    # bound the same round trip at 0.15.
    assert float(relative) < 0.15


def test_attention_agrees_with_unquantized_kv():
    """The operator sees rotated KV; inverse must restore the exact product."""
    torch.manual_seed(13)
    store = TurboQuantLatent(legacy_hadamard=True)
    q = torch.randn(2, HEAD_DIM)
    kv = torch.randn(64, HEAD_DIM)

    def attend(q, kv):
        return (q @ kv.T / HEAD_DIM**0.5).softmax(-1) @ kv

    # Uncompressed reference: rotate both sides, attend, rotate back.
    expected = attend(q, kv)
    actual = store.inverse(attend(store.forward(q), store.forward(kv)))
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_rejects_rows_without_a_scale():
    centroids = torch.tensor(CENTROIDS, dtype=torch.float32)
    with pytest.raises(ValueError):
        unpack_dsa_tq4(torch.zeros(1, 1, 2, dtype=torch.uint8), centroids)
