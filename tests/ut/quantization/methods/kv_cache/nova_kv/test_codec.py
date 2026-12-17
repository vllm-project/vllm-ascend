# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import NovaKVCodec


def artifact():
    identity = torch.eye(8).expand(2, 8, 8).clone()
    return dict(
        format_version=2,
        codebook_format="float16",
        vvq_variant="paper_vq_us",
        center_precision="direct_fp16",
        key_mean=torch.zeros(2, 8),
        key_transform=identity,
        key_inverse=identity,
        value_transform=identity,
        codebooks=torch.randn(2, 2, 256, 4).half(),
        value_codebooks=torch.randn(2, 2, 256, 4).half(),
    )


def test_both_sides_use_direct_fp16_vector_centers(tmp_path):
    data = artifact()
    path = tmp_path / "layer_03.pt"
    torch.save(data, path)
    codec = NovaKVCodec.load(path, "cpu", 1, 2, 1)
    assert torch.equal(codec.codebooks, data["codebooks"][1:])
    assert torch.equal(codec.value_codebooks, data["value_codebooks"][1:])
    assert torch.equal(NovaKVCodec.load(path, "cpu", 2, 4, 1).codebooks, codec.codebooks)
    x, y = torch.randn(5, 1, 8), torch.randn(5, 1, 8)
    codes, payload, scales = codec.encode(x, y, chunk_size=2)
    assert scales.dtype == torch.bfloat16 and (scales[..., 2] == 0).all()
    for i, (samples, books, indices, decoded) in enumerate(
        zip(
            (x, y),
            (codec.codebooks, codec.value_codebooks),
            (codes, payload),
            codec.decode(codes, payload, scales),
            strict=True,
        )
    ):
        rms = samples.square().mean(-1, keepdim=True).sqrt()
        rows = (samples / rms).reshape(5, 1, 2, 1, 4)
        expected = (rows - books.float()).square().sum(-1).argmin(-1)
        assert indices.dtype == torch.uint8 and torch.equal(indices.long(), expected)
        assert torch.equal(scales[..., i : i + 1], rms.bfloat16())
        restored = books[0, torch.arange(2), expected[:, 0]].reshape(5, 1, 8).float()
        torch.testing.assert_close(decoded, restored * rms.bfloat16().float())


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("format_version", 1),
        ("center_precision", "bf16"),
        ("value_codebooks", torch.zeros(2, 2, 256, 4)),
        ("key_mean", torch.full((2, 8), torch.nan)),
        ("vvq_gain", 1.0),
        ("encoder_value_codebooks", None),
    ],
)
def test_incompatible_artifact_rejected(tmp_path, field, invalid):
    data = artifact()
    data[field] = invalid
    path = tmp_path / "layer.pt"
    torch.save(data, path)
    with pytest.raises(ValueError):
        NovaKVCodec.load(path, "cpu", 0, 1, 2)
