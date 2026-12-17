# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks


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
    books = GQACodebooks.load(path, "cpu", 1, 2, 1)
    assert torch.equal(books.key.centers, data["codebooks"][1:])
    assert torch.equal(books.value.centers, data["value_codebooks"][1:])
    assert torch.equal(GQACodebooks.load(path, "cpu", 2, 4, 1).key.centers, books.key.centers)
    assert books.key.centers.data_ptr() == books.decode_books.data_ptr()
    assert books.value.centers.data_ptr() == books.decode_books[1:].data_ptr()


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
        GQACodebooks.load(path, "cpu", 0, 1, 2)
