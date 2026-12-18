# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import GQACodebooks


def artifact(heads=2, dim=256):
    identity = torch.eye(dim).expand(heads, dim, dim)
    return dict(
        format_version=2,
        codebook_format="float16",
        vvq_variant="paper_vq_us",
        center_precision="direct_fp16",
        key_mean=torch.zeros(heads, dim),
        key_transform=identity,
        key_inverse=identity,
        value_transform=identity,
        codebooks=torch.randn(heads, dim // 4, 256, 4).half(),
        value_codebooks=torch.randn(heads, dim // 4, 256, 4).half(),
    )


def test_both_sides_use_direct_fp16_vector_centers(tmp_path):
    data = artifact()
    path = tmp_path / "layer_03.pt"
    torch.save(data, path)
    books = GQACodebooks.load(path, "cpu", 1, 2, 1, total_heads=2)
    assert torch.equal(books.key.centers, data["codebooks"][1:])
    assert torch.equal(books.value.centers, data["value_codebooks"][1:])
    assert torch.equal(GQACodebooks.load(path, "cpu", 2, 4, 1, total_heads=2).key.centers, books.key.centers)
    assert books.key.centers.data_ptr() == books.decode_books.data_ptr()
    assert books.value.centers.data_ptr() == books.decode_books[1:].data_ptr()


@pytest.mark.parametrize("artifact_heads,dim", [(1, 256), (2, 256), (4, 128)])
def test_global_geometry_before_tp_replication(tmp_path, artifact_heads, dim):
    # TP4 has one local head for each of these geometries. Only a four-head
    # D256 checkpoint can supply all four distinct heads for this model.
    path = tmp_path / "layer.pt"
    torch.save(artifact(artifact_heads, dim), path)
    with pytest.raises(ValueError, match="key_mean"):
        GQACodebooks.load(path, "cpu", 1, 4, 1, total_heads=4)


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("format_version", 1),
        ("center_precision", "bf16"),
        ("value_codebooks", torch.zeros(2, 64, 256, 4)),
        ("key_mean", torch.full((2, 256), torch.nan)),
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
        GQACodebooks.load(path, "cpu", 0, 1, 2, total_heads=2)
