# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from examples.nova_kv.calibrate import fit_head, load_layer
from vllm_ascend.quantization.methods.kv_cache.nova_kv import capture
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import NovaCodec, cache_views, packet_bytes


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
    codec = NovaCodec.load(path, "cpu", 1, 2, 1)
    assert torch.equal(codec.codebooks, data["codebooks"][1:])
    assert torch.equal(codec.value_codebooks, data["value_codebooks"][1:])
    assert torch.equal(NovaCodec.load(path, "cpu", 2, 4, 1).codebooks, codec.codebooks)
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
        NovaCodec.load(path, "cpu", 0, 1, 2)


def test_packet_geometry_and_allocation():
    assert packet_bytes(256) == 134
    size = 128 * 2 * 134
    spec = SimpleNamespace(block_size=128, num_kv_heads=2, head_size=256, page_size_bytes=size + 128)
    raw = torch.zeros(2 * spec.page_size_bytes, dtype=torch.int8)
    view = cache_views(raw, spec, 128)
    assert view.shape == (2, 128, 2, 134) and view.stride(0) == size + 128
    with pytest.raises(ValueError):
        cache_views(raw[1:], spec, 128)
    spec.page_size_bytes = size - 2
    with pytest.raises(ValueError, match="smaller"):
        cache_views(raw[: size - 2], spec, 128)


def test_calibration_uses_full_moments_for_paired_reservoir(monkeypatch, tmp_path):
    monkeypatch.setattr(capture, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(capture, "get_tensor_model_parallel_world_size", lambda: 1)
    collector = capture.NovaCapture("model.layers.3.attn", SimpleNamespace(capture_path=tmp_path, sample_tokens=256))
    key = torch.randn(301, 1, 8).bfloat16()
    query = torch.randn(301, 2, 8).bfloat16()
    out = torch.randn_like(query)
    for s in (slice(0, 250), slice(250, None)):
        collector.add(query[s], key[s], -key[s], out[s].flatten(1))
    sample = torch.load(tmp_path / "layer_03_rank_0.pt", weights_only=True)
    assert sample["seen"] == 301 and len(sample["key"]) == 256
    assert torch.equal(-sample["key"], sample["value"])
    o = out.double().reshape(-1, 8)
    torch.testing.assert_close(sample["output_moment"][0], o.T @ o)
    torch.testing.assert_close(sample["key_sum"], key.double().sum(0))
    moments = {k: sample[k][0] for k in ("query_moment", "output_moment", "key_sum", "key_moment")}
    head = fit_head(sample["key"][:, 0], sample["value"][:, 0], **moments, seen=301, iterations=1, device="cpu", seed=0)
    for name in ("codebooks", "value_codebooks"):
        assert head[name].dtype == torch.float16 and head[name].shape == (2, 256, 4)
    torch.testing.assert_close(head["key_transform"] @ head["key_inverse"], torch.eye(8, dtype=torch.double))
    basis = head["value_transform"]
    gram = basis.T @ o.T @ o @ basis
    torch.testing.assert_close(gram, gram.diagonal().diag())


def test_balanced_sampling_keeps_full_position_counts(tmp_path):
    paths = [tmp_path / "a", tmp_path / "b"]
    for root, seen in zip(paths, (300, 900), strict=True):
        root.mkdir()
        sample = {"tp_size": 1, "seen": seen, "key": torch.ones(256, 1, 8), "value": torch.zeros(256, 1, 8)}
        for name in ("key_sum", "key_moment", "output_moment", "query_moment"):
            sample[name] = torch.tensor([seen])
        torch.save(sample, root / "layer_03_rank_0.pt")
    key, value, seen, moments = load_layer(paths, "layer_03")
    assert key.shape == value.shape == (512, 1, 8)
    assert seen == 1200 and moments["query_moment"].item() == seen
    sample["tp_size"] = 2
    torch.save(sample, paths[1] / "layer_03_rank_0.pt")
    with pytest.raises(ValueError, match="Missing tensor parallel"):
        load_layer(paths, "layer_03")
