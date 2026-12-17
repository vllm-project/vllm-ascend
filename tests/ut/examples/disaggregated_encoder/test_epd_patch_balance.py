# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the optional patch-balanced EPD fanout."""

import asyncio
import base64
import copy
import io
import json
import sys
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from examples.disaggregated_encoder import disagg_epd_proxy as proxy

GEOMETRY = proxy.PatchGeometry(patch_size=16, resize_factor=32, min_pixels=65536, max_pixels=16777216)


def run_proxy(monkeypatch, *options):
    args = [
        "proxy",
        "--encode-servers-urls",
        "http://e",
        "--prefill-servers-urls",
        "none",
        "--decode-servers-urls",
        "http://d",
        *options,
    ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(proxy, "app", proxy.FastAPI())
    monkeypatch.setattr(proxy.uvicorn, "run", lambda *a, **kw: None)
    proxy.main()
    return proxy.app.state


@pytest.mark.parametrize("mode", ["single", "fanout"])
def test_other_modes_need_no_config(monkeypatch, mode):
    state = run_proxy(monkeypatch, "--encoder-dispatch-mode", mode)
    assert state.encoder_dispatch_mode == mode
    assert not hasattr(state, "patch_geometry")


def test_model_directory_read_once(tmp_path, monkeypatch):
    config = {"patch_size": 16, "merge_size": 2, "size": {"shortest_edge": 65536, "longest_edge": 16777216}}
    path = tmp_path / "preprocessor_config.json"
    path.write_text(json.dumps(config))
    state = run_proxy(monkeypatch, "--encoder-dispatch-mode", "patch-balanced", "--preprocessor-config", str(tmp_path))
    assert state.patch_geometry == GEOMETRY
    path.unlink()
    monkeypatch.setattr(proxy, "encode_session", AsyncMock())
    asyncio.run(
        proxy._encode_fanout({"messages": [{"content": [image((640, 640))]}]}, ["http://e"], "id", patch_balanced=True)
    )
    assert proxy.encode_session.post.call_count == 1


def test_alternate_geometry(tmp_path):
    path = tmp_path / "preprocessor_config.json"
    path.write_text(json.dumps({"patch_size": 14, "merge_size": 2, "min_pixels": 56**2, "max_pixels": 280**2}))
    geometry = proxy.PatchGeometry.from_path(path)
    assert geometry == proxy.PatchGeometry(14, 28, 56**2, 280**2)
    assert proxy._estimate_patches(image((28, 28)), geometry) == 16
    assert proxy._estimate_patches(image((127, 127)), geometry) == 100
    assert proxy._estimate_patches(image((560, 560)), geometry) == 400


@pytest.mark.parametrize("raw", [None, "{", "[]", "{}", '{"size": null}', '{"image_processor": []}'])
def test_startup_rejects_bad_config(tmp_path, monkeypatch, capsys, raw):
    if raw is not None:
        (tmp_path / "preprocessor_config.json").write_text(raw)
    with pytest.raises(SystemExit) as exc:
        run_proxy(monkeypatch, "--encoder-dispatch-mode", "patch-balanced", "--preprocessor-config", str(tmp_path))
    assert exc.value.code == 2
    assert "invalid --preprocessor-config" in capsys.readouterr().err


def test_startup_requires_explicit_config(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run_proxy(monkeypatch, "--encoder-dispatch-mode", "patch-balanced")
    assert "--preprocessor-config is required" in capsys.readouterr().err


@pytest.mark.parametrize("override", [{"patch_size": True}, {"merge_size": 0}, {"min_pixels": -1}, {"max_pixels": 1}])
def test_invalid_geometry(tmp_path, override):
    config = {"patch_size": 16, "merge_size": 2, "min_pixels": 65536, "max_pixels": 16777216, **override}
    path = tmp_path / "preprocessor_config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        proxy.PatchGeometry.from_path(path)


def inline(data, fmt="jpeg"):
    uri = f"data:image/{fmt};base64," + base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": uri}}


def image(size, fmt="PNG", **kwargs):
    buf = io.BytesIO()
    Image.new("RGB", size).save(buf, format=fmt, **kwargs)
    return inline(buf.getvalue(), fmt.lower())


@pytest.mark.parametrize(
    "fmt,options",
    [("JPEG", {}), ("JPEG", {"progressive": True}), ("PNG", {}), ("WEBP", {}), ("WEBP", {"lossless": True})],
)
def test_header_only(fmt, options, monkeypatch):
    item = image((640, 480), fmt, **options)
    monkeypatch.setattr(Image.Image, "load", lambda *_: pytest.fail("decoded pixels"))
    assert proxy._estimate_patches(item, GEOMETRY) == 1200


def test_extended_webp():
    header = b"RIFF" + bytes(4) + b"WEBPVP8X" + bytes(8)
    header += (639).to_bytes(3, "little") + (479).to_bytes(3, "little")
    assert proxy._estimate_patches(inline(header, "webp"), GEOMETRY) == 1200


@pytest.mark.parametrize("extra", [1, 2])
def test_unpadded_mime_base64(extra):
    header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (640).to_bytes(4, "big") * 2
    item = inline(header + bytes(extra), "png")
    url = item["image_url"]["url"]
    item["image_url"]["url"] = url[:27] + " \r\n\t" + url[27:].rstrip("=")
    assert proxy._estimate_patches(item, GEOMETRY) == 1600


def test_mime_jpeg_crosses_probe_boundary():
    item = image((640, 480), "JPEG", exif=b"Exif\0\0" + bytes(2048))
    header, data = item["image_url"]["url"].split(",", 1)
    item["image_url"]["url"] = header + "," + "\r\n".join(data[i : i + 76] for i in range(0, len(data), 76))
    assert proxy._estimate_patches(item, GEOMETRY) == 1200


@pytest.mark.parametrize("marker", [0x01, *range(0xD0, 0xD9)])
def test_jpeg_standalone_markers(marker):
    data = b"\xff\xd8\xff\xff" + bytes([marker]) + b"\xff\xc0\x00\x08\x08\x01\xe0\x02\x80\x00"
    assert proxy._image_size(data) == (640, 480)


@pytest.mark.parametrize("marker", [0x00, 0xD9, 0xDA])
def test_jpeg_do_not_read_past_end_or_scan(marker):
    data = b"\xff\xd8\xff" + bytes([marker]) + b"\x00\x02\xff\xc0\x00\x08\x08\x01\xe0\x02\x80\x00"
    assert proxy._image_size(data) is None


def test_jpeg_header_budget():
    def jpeg(length):
        metadata = b"\xff\xe1" + (length + 2).to_bytes(2, "big") + bytes(length)
        return inline(b"\xff\xd8" + metadata + b"\xff\xc0\x00\x08\x08\x01\xe0\x02\x80\x00")

    assert proxy._estimate_patches(jpeg(2048), GEOMETRY) == 1200
    assert proxy._estimate_patches(jpeg(60000), GEOMETRY) is None


def test_resize_bounds():
    assert proxy._estimate_patches(image((64, 64)), GEOMETRY) == 256
    assert proxy._estimate_patches(image((639, 641)), GEOMETRY) == 1600
    assert proxy._estimate_patches(image((1, 300)), GEOMETRY) is None
    header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (8192).to_bytes(4, "big") * 2
    assert proxy._estimate_patches(inline(header, "png"), GEOMETRY) == 65536


@pytest.mark.parametrize(
    "other",
    [
        {"type": "input_audio"},
        {"type": "image_url", "image_url": "https://example.org/image.png"},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,???"}},
        inline(b"\xff\xd8\xff\xe0\x00\x00"),
        inline(b"\xff\xd8\xff\xff\xff\xff"),
        inline(b"unknown"),
    ],
)
def test_whole_request_fallback(other):
    items = [image((256, 256)), image((640, 640)), other]
    assert proxy._patch_targets(items, ["a", "b"], 1, GEOMETRY) == ["b", "a", "b"]


@pytest.mark.parametrize("num_encoders,num_images", [(2, 2), (8, 12), (8, 16)])
def test_largest_image_rotates_across_fixed_size_requests(monkeypatch, num_encoders, num_images):
    urls = [f"http://e{i}" for i in range(num_encoders)]
    # Put the largest image last to check that dispatch preserves input order.
    items = [image((256, 256))] * (num_images - 1) + [image((640, 640))]
    request = {"messages": [{"content": items}]}
    session = AsyncMock()
    monkeypatch.setattr(proxy, "encode_session", session)
    monkeypatch.setattr(proxy.app.state, "patch_cursor", 0, raising=False)
    monkeypatch.setattr(proxy.app.state, "patch_geometry", GEOMETRY, raising=False)
    for i, expected in enumerate(urls + urls[:1]):
        asyncio.run(proxy._encode_fanout(request, urls, f"req-{i}", patch_balanced=True))
        assert session.post.call_args_list[-1].args[0] == expected + "/v1/chat/completions"
        session.reset_mock()


def test_balance_and_cap():
    small = image((256, 256))
    large = image((640, 640))
    assert proxy._patch_targets([small, large, small, large], ["a", "b"], 0, GEOMETRY) == ["a", "a", "b", "b"]
    # An unusually large first item must not force three items onto a different encoder.
    assert proxy._patch_targets([large, small, small, small], ["a", "b"], 0, GEOMETRY) == ["a", "b", "b", "a"]
    urls = [f"e{i}" for i in range(8)]
    assert proxy._patch_targets([small] * 13, urls, 0, GEOMETRY) == urls + urls[:5]


@pytest.mark.parametrize("mode", ["fanout", "patch-balanced"])
def test_fanout_preserves_items_and_request_ids(monkeypatch, mode):
    urls = ["http://a", "http://b"]
    items = [image((256, 256)), image((640, 640)), image((320, 320))]
    request = {"model": "example", "messages": [{"role": "user", "content": items}]}
    original = copy.deepcopy(request)
    session = AsyncMock()
    monkeypatch.setattr(proxy, "encode_session", session)
    state = proxy.app.state
    monkeypatch.setattr(state, "encoder_dispatch_mode", proxy.EncoderDispatchMode(mode), raising=False)
    monkeypatch.setattr(state, "e_urls", urls, raising=False)
    monkeypatch.setattr(state, "patch_cursor", 0, raising=False)
    monkeypatch.setattr(state, "patch_geometry", GEOMETRY, raising=False)
    for run in range(2):
        asyncio.run(proxy.fanout_encoder_primer(request, "req"))
        calls = session.post.call_args_list
        assert len(calls) == 3
        ranks = [0, 1, 0] if mode == "fanout" else [1 - run, run, 1 - run]
        for idx, call in enumerate(calls):
            assert call.args[0] == urls[ranks[idx]] + "/v1/chat/completions"
            assert call.kwargs["json"]["messages"][0]["content"] == [items[idx]]
            assert call.kwargs["headers"]["x-request-id"].startswith(f"req:{idx}:")
        assert request == original
        session.reset_mock()


def test_empty_pool():
    req = {"messages": [{"content": [image((256, 256))]}]}
    with pytest.raises(proxy.HTTPException) as error:
        asyncio.run(proxy._encode_fanout(req, [], "empty", patch_balanced=True))
    assert error.value.status_code == 503
