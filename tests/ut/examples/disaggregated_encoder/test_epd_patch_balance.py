# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the optional patch-balanced EPD fanout."""

import asyncio
import base64
import copy
import io
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from examples.disaggregated_encoder import disagg_epd_proxy as proxy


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
    assert proxy._estimate_patches(item) == 1200


def test_extended_webp():
    header = b"RIFF" + bytes(4) + b"WEBPVP8X" + bytes(8)
    header += (639).to_bytes(3, "little") + (479).to_bytes(3, "little")
    assert proxy._estimate_patches(inline(header, "webp")) == 1200


def test_jpeg_header_budget():
    def jpeg(length):
        metadata = b"\xff\xe1" + (length + 2).to_bytes(2, "big") + bytes(length)
        return inline(b"\xff\xd8" + metadata + b"\xff\xc0\x00\x08\x08\x01\xe0\x02\x80\x00")

    assert proxy._estimate_patches(jpeg(2048)) == 1200
    assert proxy._estimate_patches(jpeg(60000)) is None


def test_resize_bounds():
    assert proxy._estimate_patches(image((64, 64))) == 256
    assert proxy._estimate_patches(image((639, 641))) == 1600
    assert proxy._estimate_patches(image((1, 300))) is None
    header = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + (8192).to_bytes(4, "big") * 2
    assert proxy._estimate_patches(inline(header, "png")) == 65536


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
    assert proxy._patch_targets(items, ["a", "b"], 1) == ["a", "b", "a"]


def test_balance_and_cap():
    small = image((256, 256))
    large = image((640, 640))
    assert proxy._patch_targets([small, large, small, large], ["a", "b"], 0) == ["a", "a", "b", "b"]
    # An unusually large first item must not force three items onto a different encoder.
    assert proxy._patch_targets([large, small, small, small], ["a", "b"], 0) == ["a", "b", "b", "a"]
    urls = [f"e{i}" for i in range(8)]
    assert proxy._patch_targets([small] * 13, urls, 0) == urls + urls[:5]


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
