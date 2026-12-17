import base64
import unittest
from copy import deepcopy
from io import BytesIO
from typing import Any

from PIL import Image

from tools.epd_images import inline_image_urls


class TestInlineImageUrls(unittest.TestCase):
    def test_mixed_request_preserves_order_identifiers_and_original_bytes(self):
        url = "https://media.example/img.jpg?sig=first"
        other = "https://media.example/img.jpg?sig=second"
        png = b"\x89PNG\r\n\x1a\n\x00\xff"
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": "Describe each image."},
            {
                "role": "user",
                "name": "reader",
                "content": [
                    {"type": "text", "text": "Compare."},
                    {"type": "image_url", "uuid": "a", "image_url": {"url": url, "detail": "low"}},
                    {"type": "image_url", "image_url": {"url": other}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "image_url", "uuid": "b", "image_url": {"url": url}},
                ],
            },
            {"role": "assistant", "content": None, "tool_calls": []},
        ]
        original = deepcopy(messages)
        result = inline_image_urls(messages, {url: png})
        self.assertEqual(messages, original)
        expected = deepcopy(messages)
        for index in (1, 4):
            expected[1]["content"][index]["image_url"]["url"] = (
                "data:image/png;base64," + base64.b64encode(png).decode()
            )
        self.assertEqual(result, expected)
        self.assertEqual(inline_image_urls(result, {url: png}), result)

    def test_format_comes_from_bytes_for_each_image(self):
        jpeg = b"\xff\xd8\xff\xe0\xff\xd9"
        webp = b"RIFF\x04\x00\x00\x00WEBP"
        samples = {"jpeg": jpeg, "webp": webp}
        for fmt in ("GIF", "BMP", "TIFF"):
            stream = BytesIO()
            Image.new("RGB", (3, 2), "red").save(stream, format=fmt)
            samples[fmt.lower()] = stream.getvalue()
        images = {f"https://media.example/{i}?sig=a": raw for i, raw in enumerate(samples.values())}
        content = [{"type": "image_url", "image_url": {"url": url}} for url in images]
        messages = [{"role": "user", "content": content}]
        result = inline_image_urls(messages, images)
        self.assertEqual(len(result[0]["content"]), len(samples))
        for item, (mime, raw) in zip(result[0]["content"], samples.items()):
            prefix, payload = item["image_url"]["url"].split(",", 1)
            self.assertEqual(prefix, f"data:image/{mime};base64")
            self.assertEqual(base64.b64decode(payload, validate=True), raw)

    def test_missing_bytes_pass_through_and_invalid_bytes_fail_locally(self):
        url = "https://media.example/3"
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]
        self.assertEqual(inline_image_urls(messages, {}), messages)
        for data in (b"", b"not an image", b"RIFF\x04\x00\x00\x00WAVE", b"BM" + bytes(16)):
            with self.assertRaisesRegex(ValueError, "image bytes"):
                inline_image_urls(messages, {url: data})

    def test_explicit_url_fallback_only_skips_unidentified_images(self):
        known, unknown = "http://media.example/1", "https://media.example/2"
        content = [{"type": "image_url", "image_url": {"url": url}} for url in (unknown, known)]
        messages = [{"role": "user", "content": content}]
        images = {unknown: b"unknown format", known: b"\xff\xd8\xff\xe0\xff\xd9"}
        result = inline_image_urls(messages, images, fallback_to_url=True)
        self.assertEqual(result[0]["content"][0], content[0])
        self.assertTrue(result[0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        with self.assertRaisesRegex(ValueError, "image bytes"):
            inline_image_urls(messages, {known: b""}, fallback_to_url=True)
