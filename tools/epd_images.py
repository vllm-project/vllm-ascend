"""Prepare original image bytes for OpenAI-compatible EPD requests."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from io import BytesIO
from typing import Any


class _UnrecognizedImageFormat(ValueError):
    """The client could not determine an image MIME type."""


def _probe_image_mime(data: bytes) -> str:
    # Keep clients sending common formats independent of Pillow.
    if not data:
        raise ValueError("Expected non-empty image bytes")
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError as exc:
        raise _UnrecognizedImageFormat("Install Pillow to identify these image bytes") from exc

    try:
        with Image.open(BytesIO(data)) as image:
            mime = image.get_format_mimetype()
    except UnidentifiedImageError as exc:
        raise _UnrecognizedImageFormat("Unrecognized image bytes") from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise ValueError("Could not read image bytes") from exc
    if not mime or not mime.startswith("image/"):
        raise _UnrecognizedImageFormat("No image MIME type for the supplied image bytes")
    return mime


def _image_data_uri(data: bytes) -> str:
    # Detect the compressed format from the payload. Signed URLs often lack
    # extensions, and decoding and re-encoding here would change the input.
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        mime = _probe_image_mime(data)
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def inline_image_urls(
    messages: list[dict[str, Any]], image_bytes_by_url: Mapping[str, bytes], *, fallback_to_url: bool = False
) -> list[dict[str, Any]]:
    """Inline caller-supplied images without fetching URLs or changing the source messages.

    Only exact HTTP(S) URL matches are replaced. Pass the bytes for this
    request only, keeping the original URLs for images the client lacks.
    Set fallback_to_url only if the encoder may fetch unidentified images.
    """
    result = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            result.append(message)
            continue
        parts = list(content)
        for index, part in enumerate(content):
            if part.get("type") != "image_url":
                continue
            image = part["image_url"]
            url = image.get("url")
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                continue
            data = image_bytes_by_url.get(url)
            if data is None:
                continue
            try:
                uri = _image_data_uri(data)
            except _UnrecognizedImageFormat:
                if fallback_to_url:
                    continue
                raise
            parts[index] = {**part, "image_url": {**image, "url": uri}}
        result.append({**message, "content": parts})
    return result
