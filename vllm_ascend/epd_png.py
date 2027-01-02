# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in RGB PNG path for the Qwen encoder. Retain PIL media and image hash keys."""

from copy import copy
from importlib import import_module
from io import BytesIO
from types import ModuleType

import numpy as np
import torch
from PIL import Image
from vllm import envs
from vllm.multimodal.image import open_image
from vllm.multimodal.media.base import MediaWithBytes
from vllm.multimodal.media.connector import MEDIA_CONNECTOR_REGISTRY, MediaConnector
from vllm.multimodal.media.image import ImageMediaIO

try:
    cv2: ModuleType | None = import_module("cv2")
except (ImportError, OSError):
    cv2 = None


# Bound the additional CHW storage and avoid a second decoder for small images.
_MIN_FAST_PIXELS = 256 * 256
_MAX_FAST_PIXELS = 6_000_000
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHUNK_OVERHEAD = 12  # length, type, CRC
_EXIF_ORIENTATION = 274


def _eligible(data: bytes) -> bool:
    # Only accept EXIF that Pillow can read before decoding.
    # Exclude animation, transparency metadata and text chunks.
    # IHDR contains the bit depth and colour type at offsets 24 and 25.
    if len(data) < 26 or not data.startswith(_PNG_SIGNATURE) or data[24] != 8 or data[25] not in (2, 6):
        return False
    pos = len(_PNG_SIGNATURE)
    seen_data = seen_exif = False
    while pos + _CHUNK_OVERHEAD <= len(data):
        size = int.from_bytes(data[pos : pos + 4], "big")
        chunk = data[pos + 4 : pos + 8]
        pos += size + _CHUNK_OVERHEAD
        if chunk == b"IEND":
            return seen_data and size == 0 and pos == len(data)
        if chunk == b"eXIf":
            if seen_data or seen_exif:
                return False
            seen_exif = True
        elif chunk == b"IDAT":
            seen_data = True
        elif chunk not in (b"IHDR", b"sRGB", b"gAMA", b"cHRM", b"pHYs", b"bKGD", b"iCCP", b"tIME"):
            return False
    return False


def _to_rgb(image: Image.Image, data: bytes) -> Image.Image | None:
    if cv2 is None:
        return None
    w, h = image.size
    try:
        if "exif" in image.info and image.getexif().get(_EXIF_ORIENTATION, 1) != 1:
            return None
        image.verify()
        pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        channels = 4 if image.mode == "RGBA" else 3
        if pixels is None or pixels.dtype != np.uint8 or pixels.shape != (h, w, channels):
            return None
        if channels == 4 and pixels[..., 3].min() != 255:
            return None
        # Keep the same PIL and MediaWithBytes public API for hashing and parsing.
        rgb = Image.frombytes("RGB", (w, h), pixels, "raw", "BGRX" if channels == 4 else "BGR")
        if channels == 3:
            rgb.info.update(image.info)
        # Keep an ordinary PIL image for identity and hashing. Use the decoder
        # output directly instead of converting PIL back to packed RGB later.
        chw = np.empty((3, h, w), dtype=np.uint8)
        cv2.mixChannels([pixels], list(chw), [2, 0, 1, 1, 0, 2])
        prepared = torch.from_numpy(chw)
        prepared._ascend_epd_prepared = True
        rgb._ascend_epd_chw = prepared
        return rgb
    except (cv2.error, KeyError, ValueError, TypeError, OSError, SyntaxError, RuntimeError):
        return None


class EncoderImageIO(ImageMediaIO):
    def load_bytes(self, data: bytes) -> MediaWithBytes[Image.Image | torch.Tensor]:
        if (
            cv2 is None
            or self.image_mode != "RGB"
            or getattr(self, "image_backend", "pil") != "pil"
            or not _eligible(data)
        ):
            return super().load_bytes(data)
        try:
            image = open_image(BytesIO(data))
        except (OSError, SyntaxError, RuntimeError, Image.DecompressionBombError):
            return super().load_bytes(data)
        w, h = image.size
        if (
            image.mode not in ("RGB", "RGBA")
            or min(h, w) <= 4
            or image.is_animated
            or not _MIN_FAST_PIXELS <= w * h <= _MAX_FAST_PIXELS
            or 0 < envs.VLLM_MAX_IMAGE_PIXELS < w * h
        ):
            return super().load_bytes(data)
        # Preserve vLLM's accounting and never charge the same image twice.
        if self.decoded_budget is not None:
            self.decoded_budget.charge(w * h * 4)
        converted = _to_rgb(image, data)
        if converted is None:
            fallback = copy(self)
            fallback.decoded_budget = None
            return ImageMediaIO.load_bytes(fallback, data)
        config = (
            None
            if image.mode == "RGB"
            else {
                "image_mode": "RGB",
                "rgba_background_color": self.rgba_background_color,
            }
        )
        return MediaWithBytes(converted, data, config)


@MEDIA_CONNECTOR_REGISTRY.register("ascend_epd_png")
class EncoderPNGConnector(MediaConnector):
    def _image_io(self, image_mode: str | None = "RGB") -> EncoderImageIO:
        return EncoderImageIO(
            **({"image_mode": image_mode} | self.media_io_kwargs.get("image", {})),
            decoded_budget=self.decoded_budget,
        )
