# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the opt-in EPD PNG connector."""

from io import BytesIO
from unittest import TestCase, skipIf
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
from vllm import envs
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.media.image import ImageMediaIO

from vllm_ascend import epd_png


def _encode(image, **kwargs):
    buffer = BytesIO()
    image.save(buffer, format="PNG", **kwargs)
    return buffer.getvalue()


class TestEncoderImageIO(TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (256, 256), (12, 139, 225))

    def _check(self, data, fast, **kwargs):
        expected = ImageMediaIO(**kwargs).load_bytes(data)
        budget = Mock()
        actual = epd_png.EncoderImageIO(decoded_budget=budget, **kwargs).load_bytes(data)
        self.assertEqual(actual.original_bytes, data)
        self.assertEqual(actual.io_config, expected.io_config)
        self.assertEqual(actual.media.size, expected.media.size)
        self.assertEqual(actual.media.mode, expected.media.mode)
        self.assertEqual(actual.media.tobytes(), expected.media.tobytes())
        self.assertEqual(
            MultiModalHasher.hash_kwargs("sha256", image=actual), MultiModalHasher.hash_kwargs("sha256", image=expected)
        )
        budget.charge.assert_called_once_with(expected.media.width * expected.media.height * 4)
        prepared = getattr(actual.media, "_ascend_epd_chw", None)
        self.assertEqual(prepared is not None, fast)
        if prepared is not None:
            np.testing.assert_array_equal(prepared.numpy(), np.asarray(expected.media).transpose(2, 0, 1))

    @skipIf(epd_png.cv2 is None, "OpenCV unavailable")
    def test_rgb_and_opaque_rgba_keep_pixels_and_hash(self):
        for mode in ("RGB", "RGBA"):
            with self.subTest(mode=mode):
                self._check(_encode(self.image.convert(mode)), True)

    def test_fallback_charges_once(self):
        exif = Image.Exif()
        exif[274] = 6
        rgba = self.image.convert("RGBA")
        rgba.putpixel((10, 20), (255, 55, 0, 100))
        for name, data in (
            ("alpha", _encode(rgba)),
            ("rotation", _encode(self.image, exif=exif)),
            ("palette", _encode(self.image.convert("P"))),
            ("below minimum", _encode(self.image.crop((0, 0, 255, 256)))),
            ("colour key", _encode(self.image, transparency=(12, 139, 225))),
        ):
            with self.subTest(name=name):
                self._check(data, False, rgba_background_color=(11, 44, 22))

    def test_unavailable_decoder_and_mode_override(self):
        data = _encode(self.image)
        with patch.object(epd_png, "cv2", None):
            self._check(data, False)
        self._check(data, False, image_mode="L")
        decoder = epd_png.EncoderImageIO()
        decoder.image_backend = "torchcodec"
        with patch.object(ImageMediaIO, "load_bytes", return_value="delegated"):
            self.assertEqual(decoder.load_bytes(data), "delegated")

    def test_pixel_limit_precedes_decode_and_budget(self):
        budget = Mock()
        with patch.object(envs, "VLLM_MAX_IMAGE_PIXELS", 65535), self.assertRaises(ValueError):
            epd_png.EncoderImageIO(decoded_budget=budget).load_bytes(_encode(self.image))
        budget.charge.assert_not_called()
