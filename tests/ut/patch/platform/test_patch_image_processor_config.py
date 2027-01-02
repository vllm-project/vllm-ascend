# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from vllm.config import model as model_config
from vllm.transformers_utils import config

from vllm_ascend.patch.platform import patch_image_processor_config as image_config


class TestImageProcessorConfig(unittest.TestCase):
    @patch.object(image_config.envs, "VLLM_USE_MODELSCOPE", False)
    def test_huggingface_passthrough(self):
        expected = {"image_mean": [0.5] * 3}
        with patch.object(config, "get_image_processor_config", return_value=expected) as read:
            result = model_config.get_hf_image_processor_config(
                "org/model", hf_token=True, revision="v1", subfolder="vl"
            )
        self.assertEqual(result, expected)
        read.assert_called_once_with("org/model", token=True, revision="v1", subfolder="vl")

    @patch.object(image_config.envs, "VLLM_USE_MODELSCOPE", True)
    def test_modelscope_config(self):
        expected = {"image_mean": [0.5] * 3, "image_std": [0.25] * 3}
        with TemporaryDirectory() as path:
            Path(path, "preprocessor_config.json").write_text(json.dumps(expected), encoding="utf-8")
            downloader = Mock()
            downloader.snapshot_download.return_value = path
            with patch.dict(sys.modules, {"modelscope.hub.snapshot_download": downloader}):
                with patch.object(
                    config, "get_image_processor_config", wraps=config.get_image_processor_config
                ) as read:
                    self.assertEqual(model_config.get_hf_image_processor_config(Path(path)), expected)
                    self.assertEqual(read.call_args.args[0], path)
                downloader.snapshot_download.assert_not_called()
                self.assertEqual(config.get_hf_image_processor_config("org/model", revision="v1"), expected)
                downloader.snapshot_download.assert_called_once_with(
                    model_id="org/model", revision="v1", allow_file_pattern=["*config*.json"]
                )
                downloader.snapshot_download.side_effect = OSError("offline")
                with patch.object(config, "get_image_processor_config") as read:
                    self.assertEqual(model_config.get_hf_image_processor_config("org/model"), {})
                    read.assert_not_called()
