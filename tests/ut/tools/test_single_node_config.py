# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import unittest
from unittest.mock import patch

from tests.e2e.common.single_node.single_node_config import SingleNodeConfigLoader


class TestStartupDelay(unittest.TestCase):
    def load_case(self, **fields):
        case = {"name": "startup-delay", "model": "model", "envs": {}, "server_cmd": [], **fields}
        with (
            patch.object(SingleNodeConfigLoader, "_load_yaml", return_value={"test_cases": [case]}),
            patch("tests.e2e.common.single_node.single_node_config.get_open_port", return_value=19000),
        ):
            return SingleNodeConfigLoader.from_yaml_cases()[0]

    def test_existing_cases_have_no_delay(self):
        self.assertEqual(self.load_case().startup_delay_seconds, 0)

    def test_configured_delay_is_preserved(self):
        self.assertEqual(self.load_case(startup_delay_seconds=3600).startup_delay_seconds, 3600)

    def test_invalid_delay_is_rejected(self):
        for value in (-1, 0.5, "3600", True, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "non-negative integer"):
                self.load_case(startup_delay_seconds=value)
