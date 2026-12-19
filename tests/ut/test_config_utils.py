# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Behavior of the lightweight ``vllm_ascend.config_utils.config`` decorator."""

import unittest

from pydantic import ConfigDict, ValidationError
from pydantic.fields import Field as PydanticField

from vllm_ascend.config_utils import config


class TestConfigDecorator(unittest.TestCase):
    def test_direct_application_builds_an_forbidding_dataclass(self):
        class Sample:
            value: int = 0
            name: str = "default"

        decorated = config(Sample)
        self.assertEqual(decorated().name, "default")
        self.assertEqual(decorated(value=2).value, 2)
        # Unknown keys are rejected by the default extra="forbid".
        with self.assertRaises(ValidationError):
            decorated(value=1, unexpected=3)

    def test_bare_and_called_decorator_forms(self):
        @config
        class Bare:
            size: int = 1

        @config()
        class Called:
            size: int = 1

        self.assertEqual(Bare().size, 1)
        self.assertEqual(Called(size=4).size, 4)
        # Lax int coercion still validates unparsable values.
        with self.assertRaises(ValidationError):
            Bare(size="not-a-number")

    def test_explicit_config_replaces_the_forbid_default(self):
        @config(config=ConfigDict(extra="allow"))
        class Loose:
            size: int = 1

        instance = Loose(size=2, extra_key="kept")
        self.assertEqual(instance.size, 2)
        self.assertEqual(instance.extra_key, "kept")

    def test_pydantic_field_constraints_are_enforced(self):
        @config
        class Bounded:
            num: int = PydanticField(default=1, gt=0)

        self.assertEqual(Bounded().num, 1)
        with self.assertRaises(ValidationError):
            Bounded(num=0)


if __name__ == "__main__":
    unittest.main()