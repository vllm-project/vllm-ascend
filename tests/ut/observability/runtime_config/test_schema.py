# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Declarative detector-section schema coercion and validation gates."""

import unittest

from vllm_ascend.observability.runtime_config.schema import (
    ConfigField,
    DetectorSchema,
    coerce_bool_inplace,
    coerce_float,
    coerce_int,
    coerce_list_int,
    validate_detector_section,
)

SCHEMA = DetectorSchema(
    section_key="sec",
    fields=(
        ConfigField(name="enabled", default=True, kind="bool"),
        ConfigField(name="threshold", default=5, kind="int", min_value=1),
        ConfigField(name="ratio", default=0.5, kind="float", min_value=0.0, max_value=1.0),
        ConfigField(name="ids", default=[], kind="list_int"),
    ),
)


class TestSchemaDescriptors(unittest.TestCase):
    def test_defaults_dict_and_param_keys(self):
        self.assertEqual(SCHEMA.defaults_dict(), {"enabled": True, "threshold": 5, "ratio": 0.5, "ids": []})
        self.assertEqual(SCHEMA.param_keys(), frozenset({"enabled", "threshold", "ratio", "ids"}))


class TestCoerceBoolInplace(unittest.TestCase):
    def test_none_and_bool_untouched(self):
        for container in ({}, {"k": None}, {"k": True}, {"k": False}):
            with self.subTest(container=container):
                coerce_bool_inplace(container, "k", "f")
        self.assertEqual({}, {})

    def test_zero_one_convert(self):
        container = {"k": 0}
        coerce_bool_inplace(container, "k", "f")
        self.assertIs(container["k"], False)
        container = {"k": 1}
        coerce_bool_inplace(container, "k", "f")
        self.assertIs(container["k"], True)

    def test_other_values_rejected_with_field_path(self):
        for val in (2, -1, "true", 0.5):
            with self.subTest(val=val):
                with self.assertRaisesRegex(ValueError, "det\\.k must be bool"):
                    coerce_bool_inplace({"k": val}, "k", "det.k")


class TestCoerceInt(unittest.TestCase):
    def test_int_passthrough_and_negative(self):
        self.assertEqual(coerce_int(3, "f"), 3)
        self.assertEqual(coerce_int(-5, "f"), -5)

    def test_integer_valued_float_narrows(self):
        out = coerce_int(2.0, "f")
        self.assertEqual(out, 2)
        self.assertIsInstance(out, int)

    def test_bool_rejected(self):
        for val in (True, False):
            with self.subTest(val=val):
                with self.assertRaisesRegex(ValueError, "must be a number"):
                    coerce_int(val, "f")

    def test_non_numbers_and_nan_rejected(self):
        for val in ("3", [3], None, float("nan")):
            with self.subTest(val=val):
                with self.assertRaisesRegex(ValueError, "must be a number"):
                    coerce_int(val, "f")

    def test_fractional_float_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be an integer"):
            coerce_int(1.5, "f")

    def test_min_value_boundary(self):
        self.assertEqual(coerce_int(1, "f", min_value=1), 1)
        with self.assertRaisesRegex(ValueError, "must be >= 1, got 0"):
            coerce_int(0, "f", min_value=1)


class TestCoerceFloat(unittest.TestCase):
    def test_int_widens_and_float_passthrough(self):
        out = coerce_float(2, "f")
        self.assertEqual(out, 2.0)
        self.assertIsInstance(out, float)
        self.assertEqual(coerce_float(2.5, "f"), 2.5)

    def test_rejections(self):
        for val in (True, "1.0", None, float("nan"), [1.0]):
            with self.subTest(val=val):
                with self.assertRaisesRegex(ValueError, "must be a number"):
                    coerce_float(val, "f")

    def test_min_max_boundaries_inclusive(self):
        self.assertEqual(coerce_float(1.0, "f", min_value=1.0, max_value=1.0), 1.0)
        with self.assertRaisesRegex(ValueError, "must be >= 1.0"):
            coerce_float(0.9, "f", min_value=1.0)
        with self.assertRaisesRegex(ValueError, "must be <= 1.0"):
            coerce_float(1.1, "f", max_value=1.0)


class TestCoerceListInt(unittest.TestCase):
    def test_none_and_empty(self):
        self.assertEqual(coerce_list_int(None, "f"), [])
        self.assertEqual(coerce_list_int([], "f"), [])

    def test_tuple_becomes_list(self):
        out = coerce_list_int((-1, 0, 7), "f")
        self.assertEqual(out, [-1, 0, 7])
        self.assertIsInstance(out, list)

    def test_non_sequence_rejected_with_type_name(self):
        for raw, type_name in (("12", "str"), (5, "int"), ({"a": 1}, "dict")):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, f"must be a list of ints, got {type_name}"):
                    coerce_list_int(raw, "f")

    def test_element_validation(self):
        cases = (
            ([1, True], r"f\[1\] must be int, got True"),
            ([1.0], r"f\[0\] must be int, got 1.0"),
            (["x"], r"f\[0\] must be int, got 'x'"),
        )
        for raw, pattern in cases:
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, pattern):
                    coerce_list_int(raw, "f")


class TestValidateDetectorSection(unittest.TestCase):
    def test_empty_section_filled_with_defaults(self):
        section: dict = {}
        validate_detector_section(SCHEMA, section)
        self.assertEqual(
            section,
            {"enabled": True, "threshold": 5, "ratio": 0.5, "ids": []},
        )

    def test_none_values_replaced_by_defaults(self):
        section = {"enabled": None, "threshold": None, "ratio": None, "ids": None}
        validate_detector_section(SCHEMA, section)
        self.assertEqual(
            section,
            {"enabled": True, "threshold": 5, "ratio": 0.5, "ids": []},
        )

    def test_bool_field_coerced_in_place(self):
        section = {"enabled": 0, "threshold": 5, "ratio": 0.5, "ids": []}
        validate_detector_section(SCHEMA, section)
        self.assertIs(section["enabled"], False)

    def test_int_field_min_enforced(self):
        section = {"enabled": True, "threshold": 0, "ratio": 0.5, "ids": []}
        with self.assertRaisesRegex(ValueError, "detector\\.sec\\.threshold must be >= 1"):
            validate_detector_section(SCHEMA, section)

    def test_float_field_max_enforced(self):
        section = {"enabled": True, "threshold": 5, "ratio": 1.5, "ids": []}
        with self.assertRaisesRegex(ValueError, "detector\\.sec\\.ratio must be <= 1.0"):
            validate_detector_section(SCHEMA, section)

    def test_list_int_field_validated(self):
        section = {"enabled": True, "threshold": 5, "ratio": 0.5, "ids": "x"}
        with self.assertRaisesRegex(ValueError, "detector\\.sec\\.ids must be a list of ints"):
            validate_detector_section(SCHEMA, section)

    def test_unknown_kind_rejected(self):
        schema = DetectorSchema(section_key="s", fields=(ConfigField(name="bad", default=1, kind="str"),))
        with self.assertRaisesRegex(ValueError, "unknown ConfigField.kind 'str'"):
            validate_detector_section(schema, {"bad": 1})

    def test_action_override_keys_untouched(self):
        section = {"enabled": True, "threshold": 5, "ratio": 0.5, "ids": [], "action": "log"}
        validate_detector_section(SCHEMA, section)
        self.assertEqual(section["action"], "log")


if __name__ == "__main__":
    unittest.main()