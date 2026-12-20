#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

import inspect
import os

import vllm_ascend.envs as envs_ascend
from tests.ut.base import TestBase


def _boolean_env_var_names() -> set[str]:
    """Derive the set of boolean env vars from their handlers.

    Keeping this derivation in the test avoids carrying test-only metadata in
    ``vllm_ascend/envs.py``, while still detecting a newly added boolean
    variable that no case covers.
    """
    return {name for name, handler in envs_ascend.env_variables.items() if "_bool_env(" in inspect.getsource(handler)}


class TestEnvVariables(TestBase):
    def setUp(self):
        self.env_vars = list(envs_ascend.env_variables.keys())
        self.boolean_vars = _boolean_env_var_names()

    def test_env_vars_behavior(self):
        for var_name in self.env_vars:
            with self.subTest(var=var_name):
                original_val = os.environ.get(var_name)
                var_handler = envs_ascend.env_variables[var_name]

                try:
                    if var_name in os.environ:
                        del os.environ[var_name]
                    self.assertEqual(getattr(envs_ascend, var_name), var_handler())

                    handler_source = inspect.getsource(var_handler)
                    if var_name in self.boolean_vars or "_strict_binary_env(" in handler_source:
                        test_vals = ["1", "0"]
                    elif any(token in handler_source for token in ("int(", "_int_env(", "_positive_int_env(")):
                        test_vals = ["123", "456"]
                    elif "_float_env(" in handler_source:
                        test_vals = ["0.5", "0.25"]
                    else:
                        test_vals = [f"test_{var_name}", f"custom_{var_name}"]

                    for test_val in test_vals:
                        os.environ[var_name] = test_val
                        self.assertEqual(getattr(envs_ascend, var_name), var_handler())

                finally:
                    if original_val is None:
                        os.environ.pop(var_name, None)
                    else:
                        os.environ[var_name] = original_val

    def test_import_hot_pages_sentinel_and_int_minimum(self):
        # IMPORT_HOT_PAGES uses -1 as the "keep Core's rule" sentinel, so its
        # parser must admit -1 while still rejecting anything below it. The
        # other count variables keep the non-negative lower bound.
        hot = "VLLM_ASCEND_HISPARSE_IMPORT_HOT_PAGES"
        defer = "VLLM_ASCEND_HISPARSE_DEFERRED_RESTORE"
        saved = {k: os.environ.get(k) for k in (hot, defer)}
        try:
            for val, expected in (("-1", -1), ("0", 0), ("8", 8), (" 8 ", 8)):
                os.environ[hot] = val
                self.assertEqual(getattr(envs_ascend, hot), expected)
            os.environ.pop(hot, None)
            self.assertEqual(getattr(envs_ascend, hot), -1)
            os.environ[hot] = ""
            self.assertEqual(getattr(envs_ascend, hot), -1)
            for bad in ("-2", "abc", "1.5"):
                os.environ[hot] = bad
                with self.assertRaises(ValueError) as ctx:
                    getattr(envs_ascend, hot)
                self.assertIn(hot, str(ctx.exception))
            # A plain count variable still rejects negatives.
            os.environ[defer] = "-1"
            with self.assertRaises(ValueError) as ctx:
                getattr(envs_ascend, defer)
            self.assertIn(defer, str(ctx.exception))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_dir_and_getattr(self):
        self.assertEqual(sorted(envs_ascend.__dir__()), sorted(self.env_vars))
        for var_name in self.env_vars:
            with self.subTest(var=var_name):
                getattr(envs_ascend, var_name)

    def test_boolean_env_parsing_and_invalid_values(self):
        # Only 0/1 are accepted; every other value must fail loudly.
        rejected = ["true", "false", "yes", "no", "on", "off", "2", "enabled"]
        # The expected defaults are spelled out on purpose: deriving them from
        # the implementation would let a wrong default still pass the assertions
        # below.
        expected_defaults = {
            "COMPILE_CUSTOM_KERNELS": True,
            "VERBOSE": False,
            "VLLM_ASCEND_HISPARSE_MAPPED_RESTORE_ON_HOST_WRITER": True,
            "VLLM_ASCEND_HISPARSE_ADMISSION_HOLD": True,
            "VLLM_ASCEND_HISPARSE_RESIDENCY_HEAL": False,
        }
        # Fail loudly if a boolean variable is added without covering it here.
        self.assertEqual(set(expected_defaults), self.boolean_vars)

        for var_name, expected_default in expected_defaults.items():
            with self.subTest(var=var_name):
                original_val = os.environ.get(var_name)
                try:
                    # Accepted values, including surrounding whitespace.
                    os.environ[var_name] = "1"
                    self.assertIs(getattr(envs_ascend, var_name), True)
                    os.environ[var_name] = "0"
                    self.assertIs(getattr(envs_ascend, var_name), False)
                    os.environ[var_name] = " 1 "
                    self.assertIs(getattr(envs_ascend, var_name), True)

                    # Unset and empty values (the latter is common with
                    # `export VAR=`) must both yield the documented default.
                    os.environ.pop(var_name, None)
                    self.assertIs(getattr(envs_ascend, var_name), expected_default)
                    os.environ[var_name] = ""
                    self.assertIs(getattr(envs_ascend, var_name), expected_default)

                    # Everything else is rejected, and the error names the
                    # variable so users can locate the offending export.
                    for val in rejected:
                        os.environ[var_name] = val
                        with self.assertRaises(ValueError) as ctx:
                            getattr(envs_ascend, var_name)
                        self.assertIn(var_name, str(ctx.exception))
                finally:
                    if original_val is None:
                        os.environ.pop(var_name, None)
                    else:
                        os.environ[var_name] = original_val
