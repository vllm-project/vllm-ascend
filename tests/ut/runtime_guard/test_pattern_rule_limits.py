#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#

import json
import unittest
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from vllm_ascend.observability.runtime_guard.native_pattern import rules


class TestPatternRuleLimits(unittest.TestCase):
    def test_unsupported_packaged_rules_fail_at_load(self):
        original = (Path(rules.__file__).parent / "resources" / "pattern.json").read_text(encoding="utf-8")
        cases = (
            ("feature_windows", "wrep_long", 4096, "wrep_long"),
            ("feature_windows", "sdup", 17, "sdup"),
            ("exact", "pmin", 501, "pmin"),
            ("exact", "pmax", 1201, "pmax"),  # 6005 fits in the raw ring but leaves too little room for the block.
            ("exact", "copies", 2**31, "copies"),
        )
        with TemporaryDirectory() as tmp:
            for idx, (section, key, value, error) in enumerate(cases):
                with self.subTest(section=section, key=key, value=value):
                    cfg = json.loads(original)
                    target = cfg["exact"][0] if section == "exact" else cfg[section]
                    target[key] = value
                    path = Path(tmp) / f"{idx}.json"
                    path.write_text(json.dumps(cfg), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        rules.load_pattern_rules(str(path))

    def test_native_rejects_invalid_compiled_rules(self):
        name = "vllm_ascend.observability.runtime_guard.native_pattern._pattern_native"
        try:
            detector = import_module(name).Detector
        except ModuleNotFoundError as exc:
            if exc.name != name:
                raise
            self.skipTest("native pattern extension unavailable")
        compiled = rules.load_pattern_rules()
        column: np.ndarray = np.zeros(1, dtype=np.int32)
        for key, index, value, error in (
            ("exact_params", (0, 2), 0, "exact"),
            ("exact_params", (0, 1), 2**31 - 1, "exact"),
            ("feature_windows", 4, 4096, "feature_windows"),
        ):
            with self.subTest(key=key, index=index):
                params = dict(compiled)
                params[key] = params[key].copy()
                params[key][index] = value
                with self.assertRaisesRegex(ValueError, error):
                    detector(
                        *([column] * 6),
                        -1,
                        params["exact_params"],
                        params["run_max_threshold"],
                        params["feature_windows"],
                        params["atom_meta"],
                        params["atom_thr"],
                        params["persist"],
                    )
