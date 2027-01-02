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

import subprocess
import tempfile
import unittest
from pathlib import Path

FORMAT_SH = Path(__file__).resolve().parents[2] / "format.sh"


class TestFormatSh(unittest.TestCase):
    def test_changed_from_subdirectory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subdir = root / "sub"
            subdir.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            (root / "both.py").write_text("staged")
            (root / "deleted.py").touch()
            subprocess.run(["git", "add", "both.py", "deleted.py"], cwd=root, check=True)
            (root / "both.py").write_text("also modified")
            (root / "deleted.py").unlink()
            (root / "-new.py").touch()
            (subdir / "测试 file.py").touch()

            # Record the arguments without installing hooks or formatting the fixture.
            result = subprocess.run(
                ["bash", "-c", r'pre-commit() { printf "%s\0" "$@"; }; source "$0"', FORMAT_SH.as_posix()],
                cwd=subdir,
                capture_output=True,
                check=True,
            )
            args = result.stdout.decode().split("\0")[:-1]
            self.assertEqual(args[:2], ["run", "--files"])
            self.assertCountEqual(args[2:], ["both.py", "./-new.py", "sub/测试 file.py"])

    def test_invalid_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            for args in (["unknown"], ["all", "extra"]):
                with self.subTest(args=args):
                    result = subprocess.run(["bash", FORMAT_SH.as_posix(), *args], cwd=tmp, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(b"Usage:", result.stderr)
