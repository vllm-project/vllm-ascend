# SPDX-License-Identifier: Apache-2.0
import fcntl
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

from tests.ut.base import TestBase
from vllm_ascend.worker.worker import NPUWorker


class TestNPUWorkerUninstallLock(TestBase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.kernel_dir = self.root / "opp/static_kernel"
        (self.kernel_dir / "ai_core").mkdir(parents=True)
        (self.kernel_dir / "ai_core/uninstall.sh").touch()
        self.lock_path = self.kernel_dir / "uninstall.lock"
        self.worker = NPUWorker.__new__(NPUWorker)
        env_patch = patch.dict(os.environ, {"ASCEND_HOME_PATH": str(self.root)})
        env_patch.start()
        self.addCleanup(env_patch.stop)

    def test_failed_contender_cannot_unlink_active_lock(self):
        with self.lock_path.open("w") as owner:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner_inode = os.fstat(owner.fileno()).st_ino
            with patch("subprocess.Popen") as popen:
                self.worker.uninstall_static_kernel()
            popen.assert_not_called()
            self.assertTrue(self.lock_path.exists())
            self.assertEqual(self.lock_path.stat().st_ino, owner_inode)
            with self.lock_path.open("w") as contender, self.assertRaises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_background_child_keeps_lock_until_exit(self):
        inherited_fds: list[int] = []

        def start_child(*args, **kwargs):
            for fd in kwargs.get("pass_fds", ()):
                inherited_fds.append(os.dup(fd))
            return MagicMock()

        try:
            with patch("subprocess.Popen", side_effect=start_child) as popen:
                self.worker.uninstall_static_kernel()
                self.worker.uninstall_static_kernel()
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(len(inherited_fds), 1)
                self.assertTrue(self.lock_path.exists())
                with self.lock_path.open("w") as contender, self.assertRaises(BlockingIOError):
                    fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.close(inherited_fds.pop())
            with self.lock_path.open("w") as next_owner:
                fcntl.flock(next_owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            for fd in inherited_fds:
                os.close(fd)

    def test_missing_script_does_not_create_lock_or_spawn(self):
        (self.kernel_dir / "ai_core/uninstall.sh").unlink()
        with patch("subprocess.Popen") as popen:
            self.worker.uninstall_static_kernel()
        popen.assert_not_called()
        self.assertFalse(self.lock_path.exists())

    def test_real_child_holds_lock_until_script_exits(self):
        ready = self.root / "child-ready"
        release = self.root / "allow-child-exit"
        script = self.kernel_dir / "ai_core/uninstall.sh"
        script.write_text(
            f"printf ready > {shlex.quote(str(ready))}\n"
            f"while [ ! -e {shlex.quote(str(release))} ]; do sleep 0.01; done\n"
        )
        children: list[subprocess.Popen] = []
        real_popen = subprocess.Popen

        def start_child(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child

        try:
            with patch("subprocess.Popen", side_effect=start_child):
                self.worker.uninstall_static_kernel()
            self.assertEqual(len(children), 1)
            child = children[0]
            deadline = time.monotonic() + 5
            while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue(ready.exists())
            self.assertIsNone(child.poll())
            with self.lock_path.open("w") as contender, self.assertRaises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            release.touch()
            self.assertEqual(child.wait(timeout=5), 0)
            with self.lock_path.open("w") as next_owner:
                fcntl.flock(next_owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            release.touch()
            for child in children:
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)

    def test_failed_spawn_releases_acquired_lock(self):
        with patch("subprocess.Popen", side_effect=OSError("spawn failed")):
            self.worker.uninstall_static_kernel()
        with self.lock_path.open("w") as next_owner:
            fcntl.flock(next_owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
