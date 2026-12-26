#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    memcache_backend as memcache_module,
)


class TestMemcacheLazyInitProtocol(unittest.TestCase):
    PROTOCOL_KEY = "ock.mmc.local_service.protocol"

    def _build_backend(self, protocol: str | None, lazy_init: bool = True):
        with tempfile.NamedTemporaryFile("w", suffix=".conf", delete=False, encoding="utf-8") as handle:
            if protocol is not None:
                handle.write(f"{self.PROTOCOL_KEY} = {protocol}\n")
        self.addCleanup(os.unlink, handle.name)
        env = {key: value for key, value in os.environ.items() if key != "MF_DEVICE_UB_QOS"}
        env["MMC_LOCAL_CONFIG_PATH"] = handle.name
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(memcache_module.MemcacheBackend, "_setup_store") as setup_store,
        ):
            setup_store.return_value = MagicMock(name="store")
            backend = memcache_module.MemcacheBackend(MagicMock(), device_id=0, lazy_init=lazy_init)
        return backend, setup_store

    def test_a2_device_rdma_disables_lazy_init(self):
        for protocol in ("device_rdma", "host_rdma", None):
            with self.subTest(protocol=protocol):
                backend, setup_store = self._build_backend(protocol, lazy_init=True)
                self.assertFalse(backend._lazy_init)
                self.assertTrue(backend._store_initialized)
                self.assertIs(backend.store, setup_store.return_value)
                setup_store.assert_called_once_with()

    def test_device_sdma_enables_lazy_init(self):
        backend, setup_store = self._build_backend("device_sdma", lazy_init=True)
        self.assertTrue(backend._lazy_init)
        self.assertFalse(backend._store_initialized)
        self.assertIsNone(backend.store)
        setup_store.assert_not_called()
        self.assertEqual(backend.exists(["block"]), [0])

    def test_explicit_non_lazy_init_always_initializes_store(self):
        backend, setup_store = self._build_backend("device_sdma", lazy_init=False)
        self.assertFalse(backend._lazy_init)
        self.assertTrue(backend._store_initialized)
        setup_store.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
