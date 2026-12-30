# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tests.e2e.common.multi_node.external_dp import runtime
from tests.e2e.common.multi_node.external_dp.external_dp_config import ExternalDPConfigLoader


class TestExternalDPMemcache(unittest.TestCase):
    def test_prefill_only_providers_keep_clients_on_all_nodes(self):
        case = (
            Path(__file__).resolve().parents[2]
            / "SIT/cases/models/configs/GLM/full_model/GLM-5.4-W8A8-A3-ALL-COMBINED.yaml"
        )
        config = ExternalDPConfigLoader.from_yaml(str(case), cluster_ips=[f"192.0.2.{i}" for i in range(1, 5)])
        with (
            TemporaryDirectory() as directory,
            patch.object(runtime, "get_current_hardware_profile") as profile,
            patch.object(runtime.ExternalDPMemcacheManager, "_start_service"),
            patch.object(runtime.ExternalDPMemcacheManager, "_wait_ready"),
            patch.object(runtime.utils, "run_standalone_memcache") as provider,
        ):
            profile.return_value.memcache_requires_standalone = True
            for index in range(config.num_nodes):
                with self.subTest(index=index):
                    provider.reset_mock()
                    with runtime.ExternalDPMemcacheManager(
                        config=config, current_node_index=index, log_root=Path(directory)
                    ) as manager:
                        client = Path(manager.server_envs["MMC_LOCAL_CONFIG_PATH"]).read_text(encoding="utf-8")
                        self.assertIn("ock.mmc.local_service.dram.size = 0GB", client)
                        if index < 2:
                            provider_config = provider.call_args.args[0].read_text(encoding="utf-8")
                            self.assertIn("ock.mmc.local_service.dram.size = 256GB", provider_config)
                        else:
                            provider.assert_not_called()
            manager.pool_config.pop("standalone_on_prefill_only")
            with manager:
                provider.assert_called_once()
