# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from vllm.v1.core import kv_cache_planning
from vllm.v1.engine import core as engine_core

import vllm_ascend.patch.platform.patch_kv_cache_planning  # noqa: F401


class TestPatchKVCachePlanning(unittest.TestCase):
    def test_engine_propagates_version_specific_cache_metadata(self):
        configs = [
            SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=[])]),
            SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["layer.0"])]),
        ]
        vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=2,
                tensor_parallel_size=1,
                prefill_context_parallel_size=1,
            )
        )
        self.assertIsNot(engine_core.plan_kv_cache, kv_cache_planning.plan_kv_cache)
        scheduler = SimpleNamespace()
        configs[0].scheduler_metadata_fields = ("kv_transfer_config",)
        configs[0].kv_transfer_config = object()
        configs[0].worker_only = object()
        with patch.object(kv_cache_planning, "plan_kv_cache", return_value=(scheduler, configs)) as original:
            planned, workers = engine_core.plan_kv_cache(vllm_config, [{}, {}], [0, 0], [])
        original.assert_called_once_with(vllm_config, [{}, {}], [0, 0], [])
        self.assertIs(planned, scheduler)
        self.assertIs(workers, configs)
        self.assertIs(planned.kv_transfer_config, configs[0].kv_transfer_config)
        self.assertFalse(hasattr(planned, "worker_only"))
        for config in (planned, *workers):
            self.assertFalse(hasattr(config, "pp_group_owner_stages"))

    def test_pp_reuse_protocol_is_global_but_budgets_stay_local(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
            LAYERWISE_REUSE_BACKING_BYTES,
            get_layerwise_reuse_backing_bytes,
            layerwise_reuse_enabled,
        )

        parallel = SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=1, prefill_context_parallel_size=1)
        runtime = SimpleNamespace(parallel_config=parallel)
        for budgets in [(None, 4096), (2048, None), (None, None), (2048, 4096)]:
            with self.subTest(budgets=budgets):
                workers = [
                    SimpleNamespace(
                        kv_cache_groups=[],
                        scheduler_metadata_fields=("kv_transfer_config",),
                        kv_transfer_config=SimpleNamespace(
                            kv_connector_extra_config={} if size is None else {LAYERWISE_REUSE_BACKING_BYTES: size}
                        ),
                    )
                    for size in budgets
                ]
                with patch.object(kv_cache_planning, "plan_kv_cache", return_value=(SimpleNamespace(), workers)):
                    scheduler, planned = engine_core.plan_kv_cache(runtime, [{}, {}], [0, 0], [])
                self.assertEqual(layerwise_reuse_enabled(scheduler), any(budgets))
                self.assertEqual([layerwise_reuse_enabled(w) for w in planned], [any(budgets)] * 2)
                self.assertEqual(tuple(map(get_layerwise_reuse_backing_bytes, planned)), budgets)
