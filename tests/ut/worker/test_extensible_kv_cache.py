# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config import CacheConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker import extensible_kv_cache, gpu_worker
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.patch.platform import patch_extensible_kv_cache as adapter
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.worker import NPUWorker


class TestExtensibleConfig(unittest.TestCase):
    def test_resolution(self):
        for feature in (
            None,
            "default",
            "kv_cache_memory_bytes",
            "num_gpu_blocks_override",
            "enable_elastic_ep",
            "kv_transfer_config",
            "legacy IPC",
            "custom_mem_pool",
            "KVPP",
            "sparse_kv_offload_config",
            "xlite_graph_config",
            "hisparse_config",
            "non-standard",
        ):
            with (
                self.subTest(feature=feature),
                patch.object(adapter, "current_platform", device_type="npu"),
                patch("vllm.platforms.current_platform") as platform,
                patch.object(adapter, "get_current_hardware_profile") as profile,
                patch.object(adapter.KVPPConfig, "from_vllm_config") as kvpp,
                patch.object(adapter, "get_ascend_config") as ascend,
            ):
                platform.is_cuda_alike.return_value = False
                platform.is_rocm.return_value = False
                profile.return_value.supports.return_value = feature != "non-standard"
                kvpp.return_value.size = 2 if feature == "KVPP" else 1
                ascend.return_value.sparse_kv_offload_config.enabled = feature == "sparse_kv_offload_config"
                ascend.return_value.xlite_graph_config.enabled = feature == "xlite_graph_config"
                cache = CacheConfig(enable_extensible_kv_cache=None if feature == "default" else True)
                if feature in ("kv_cache_memory_bytes", "num_gpu_blocks_override"):
                    setattr(cache, feature, 10)
                transfer = None
                if feature in ("kv_transfer_config", "legacy IPC", "custom_mem_pool"):
                    transfer = MagicMock()
                    transfer.kv_cache_access.return_value = (
                        KVCacheAccess.LEGACY_IPC if feature == "legacy IPC" else KVCacheAccess.IN_PROCESS
                    )
                    transfer.uses_custom_mem_pool.return_value = feature == "custom_mem_pool"
                config = SimpleNamespace(
                    cache_config=cache,
                    kv_transfer_config=transfer,
                    parallel_config=SimpleNamespace(enable_elastic_ep=feature == "enable_elastic_ep"),
                    attention_config=SimpleNamespace(hisparse_config={} if feature == "hisparse_config" else None),
                )
                if feature in (None, "default"):
                    VllmConfig._resolve_extensible_kv_cache(config)
                    self.assertIs(cache.enable_extensible_kv_cache, feature is None)
                    self.assertEqual(cache.resolved_gpu_memory_utilization, 1.0 if feature is None else 0.92)
                else:
                    with self.assertRaisesRegex(ValueError, feature):
                        VllmConfig._resolve_extensible_kv_cache(config)

    def test_other_rank_rejects_cache(self):
        worker = object.__new__(NPUWorker)
        worker.vllm_config = MagicMock()
        worker.model_runner = MagicMock()
        with (
            patch.object(gpu_worker.Worker, "extensible_kv_cache_unsupported_reason", return_value=None),
            patch.object(attn_utils, "extensible_layers_unsupported_reason", return_value=None),
            patch("vllm_ascend.worker.worker.get_world_group") as world,
            patch("vllm_ascend.worker.worker.all_reduce_int", return_value=1) as reduce,
        ):
            self.assertIn("another rank", worker.extensible_kv_cache_unsupported_reason())
        reduce.assert_called_once_with(world.return_value.cpu_group, 0, torch.distributed.ReduceOp.MAX)

    def test_tensor_dispatch_preserves_device_index(self):
        with (
            patch.object(adapter, "current_platform", device_type="npu"),
            patch.object(adapter, "get_ascend_vmm_driver") as get_driver,
        ):
            get_driver.return_value.granularity.return_value = 2 << 20
            tensor = adapter.extensible_tensor.ExtensibleTensor(4096, device="npu:3")
            self.assertEqual(tensor.device, torch.device("npu:3"))
            get_driver.return_value.ensure_context.assert_called_once_with(3)
            self.assertIs(adapter.vmm_driver.get_vmm_driver(), get_driver.return_value)
            tensor.free()

    def test_allocator_cap_lift_and_restore(self):
        cache = object.__new__(extensible_kv_cache.ExtensibleKVCache)
        device = torch.device("npu:0")
        cache.buffer = MagicMock(device=device)
        cache.num_committed_blocks = 3
        cache.commit = MagicMock()
        with (
            patch.object(torch.accelerator, "get_memory_info", return_value=(50, 100)),
            patch.object(torch.npu, "set_per_process_memory_fraction") as set_limit,
        ):
            cache.set_torch_memory_limit(40)
            cache.release_physical()
            self.assertIsNone(cache.torch_memory_limit)
            cache.recommit()
            self.assertEqual(cache.torch_memory_limit, 40)
            self.assertEqual([c.args for c in set_limit.call_args_list], [(0.4, device), (1.0, device), (0.4, device)])


class TestExtensibleViews(unittest.TestCase):
    def setUp(self):
        self.layout = KVCacheLayout.LBNHC
        self.spec = AttentionSpec(block_size=16, num_kv_heads=2, head_size=32, dtype=torch.float16)
        self.page = self.spec.page_size_bytes
        self.names = ["layer0", "layer1"]
        self.group = AttentionGroup(AscendAttentionBackend, self.names, self.spec, 0)
        self.tensor = KVCacheTensor(20 * self.page, self.names, 10 * self.page, self.page)
        self.config = KVCacheConfig(8, [self.tensor], [])

    def test_eligibility(self):
        eligible = attn_utils.can_use_extensible_unified_kv_cache
        self.assertEqual(eligible(self.config, self.layout, [self.group]), (True, None))
        for tensor, layout, group, reason in [
            (replace(self.tensor, layer_stride=0), self.layout, self.group, "stride"),
            (replace(self.tensor, host_resident=True), self.layout, self.group, "host"),
            (self.tensor, KVCacheLayout.BLNHC, self.group, "compact"),
            (self.tensor, self.layout, replace(self.group, kv_cache_spec=SimpleNamespace(store_on_host=True)), "host"),
            (self.tensor, self.layout, replace(self.group, backend=object), "runtime"),
            (
                self.tensor,
                self.layout,
                replace(
                    self.group,
                    backend=SimpleNamespace(
                        get_runtime_shapes_and_dtypes=lambda: None, uses_contiguous_cache_components=True
                    ),
                ),
                "contiguous",
            ),
        ]:
            with self.subTest(reason=reason):
                ok, why = eligible(replace(self.config, kv_cache_tensors=[tensor]), layout, [group])
                self.assertFalse(ok)
                self.assertIn(reason, why)

    def test_segment_views_preserve_capture_addresses(self):
        backing = torch.empty(self.tensor.size, dtype=torch.uint8)
        captured = attn_utils.unified_allocate_kv_cache(
            self.config,
            torch.device("cpu"),
            self.layout,
            [16],
            attn_groups=[self.group],
            shared_layers={},
            allocate=lambda size: backing,
        )
        cache = object.__new__(extensible_kv_cache.ExtensibleKVCache)
        cache.segment_offsets = [0, self.tensor.layer_stride]
        cache.num_committed_blocks = 3
        # Wrap the same memory with an independent, prefix-sized storage.
        cache.buffer = SimpleNamespace(
            device=torch.device("npu:0"),
            segment_view=lambda i: torch.frombuffer(
                backing.numpy(), dtype=torch.uint8, count=3 * self.page, offset=cache.segment_offsets[i]
            ),
        )
        with patch.object(
            attn_utils, "_resolve_cache_attention_groups", return_value=({}, {"alias": "layer0"}, [self.group])
        ):
            committed = cache.committed_views(
                replace(self.config, num_blocks=3), self.layout, [16], vllm_config=MagicMock()
            )
        self.assertIs(committed["alias"], committed["layer0"])
        for name in self.names:
            self.assertEqual(len(committed[name]), 2)
            for before, after in zip(captured[name], committed[name]):
                self.assertEqual(after.data_ptr(), before.data_ptr())
                self.assertEqual(after.stride(), before.stride())
                self.assertEqual(after.shape[0], 3)
                self.assertEqual(after.untyped_storage().nbytes(), 3 * self.page)

    def test_worker_rebinds_before_zero_metadata(self):
        worker = object.__new__(NPUWorker)
        worker.cache_config = MagicMock(use_replayssm=False)
        worker.vllm_config = SimpleNamespace(kv_transfer_config=None)
        worker._kv_cache_config = SimpleNamespace(needs_kv_cache_zeroing=True)
        runner = worker.model_runner = MagicMock(
            device=torch.device("npu:0"), cache_config=worker.cache_config, adaptive_verification=None
        )
        runner.kv_caches_by_layer = {}
        components = [MagicMock(device=runner.device) for _ in range(3)]
        views = {"a": tuple(components[:2]), "b": [components[2], None], "host": torch.empty(1)}
        cache = runner.extensible_kv_cache
        cache.num_committed_blocks = 3
        cache.physical_bytes = 1024
        cache.committed_views.return_value = views
        runner._init_kv_zero_meta.side_effect = lambda: self.assertEqual(runner.kv_caches, components)
        with (
            patch.object(extensible_kv_cache, "bind_kv_caches", side_effect=lambda caches, *a, **kw: caches) as bind,
            patch.object(extensible_kv_cache, "get_kv_connector", return_value="final"),
            patch("vllm_ascend.worker.v2.kv_connector.maybe_wrap_c8_v_scale_connector"),
        ):
            worker.extend_kv_cache(3)
        self.assertIs(gpu_worker.extend_kv_cache, extensible_kv_cache.extend_kv_cache)
        self.assertEqual(bind.call_args.kwargs["attn_groups"], ())
        self.assertEqual(runner.kv_connector, "final")
        self.assertEqual(worker.cache_config.num_gpu_blocks, 3)
        runner._init_kv_zero_meta.assert_called_once()
