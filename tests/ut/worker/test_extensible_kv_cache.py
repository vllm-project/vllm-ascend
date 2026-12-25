# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.config import CacheConfig, KVTransferConfig, VllmConfig
from vllm.config.kv_transfer import KVCacheAccess
from vllm.utils import extensible_tensor, vmm_driver
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, KVCacheTensor
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker import extensible_kv_cache, gpu_worker
from vllm.v1.worker.utils import AttentionGroup

from vllm_ascend import platform as npu_platform
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
from vllm_ascend.attention.mla_v1 import AscendMLABackend
from vllm_ascend.attention.sfa_v1 import AscendSFABackend
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakePushConnector
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import MooncakeSFACompatibleConnector
from vllm_ascend.platform import NPUPlatform
from vllm_ascend.worker.v2 import attn_utils
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.worker import NPUWorker


class TestExtensibleConfig(unittest.TestCase):
    def test_cpu_scheduler_defaults_off_without_ascend_config(self):
        config = SimpleNamespace(
            additional_config={}, cache_config=CacheConfig(), device_config=SimpleNamespace(device_type="cpu")
        )
        NPUPlatform.check_and_update_config(config)
        self.assertIs(config.cache_config.enable_extensible_kv_cache, False)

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
            "hisparse_config",
            "non-standard",
        ):
            with (
                self.subTest(feature=feature),
                patch("vllm.platforms.current_platform", NPUPlatform()),
                patch.object(npu_platform, "get_current_hardware_profile") as profile,
                patch.object(npu_platform.KVPPConfig, "from_vllm_config") as kvpp,
            ):
                profile.return_value.supports.return_value = feature != "non-standard"
                kvpp.return_value.size = 2 if feature == "KVPP" else 1
                cache = CacheConfig(enable_extensible_kv_cache=None if feature == "default" else True)
                if feature in ("kv_cache_memory_bytes", "num_gpu_blocks_override"):
                    setattr(cache, feature, 10)
                transfer = None
                if feature in ("kv_transfer_config", "legacy IPC", "custom_mem_pool"):
                    transfer = MagicMock(
                        kv_connector="MooncakePullConnector" if feature == "legacy IPC" else "OtherConnector",
                        kv_connector_module_path=None,
                    )
                    transfer.kv_cache_access.return_value = (
                        KVCacheAccess.LEGACY_IPC if feature == "legacy IPC" else KVCacheAccess.IN_PROCESS
                    )
                    transfer.uses_custom_mem_pool.return_value = feature == "custom_mem_pool"
                config = SimpleNamespace(
                    cache_config=cache,
                    additional_config={},
                    model_config=None,
                    kv_transfer_config=transfer,
                    parallel_config=SimpleNamespace(enable_elastic_ep=feature == "enable_elastic_ep"),
                    attention_config=SimpleNamespace(hisparse_config={} if feature == "hisparse_config" else None),
                )
                if feature in (None, "default"):
                    NPUPlatform.check_and_update_config(config)
                    VllmConfig._resolve_extensible_kv_cache(config)
                    self.assertIs(cache.enable_extensible_kv_cache, feature is None)
                    self.assertEqual(cache.resolved_gpu_memory_utilization, 1.0 if feature is None else 0.92)
                elif feature in ("kv_cache_memory_bytes", "num_gpu_blocks_override", "enable_elastic_ep"):
                    NPUPlatform.check_and_update_config(config)
                    reason = "elastic EP" if feature == "enable_elastic_ep" else feature
                    with self.assertRaisesRegex(ValueError, reason):
                        VllmConfig._resolve_extensible_kv_cache(config)
                else:
                    reason = "legacy CUDA IPC" if feature == "legacy IPC" else feature
                    with self.assertRaisesRegex(ValueError, f"enable_extensible_kv_cache: {reason}"):
                        NPUPlatform.check_and_update_config(config)

    def test_ascend_config_gates(self):
        config = MagicMock(
            cache_config=CacheConfig(enable_extensible_kv_cache=True),
            device_config=None,
            kv_transfer_config=None,
            additional_config={},
        )
        config.attention_config.hisparse_config = None
        for feature in ("sparse_kv_offload_config", "xlite_graph_config"):
            with (
                self.subTest(feature=feature),
                patch.object(npu_platform, "get_current_hardware_profile"),
                patch.object(npu_platform.KVPPConfig, "from_vllm_config", return_value=SimpleNamespace(size=1)),
                patch.object(npu_platform, "prepare_model_prerequisites"),
                patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization"),
                patch.object(npu_platform, "_fix_incompatible_config"),
                patch.object(npu_platform, "init_ascend_config") as init,
            ):
                init.return_value.sparse_kv_offload_config.enabled = feature == "sparse_kv_offload_config"
                init.return_value.xlite_graph_config.enabled = feature == "xlite_graph_config"
                with self.assertRaisesRegex(ValueError, f"enable_extensible_kv_cache: {feature}"):
                    NPUPlatform.check_and_update_config(config)

    def test_mooncake_access_and_gates(self):
        for connector, extra, reason in (
            ("MooncakeConnectorV2", {}, None),
            ("MooncakePullConnector", {}, None),
            ("MooncakePushConnector", {}, None),
            ("MooncakePushConnector", {"layerwise_num_shared_buffers": 2}, "layerwise"),
            ("MooncakePushConnector", {"transfer_backend": "memfabric"}, "transfer_backend"),
            ("MooncakeConnectorV2", {"use_layerwise": True}, "layerwise"),
            ("MooncakePullConnector", {"layerwise_num_shared_buffers": 2}, "layerwise"),
            ("MooncakeConnectorV2", {"transfer_backend": "memfabric"}, "transfer_backend"),
            ("MooncakeConnectorV2", {"custom_mem_pool": True}, "custom_mem_pool"),
            ("AscendStoreConnector", {}, "AscendStoreConnector"),
            ("LMCacheConnectorV1", {}, "LMCache"),
            ("MooncakeLayerwiseConnector", {}, "Layerwise"),
            ("AscendMultiConnector", {}, "MultiConnector"),
        ):
            transfer = KVTransferConfig(kv_connector=connector, kv_role="kv_producer", kv_connector_extra_config=extra)
            config = MagicMock(cache_config=CacheConfig(), kv_transfer_config=transfer)
            config.parallel_config.enable_elastic_ep = False
            config.attention_config.hisparse_config = None
            with (
                self.subTest(connector=connector, extra=extra),
                patch(
                    "vllm.distributed.kv_transfer.kv_connector.factory.KVConnectorFactory.get_connector_class",
                    return_value=MooncakePushConnector
                    if connector == "MooncakePushConnector"
                    else MooncakeSFACompatibleConnector,
                ),
                patch.object(npu_platform, "get_current_hardware_profile"),
                patch.object(npu_platform.KVPPConfig, "from_vllm_config", return_value=SimpleNamespace(size=1)),
            ):
                if reason is None:
                    self.assertEqual(transfer.kv_cache_access(), KVCacheAccess.REGISTERS)
                    self.assertIsNone(NPUPlatform.extensible_kv_cache_unsupported_reason(config))
                else:
                    self.assertIn(reason, NPUPlatform.extensible_kv_cache_unsupported_reason(config))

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

    def test_layer_error_takes_precedence_over_warmup(self):
        worker = object.__new__(NPUWorker)
        worker.vllm_config = MagicMock()
        worker.model_runner = SimpleNamespace(supports_v2_triton_warmup=lambda: False)
        with (
            patch.object(gpu_worker.Worker, "extensible_kv_cache_unsupported_reason", return_value=None),
            patch.object(attn_utils, "extensible_layers_unsupported_reason", return_value="unsupported layer"),
            patch("vllm_ascend.worker.worker.get_world_group"),
            patch("vllm_ascend.worker.worker.all_reduce_int", return_value=1),
        ):
            self.assertEqual(worker.extensible_kv_cache_unsupported_reason(), "unsupported layer")

    def test_tensor_dispatch_preserves_device_index(self):
        vmm_driver.get_vmm_driver.cache_clear()
        self.addCleanup(vmm_driver.get_vmm_driver.cache_clear)
        with (
            patch("vllm.platforms.current_platform", NPUPlatform()),
            patch("vllm_ascend.device_allocator.vmm_driver.AscendVmmDriver") as driver,
            patch.object(torch.accelerator, "current_accelerator", return_value=torch.device("npu")),
        ):
            driver.return_value.granularity.return_value = 2 << 20
            for device in ("npu:3", torch.device("npu:3"), 3):
                with self.subTest(device=device):
                    tensor = extensible_tensor.ExtensibleTensor(4096, device=device)
                    self.assertEqual(tensor.device, torch.device("npu:3"))
                    driver.return_value.ensure_context.assert_called_with(3)
                    tensor.free()
            self.assertIs(vmm_driver.get_vmm_driver(), driver.return_value)
            driver.assert_called_once_with()

    def test_allocator_cap_lift_and_restore(self):
        cache = object.__new__(extensible_kv_cache.ExtensibleKVCache)
        device = torch.device("npu:0")
        cache.buffer = MagicMock(device=device)
        cache.num_committed_blocks = 3
        cache.commit = MagicMock()
        with (
            patch.object(extensible_kv_cache, "current_platform", NPUPlatform()),
            patch.object(torch.accelerator, "get_memory_info", return_value=(50, 100)),
            patch.object(torch.get_device_module(device), "set_per_process_memory_fraction") as set_limit,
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
        self.config = KVCacheConfig(
            8, [self.tensor], [KVCacheGroup(dict.fromkeys(self.names, self.spec), MagicMock(), 16)]
        )

    def test_bind_attn_groups(self):
        runner = object.__new__(NPUModelRunner)
        runner.vllm_config = MagicMock()
        runner.vllm_config.attention_config.hisparse_config = None
        runner.attn_groups = [[self.group]]
        runner.speculator = SimpleNamespace(
            attn_groups=[[replace(self.group, kv_cache_spec=MagicMock(spec=AscendSFAIndexerCacheSpec))]]
        )
        self.assertEqual(attn_utils.kv_cache_bind_attn_groups(runner), ())
        runner.vllm_config.attention_config.hisparse_config = {}
        self.assertEqual(attn_utils.kv_cache_bind_attn_groups(runner), [self.group])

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
                    backend=AscendMLABackend,
                    kv_cache_spec=AscendMLAAttentionSpec(
                        block_size=16, num_kv_heads=1, head_size=32, dtype=torch.float16, page_size_padded=self.page
                    ),
                ),
                "unpadded",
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
            committed = attn_utils.build_extensible_committed_views(
                cache, replace(self.config, num_blocks=3), self.layout, [16], MagicMock()
            )
        self.assertIs(committed["alias"], committed["layer0"])
        for name in self.names:
            self.assertEqual(len(committed[name]), 2)
            for before, after in zip(captured[name], committed[name]):
                self.assertEqual(after.data_ptr(), before.data_ptr())
                self.assertEqual(after.stride(), before.stride())
                self.assertEqual(after.shape[0], 3)
                self.assertEqual(after.untyped_storage().nbytes(), 3 * self.page)

    def test_component_segments_follow_physical_lifecycle(self):
        mla = AscendMLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            head_size=10,
            dtype=torch.float16,
            kv_lora_rank=8,
            qk_rope_head_dim=2,
            mla_cache_layout="component_major",
        )
        indexer = AscendSFAIndexerCacheSpec(
            block_size=16, num_kv_heads=1, head_size=8, dtype=torch.int8, scale_dim=2, scale_dtype=torch.float16
        )
        for backend, spec, strides in (
            (AscendMLABackend, mla, [256, 64]),
            (AscendSFABackend, mla, [256, 64]),
            (AscendSFAIndexerBackend, indexer, [128, 64]),
            (AscendSFAIndexerBackend, replace(indexer, scale_dim=0), [128]),
        ):
            with self.subTest(backend=backend, strides=strides):
                self._check_components(backend, spec, strides)

    def _check_components(self, backend, spec, strides):
        vmm_driver.get_vmm_driver.cache_clear()
        self.addCleanup(vmm_driver.get_vmm_driver.cache_clear)
        granule = 512
        group = AttentionGroup(backend, self.names, spec, 0)
        page = spec.page_size_bytes
        tensor = KVCacheTensor(18 * page, self.names, 9 * page, page)
        cache_group = KVCacheGroup(dict.fromkeys(self.names, spec), MagicMock(), spec.block_size)
        config = extensible_kv_cache.pad_kv_cache_segments(
            KVCacheConfig(9, [tensor], [cache_group]), self.layout, granule
        )
        placement = attn_utils.plan_extensible_segments(config, self.layout, [group], [8], granule)
        engine_config = config
        config = replace(config, kv_cache_tensors=placement.kv_cache_tensors)
        backing = torch.empty(config.kv_cache_tensors[0].size, dtype=torch.uint8)

        def wrap(ptr, size, device):
            return torch.frombuffer(backing.numpy(), dtype=torch.uint8, count=size, offset=ptr - backing.data_ptr())

        with (
            patch("vllm.platforms.current_platform", NPUPlatform()),
            patch("vllm_ascend.device_allocator.vmm_driver.AscendVmmDriver") as driver,
            patch.object(extensible_tensor, "granule_size", return_value=granule),
            patch.object(extensible_tensor, "uint8_tensor_from_ptr", side_effect=wrap),
            patch.object(torch.accelerator, "synchronize"),
            patch.object(attn_utils, "_resolve_cache_attention_groups", return_value=({}, {}, [group])),
        ):
            driver.return_value.reserve.return_value = backing.data_ptr()
            cache = extensible_kv_cache.ExtensibleKVCache(placement, torch.device("npu:0"), self.layout)
            self.assertEqual(cache.segment_strides, strides * 2)
            self.assertEqual(cache.buffer.segment_capacities, [((9 * s + 511) // 512) * 512 for s in strides] * 2)
            captured = attn_utils.unified_allocate_kv_cache(
                config,
                torch.device("npu:0"),
                self.layout,
                [8],
                attn_groups=[group],
                shared_layers={},
                allocate=cache.allocate,
            )
            self.assertEqual(cache.physical_bytes, granule * len(strides) * 2)
            cache.commit(9)
            self.assertGreater(cache.buffer.num_physical_chunks, len(strides) * 2)
            cache.commit(9, defragment=True)
            self.assertEqual(cache.buffer.num_physical_chunks, len(strides) * 2)
            committed = cache.committed_kv_cache_tensors(replace(config, num_blocks=3), self.layout, 3)
            self.assertEqual([t.layers for t in committed], [[name] for name in self.names])
            self.assertEqual([(t.offset, t.layer_stride, t.size) for t in committed], [(0, 3 * page, 6 * page)] * 2)
            runner = object.__new__(NPUModelRunner)
            runner.device = backing.device
            runner.extensible_kv_cache = cache
            runner.kv_cache_config = config
            runner.kernel_block_sizes = [8]
            runner.kv_caches_by_layer = captured
            runner.cache_config = MagicMock()
            runner.cache_config.get_resolved_kv_cache_layout.return_value = self.layout
            runner.compilation_config = SimpleNamespace(static_forward_context={})
            runner.vllm_config = SimpleNamespace(
                compilation_config=runner.compilation_config,
                attention_config=SimpleNamespace(hisparse_config=None),
                kv_transfer_config=None,
            )
            runner.output_copy_stream = None
            attn_utils.extend_ascend_kv_cache(runner, engine_config, 3)
            self.assertEqual(engine_config.num_blocks, 9)
            self.assertEqual(cache.physical_bytes, cache.physical_bytes_for(3))
            views = runner.kv_caches_by_layer
            self.assertEqual(len(runner.kv_caches), 2 * len(strides))
            self.assertEqual(views.kernel_block_sizes, (8,))
            memory = views.memory
            self.assertEqual([s.block_stride for s in memory.segments], strides * 2)
            self.assertEqual([s.offset for s in memory.segments], cache.segment_offsets)
            self.assertEqual([t.nbytes for t in memory.registration_tensors[0]], [3 * s for s in strides] * 2)
            for wake in (False, True):
                if wake:
                    cache.release_physical()
                    self.assertEqual(cache.physical_bytes, 0)
                    cache.recommit()
                    views = attn_utils.build_extensible_committed_views(
                        cache, config, self.layout, [8], runner.vllm_config
                    )
                for idx, name in enumerate(self.names):
                    for k, (old, new, stride) in enumerate(zip(captured[name], views[name], strides, strict=True)):
                        self.assertTrue(new.is_contiguous())
                        self.assertEqual(
                            old.data_ptr(), backing.data_ptr() + cache.segment_offsets[idx * len(strides) + k]
                        )
                        self.assertEqual(old.data_ptr(), new.data_ptr())
                        self.assertEqual(old.shape[0], 18)
                        self.assertEqual(new.shape[0], 6)
                        self.assertEqual(new.untyped_storage().nbytes(), 3 * stride)
            cache.free()

    def test_mooncake_hnd_planes_are_contiguous(self):
        layout = KVCacheLayout.LBHNC
        config = replace(self.config, num_blocks=10)
        placement = attn_utils.plan_extensible_segments(config, layout, [self.group], [16], self.page * 2)
        layers = placement.kv_cache_tensors
        self.assertEqual([s.block_stride for s in placement.segments(layout)], [self.page // 2] * 4)
        backing = torch.empty(layers[0].size, dtype=torch.uint8)
        views = attn_utils.create_kv_cache_runtime_views(
            replace(config, kv_cache_tensors=layers), backing, [self.group], [16], {}, layout
        )
        for name in self.names:
            k, v = views[name]
            self.assertEqual(k.shape, (10, 2, 16, 32))
            self.assertTrue(k.is_contiguous() and v.is_contiguous())
            self.assertEqual(v.data_ptr() - k.data_ptr(), 6 * self.page)

    def test_dense_c8_uses_separate_contiguous_planes(self):
        spec = replace(self.spec, dtype=torch.int8)
        page = spec.page_size_bytes
        group = replace(self.group, kv_cache_spec=spec)
        tensor = KVCacheTensor(16 * page, self.names, 8 * page, page)
        config = replace(self.config, kv_cache_tensors=[tensor])
        placement = attn_utils.plan_extensible_segments(config, self.layout, [group], [16], page)
        backing = torch.empty(placement.kv_cache_tensors[0].size, dtype=torch.uint8)
        views = attn_utils.create_kv_cache_runtime_views(placement, backing, [group], [16], {}, self.layout)
        for key, value in views.values():
            self.assertTrue(key.is_contiguous() and value.is_contiguous())
            self.assertEqual(value.data_ptr() - key.data_ptr(), 4 * page)

    def test_component_aliases_must_share_boundaries(self):
        spec = AscendSFAIndexerCacheSpec(
            block_size=16, num_kv_heads=1, head_size=8, dtype=torch.int8, scale_dim=2, scale_dtype=torch.float16
        )
        page = spec.page_size_bytes
        tensors = [KVCacheTensor(9 * page, [name], 9 * page, page) for name in self.names]
        config = KVCacheConfig(9, tensors, [])
        group = AttentionGroup(AscendSFAIndexerBackend, self.names, spec, 0)
        placement = attn_utils.plan_extensible_segments(config, self.layout, [group], [16], 512)
        layers = placement.kv_cache_tensors
        self.assertEqual([t.offset for t in layers], [0, 0])
        self.assertEqual([t.block_stride for t in placement.segments(self.layout)], [128, 64])
        # The same total page size cannot make incompatible planes overlap safely.
        other = replace(spec, head_size=12, scale_dim=0)
        groups = [replace(group, layer_names=["layer0"]), replace(group, layer_names=["layer1"], kv_cache_spec=other)]
        with self.assertRaisesRegex(ValueError, "shared slot"):
            attn_utils.plan_extensible_segments(config, self.layout, groups, [16], 512)

    def test_rank_agreement_before_warmup(self):
        worker = object.__new__(NPUWorker)
        worker._kvpp_cache_allocation_plan = None
        worker.vllm_config = MagicMock(speculative_config=None, kv_transfer_config=None)
        worker.cache_config = worker.vllm_config.cache_config
        worker.cache_config.enable_extensible_kv_cache = True
        worker.cache_config.get_resolved_kv_cache_layout.return_value = self.layout
        worker.model_runner = MagicMock(speculator=None)
        cache = worker.model_runner.extensible_kv_cache
        cache.committable_blocks.return_value = 7
        with (
            patch("vllm_ascend.worker.worker.plan_layerwise_cache_reuse", return_value=None),
            patch("vllm_ascend.worker.worker.get_world_group"),
            patch("vllm_ascend.worker.worker.all_reduce_int", side_effect=[1, 0]),
            patch.object(worker, "_maybe_get_memory_pool_context", return_value=MagicMock()),
            patch.object(gpu_worker, "granule_size", return_value=512),
            patch.object(torch.accelerator, "current_device_index", return_value=0),
            patch.object(gpu_worker, "get_world_group") as world,
            patch.object(gpu_worker, "all_reduce_int", side_effect=lambda group, n: min(n, 5)) as reduce,
        ):
            with self.assertRaisesRegex(ValueError, "another rank"):
                worker.initialize_from_config(self.config)
            worker.model_runner.initialize_kv_cache.assert_not_called()
            worker.initialize_from_config(replace(self.config, num_blocks=10))
            self.assertEqual(cache.warmup_committable_blocks, 5)
            reduce.assert_called_once_with(world.return_value.cpu_group, 7)

    def test_worker_rebinds_before_zero_metadata(self):
        worker = object.__new__(NPUWorker)
        worker.cache_config = MagicMock(use_replayssm=False)
        worker.vllm_config = SimpleNamespace(kv_transfer_config=None)
        worker._kv_cache_config = SimpleNamespace(needs_kv_cache_zeroing=True)
        runner = worker.model_runner = MagicMock(
            device=torch.device("npu:0"), cache_config=worker.cache_config, adaptive_verification=True
        )
        runner.vllm_config.attention_config.hisparse_config = None
        runner.kv_caches_by_layer = {}
        runner.vllm_config.kv_transfer_config.registers_kv_cache_memory.return_value = True
        worker._kv_cache_config.num_blocks = 8
        events = []

        def committed_tensors(final, layout, num_blocks):
            self.assertIs(final.kv_cache_tensors, runner.kv_cache_config.kv_cache_tensors)
            return [replace(self.tensor, size=num_blocks * self.page)]

        def initialize(config, final):
            self.assertEqual(final.num_blocks, 3)
            self.assertEqual(final.kv_cache_tensors[0].size, 3 * self.page)
            events.append("init")

        components = [MagicMock(device=runner.device) for _ in range(3)]
        views = {"a": tuple(components[:2]), "b": [components[2], None], "host": torch.empty(1)}
        cache = runner.extensible_kv_cache
        cache.num_committed_blocks = 3
        cache.physical_bytes = 1024
        cache.committed_kv_cache_tensors.side_effect = committed_tensors
        cache.commit.side_effect = lambda *a, **kw: events.append("commit")

        def register(config, kv_cache_config, bound, output_copy_stream):
            self.assertEqual(bound, views)
            events.append("register")
            return "final"

        runner._init_kv_zero_meta.side_effect = lambda: self.assertEqual(runner.kv_caches, components)
        with (
            patch.object(attn_utils, "build_extensible_committed_views", return_value=views),
            patch.object(attn_utils, "bind_kv_caches", side_effect=lambda caches, *a, **kw: caches) as bind,
            patch.object(attn_utils, "get_kv_connector", side_effect=register),
            patch.object(attn_utils, "ensure_kv_transfer_initialized", side_effect=initialize),
            patch.object(attn_utils, "has_kv_transfer_group", return_value=True),
            patch.object(attn_utils, "get_kv_transfer_group") as group,
            patch("vllm_ascend.worker.v2.kv_connector.maybe_wrap_c8_v_scale_connector"),
        ):
            with self.assertRaisesRegex(ValueError, "own memory pool"):
                worker.extend_kv_cache(3)
            cache.commit.assert_not_called()
            group.return_value.get_mem_pool_context.return_value = None
            worker.extend_kv_cache(3)
        self.assertEqual(worker._kv_cache_config.num_blocks, 8)
        self.assertEqual(events, ["init", "init", "commit", "register"])
        cache.commit.assert_called_once_with(3, defragment=True, shrink=True)
        runner.profile_adaptive_verification.assert_called_once()
        self.assertEqual(bind.call_args.args[-1], ())
        self.assertEqual(runner.kv_connector, "final")
        self.assertEqual(worker.cache_config.num_gpu_blocks, 3)
        runner._init_kv_zero_meta.assert_called_once()
