# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU regression tests for profile-time URMA descriptor storage."""

import ctypes
import sys
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.hisparse import backend, host_pool, urma_group, urma_prefetch


class _Producer(nullcontext):
    def __init__(self, ptr):
        super().__init__()
        self.npu_stream = ptr


def _leader(ptr=11, rows=2048):
    plan = torch.empty((rows, 8), dtype=torch.int32)
    runtime = NS(kv_dtype=torch.float8_e4m3fn, row_width=656)
    group = NS(
        leader=runtime,
        followers=[NS(**vars(runtime)) for _ in range(3)],
        copy_stream=_Producer(ptr),
        shared_topk=NS(swap_host_physical_rows=plan),
    )
    runtime.index_group = group
    cache = NS(runtime=runtime, draft_layer=False)
    cache.index_group_caches = [cache] + [NS(draft_layer=False) for _ in range(3)]
    return cache


class TestUrmaProfile(TestCase):
    def setUp(self):
        self.manager = WorkspaceManager(torch.device("cpu"))
        self.config = NS(
            attention_config=NS(hisparse_config=NS()),
            model_config=NS(enforce_eager=False),
            compilation_config=NS(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
            kv_transfer_config=None,
        )
        urma_group._select_urma_mode.cache_clear()
        self.addCleanup(urma_group._select_urma_mode.cache_clear)
        probe = patch.object(urma_group, "_urma_runtime_error", return_value=None)
        self.probe = probe.start()
        self.addCleanup(probe.stop)
        for target, name, value in (
            (backend, "_allocate_resolver_workspace", object()),
            (backend, "_allocate_attention_lengths", None),
        ):
            mock = patch.object(target, name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def profile(self, *leaders):
        layers = {str(i): NS(hisparse_cache=cache) for i, cache in enumerate(leaders)}
        with patch("vllm.v1.worker.workspace.current_workspace_manager", return_value=self.manager):
            backend.prepare_hisparse_workspaces(layers, vllm_config=self.config)

    def test_hisparse_gate_is_evaluated_on_each_profile(self):
        leader = _leader()
        self.config.attention_config.hisparse_config = None
        self.profile(leader)
        self.probe.assert_not_called()
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)

        self.config.attention_config.hisparse_config = NS()
        self.profile(leader)
        self.probe.assert_called_once_with()
        self.assertIsNotNone(leader.runtime.index_group._ascend_urma_bank)

        self.config.attention_config.hisparse_config = None
        self.profile(leader)
        self.probe.assert_called_once_with()
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)

    def test_profile_shares_only_compatible_banks(self):
        a, b, c, d = _leader(), _leader(rows=1024), _leader(ptr=12), _leader(rows=512)
        self.profile(a, b, c, d)
        bank = a.runtime.index_group._ascend_urma_bank
        self.assertEqual(bank.capacity, 1024 * 8)
        self.assertEqual(bank.tensor.shape, (3, 163904))
        self.assertIs(bank, b.runtime.index_group._ascend_urma_bank)
        self.assertIsNot(bank, c.runtime.index_group._ascend_urma_bank)
        self.assertIsNot(bank, d.runtime.index_group._ascend_urma_bank)
        self.manager.lock()
        self.profile(a)
        self.assertIs(bank, a.runtime.index_group._ascend_urma_bank)

    def test_bind_and_rebind_reuse_profiled_storage(self):
        leader = _leader()
        self.profile(leader)
        runtime = leader.runtime
        pool = NS(device=torch.device("cpu"), urma_resources=object())
        runtime.registered_host_pool = NS(_hisparse_registration=NS(_urma_pool=pool))
        npu = NS(current_device=lambda: 0, is_current_stream_capturing=lambda: False)
        with (
            patch.object(urma_prefetch, "torch", NS(npu=npu, device=lambda *_: pool.device)),
            patch.object(urma_prefetch, "_device_builder"),
            patch.object(urma_prefetch, "allocate_descriptor_bank") as allocate,
        ):
            first = urma_prefetch.prepare_prefetch(runtime)
            second = urma_prefetch.prepare_prefetch(runtime)
            self.assertIs(first.descriptor_bank, runtime.index_group._ascend_urma_bank.tensor)
            self.assertIs(first.descriptor_bank, second.descriptor_bank)
            runtime.index_group.copy_stream = _Producer(23)
            self.assertIsNone(urma_prefetch.prepare_prefetch(runtime))
            allocate.assert_not_called()

    def test_allocation_failure_is_cached_and_bind_keeps_aiv(self):
        a, b = _leader(), _leader()
        with (
            patch.object(urma_prefetch, "allocate_descriptor_bank", side_effect=MemoryError("OOM")) as allocate,
            patch.object(urma_group, "get_current_hardware_profile") as profile,
        ):
            profile.return_value.supports.return_value = True
            self.profile(a, b)
            self.profile(a)
            for cache in (a, b, _leader()):
                ops = NS(host_mapping=NS(_urma_pool=object()), urma_group=None, urma_prefetch_workspace=None)
                urma_group.bind_urma_group(cache.runtime, ops)
                self.assertIsNone(ops.urma_group)
                self.assertIsNone(ops.urma_prefetch_workspace)
                self.assertIsNone(urma_prefetch.prepare_prefetch(cache.runtime))
            allocate.assert_called_once()

    def test_no_bank_for_ineligible_groups(self):
        draft, short, bf16 = _leader(), _leader(), _leader()
        draft.draft_layer = True
        short.runtime.index_group.followers.pop()
        bf16.runtime.kv_dtype = torch.bfloat16
        with patch.object(urma_prefetch, "allocate_descriptor_bank") as allocate:
            self.profile(draft, short, bf16)
            self.config.model_config.enforce_eager = True
            self.profile(_leader())
            self.config.model_config.enforce_eager = False
            self.config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
            self.profile(_leader())
            allocate.assert_not_called()

    def test_pd_reprofile_drops_previous_bank_binding(self):
        leader = _leader()
        self.profile(leader)
        self.assertIsNotNone(leader.runtime.index_group._ascend_urma_bank)
        self._pd(enabled=False)
        self.probe.reset_mock()
        self.profile(leader)
        self.probe.assert_not_called()
        self.assertIsNone(urma_prefetch.prepare_prefetch(leader.runtime))

    def _pd(self, role="kv_consumer", enabled=True):
        child = {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": role,
            "kv_connector_extra_config": {"transfer_backend": "memfabric", "hisparse_shared_urma": enabled},
        }
        self.config.kv_transfer_config = NS(
            kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [child]}
        )
        self.config.parallel_config = NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=8,
            data_parallel_rank=6,
        )

    def test_dp_shared_requires_compatible_runtime(self):
        self._pd()
        self.probe.return_value = "missing get_dva"
        with self.assertRaisesRegex(RuntimeError, "missing get_dva"):
            self.profile(_leader())

    def test_dp_shared_bank_is_opt_in_and_singleton_only(self):
        for role, enabled, expected in [
            ("kv_consumer", True, urma_group.UrmaMode.PD_URMA),
            ("kv_both", True, urma_group.UrmaMode.PD_URMA),
            ("kv_producer", True, urma_group.UrmaMode.DISABLED),
            ("kv_consumer", False, urma_group.UrmaMode.PD_MTE),
        ]:
            self._pd(role, enabled)
            leader = _leader()
            self.assertIs(urma_group.resolve_urma_mode(self.config), expected)
            self.profile(leader)
            self.assertEqual(leader.runtime.index_group._ascend_urma_bank is not None, expected.enabled)
        self.probe.assert_called_once_with()

    def test_dp_shared_rejects_invalid_configuration_before_probe(self):
        for field in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        ):
            self._pd()
            setattr(self.config.parallel_config, field, 2)
            with self.assertRaisesRegex(ValueError, "TP=PP=PCP=DCP=1"):
                self.profile(_leader())
        self._pd()
        self.config.model_config.enforce_eager = True
        with self.assertRaisesRegex(ValueError, "enforce_eager"):
            self.profile(_leader())
        self.config.model_config.enforce_eager = False
        self.config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
        with self.assertRaisesRegex(ValueError, "FULL graph"):
            self.profile(_leader())
        self._pd()
        child = self.config.kv_transfer_config.kv_connector_extra_config["connectors"][0]
        child["kv_connector_extra_config"].pop("transfer_backend")
        with self.assertRaisesRegex(ValueError, "transfer_backend=memfabric"):
            urma_group.resolve_urma_mode(self.config)
        self._pd(enabled="false")
        with self.assertRaisesRegex(ValueError, "JSON boolean"):
            urma_group.resolve_urma_mode(self.config)
        self.probe.assert_not_called()

    def _allocate_singleton(self, alias_offset, *, invalid=False):
        arena = Mock()
        arena.initialize.return_value = 0
        backing = ctypes.create_string_buffer(4 * host_pool.mmap.PAGESIZE)
        arena.malloc.return_value = ctypes.addressof(backing)
        arena.get_dva.side_effect = (
            alias_offset if callable(alias_offset) else lambda addr: addr + alias_offset if alias_offset else 0
        )
        sdk = NS(Offload=lambda: arena, OffloadConfig=NS, Scene=NS(SHARED="shared"), Executor=NS(AICPU="aicpu"))
        with (
            patch.dict(sys.modules, memfabric_hybrid=NS(offload=sdk)),
            patch("vllm.v1.hisparse.runtime.check_hisparse_host_memory"),
            patch("vllm.utils.network_utils.get_open_port", return_value=19200),
            patch.object(urma_prefetch, "_device_builder"),
            patch.object(
                host_pool,
                "MappedHostTensor",
                side_effect=lambda t, memfabric_device_ptr: NS(tensor=t, device="npu", device_ptr=memfabric_device_ptr),
            ),
            patch.object(
                host_pool, "torch", NS(int8=torch.int8, frombuffer=torch.frombuffer, npu=NS(current_device=lambda: 6))
            ),
            patch.object(host_pool, "_pd_urma_owners", []),
        ):
            if invalid:
                with (
                    patch.object(host_pool, "MemFabricSharedHostRegion") as mte,
                    self.assertRaisesRegex(RuntimeError, "contiguous AIV mapping"),
                ):
                    host_pool.AscendHiSparseOffloadManager(656, shared=False, singleton_urma=True)
                mte.assert_not_called()
                self.assertEqual(host_pool._pd_urma_owners, [])
                registration = None
            else:
                registration = host_pool.allocate_urma_host(656)
        config = arena.initialize.call_args.args[0]
        self.assertEqual((config.scene, config.executor), ("shared", "aicpu"))
        self.assertEqual((config.world_size, config.rank_id, config.device_id), (1, 0, 6))
        self.assertEqual(config.store_url, "tcp://127.0.0.1:19200")
        self.assertEqual(config.alloc_size, config.reserve_size)
        arena.host_get_device_pointer.assert_not_called()
        return registration, arena, backing

    def test_dp_shared_uses_owner_va_and_distinct_aiv_alias(self):
        registration, arena, backing = self._allocate_singleton(8192)
        self.assertIs(registration._urma_pool.arena, arena)
        self.assertEqual(registration.device_ptr, registration.tensor.data_ptr() + 8192)
        self.assertGreaterEqual(registration._urma_pool.zero_address, registration.tensor.data_ptr() + 656)
        registration._memfabric_cleanup.close()
        arena.free.assert_called_once_with(ctypes.addressof(backing))
        arena.uninitialize.assert_called_once()

    def test_dp_shared_missing_dva_rolls_back_without_mte(self):
        registration, arena, backing = self._allocate_singleton(0, invalid=True)
        self.assertIsNone(registration)
        arena.free.assert_called_once_with(ctypes.addressof(backing))
        arena.uninitialize.assert_called_once()
        arena.sparse_copy.assert_not_called()

    def test_dp_shared_rejects_sdk_error_code_as_address(self):
        _, arena, backing = self._allocate_singleton(lambda _: -3, invalid=True)
        arena.free.assert_called_once_with(ctypes.addressof(backing))
        arena.uninitialize.assert_called_once()

    def test_dp_shared_rejects_non_linear_alias(self):
        registration, arena, backing = self._allocate_singleton(lambda addr: 0x10000, invalid=True)
        self.assertIsNone(registration)
        arena.free.assert_called_once_with(ctypes.addressof(backing))
        arena.uninitialize.assert_called_once()
