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
        urma_group._select_prefetch_mode.cache_clear()
        self.addCleanup(urma_group._select_prefetch_mode.cache_clear)
        probe = patch.object(urma_group, "_aicpu_runtime_error", return_value=None)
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
        self.probe.assert_called_once_with(sdma=False)
        self.assertIsNotNone(leader.runtime.index_group._ascend_urma_bank)

        self.config.attention_config.hisparse_config = None
        self.profile(leader)
        self.probe.assert_called_once_with(sdma=False)
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)

    def test_sdma_profiles_int8_target_only_and_binds_the_same_dispatcher(self):
        self._pd(omit=True)
        self.config.parallel_config.tensor_parallel_size = 4
        children = self.config.kv_transfer_config.kv_connector_extra_config["connectors"]
        children[0]["kv_connector_extra_config"]["memfabric_transfer_protocol"] = "sdma"
        children.insert(
            0, {"kv_connector": "HiSparseConnector", "kv_connector_extra_config": {"hisparse_sdma_prefetch": True}}
        )
        target, draft, blocked, fp8 = (_leader() for _ in range(4))
        for leader in (target, draft, blocked):
            for layer in (leader.runtime, *leader.runtime.index_group.followers):
                layer.kv_dtype = torch.int8
                layer.rows_per_unit = 1
        draft.index_group_caches[1].draft_layer = True
        blocked.runtime.index_group.followers[0].rows_per_unit = 2
        self.profile(target, draft, blocked, fp8)
        self.probe.assert_called_once_with(sdma=True)
        for cache in (draft, blocked, fp8):
            self.assertIsNone(cache.runtime.index_group._ascend_urma_bank)
        group = target.runtime.index_group
        self.assertIsNotNone(group._ascend_urma_bank)
        pool = object()
        with (
            patch.object(urma_group, "get_current_hardware_profile") as profile,
            patch.object(urma_group, "_cache_layout", return_value=(656, 128, 256, 136)),
            patch.object(urma_prefetch, "prepare_prefetch", return_value=object()),
        ):
            profile.return_value.supports.side_effect = (
                lambda cap: cap is urma_group.HardwareCapability.HISPARSE_SDMA_PREFETCH
            )
            for layer in (group.leader, *group.followers):
                layer.index_group = group
                layer.hot = NS(cache=None)
                layer.host_cache = None
                layer.cache_ops = NS(host_mapping=NS(_urma_pool=pool), urma_group=None)
                urma_group.bind_urma_group(layer, layer.cache_ops)
                self.assertIsNotNone(layer.cache_ops.urma_group)
                self.assertIs(layer.cache_ops.urma_group, group.leader.cache_ops.urma_group)

    def test_sdma_request_is_strict(self):
        self._pd()
        children = self.config.kv_transfer_config.kv_connector_extra_config["connectors"]
        opt = {"hisparse_sdma_prefetch": True}
        children.insert(0, {"kv_connector": "HiSparseConnector", "kv_connector_extra_config": opt})
        with self.assertRaisesRegex(ValueError, "Remove hisparse_shared_urma"):
            urma_group.resolve_prefetch_mode(self.config)
        children[1]["kv_connector_extra_config"].pop("hisparse_shared_urma")
        options = children[1]["kv_connector_extra_config"]
        for protocol in (None, "device_urma"):
            if protocol:
                options["memfabric_transfer_protocol"] = protocol
            with self.assertRaisesRegex(ValueError, "memfabric_transfer_protocol"):
                urma_group.resolve_prefetch_mode(self.config)
        options["memfabric_transfer_protocol"] = "device_rdma"
        opt["hisparse_sdma_prefetch"] = "true"
        with self.assertRaisesRegex(ValueError, "JSON boolean"):
            urma_group.resolve_prefetch_mode(self.config)
        opt["hisparse_sdma_prefetch"] = True
        self.config.parallel_config.decode_context_parallel_size = 2
        with self.assertRaisesRegex(ValueError, "PP=PCP=DCP=1"):
            urma_group.resolve_prefetch_mode(self.config)
        self.config.parallel_config.decode_context_parallel_size = 1
        self.config.model_config.enforce_eager = True
        with self.assertRaisesRegex(ValueError, "FULL graph"):
            urma_group.resolve_prefetch_mode(self.config)
        self.probe.assert_not_called()
        self.config.model_config.enforce_eager = False
        with self.assertRaisesRegex(RuntimeError, "no eligible 1\\+3 INT8"):
            self.profile(_leader())
        children[1]["kv_role"] = "kv_producer"
        self.assertIs(urma_group.resolve_prefetch_mode(self.config), urma_group.PrefetchMode.DISABLED)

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

    def _pd(self, role="kv_consumer", enabled=True, *, omit=False):
        extra = {"transfer_backend": "memfabric"}
        if not omit:
            extra["hisparse_shared_urma"] = enabled
        child = {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": role,
            "kv_connector_extra_config": extra,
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
            ("kv_consumer", True, urma_group.PrefetchMode.PD_URMA),
            ("kv_both", True, urma_group.PrefetchMode.PD_URMA),
            ("kv_producer", True, urma_group.PrefetchMode.DISABLED),
            ("kv_consumer", False, urma_group.PrefetchMode.PD_MTE),
        ]:
            self._pd(role, enabled)
            leader = _leader()
            self.assertIs(urma_group.resolve_prefetch_mode(self.config), expected)
            self.profile(leader)
            self.assertEqual(leader.runtime.index_group._ascend_urma_bank is not None, expected.enabled)
        self.probe.assert_called_once_with(sdma=False)

    def test_dp_shared_omitted_enables_auto_and_falls_back_when_ineligible(self):
        for role, expected in [
            ("kv_consumer", urma_group.PrefetchMode.PD_URMA_AUTO),
            ("kv_both", urma_group.PrefetchMode.PD_URMA_AUTO),
            ("kv_producer", urma_group.PrefetchMode.DISABLED),
        ]:
            self._pd(role, omit=True)
            leader = _leader()
            self.assertIs(urma_group.resolve_prefetch_mode(self.config), expected)
            self.profile(leader)
            self.assertEqual(leader.runtime.index_group._ascend_urma_bank is not None, expected.enabled)

        # Ineligible parallel/graph/runtime configs under omitted key fall back to PD_MTE cleanly.
        self._pd(omit=True)
        self.config.parallel_config.tensor_parallel_size = 8
        self.assertIs(urma_group.resolve_prefetch_mode(self.config), urma_group.PrefetchMode.PD_MTE)

        self._pd(omit=True)
        self.config.model_config.enforce_eager = True
        self.assertIs(urma_group.resolve_prefetch_mode(self.config), urma_group.PrefetchMode.PD_MTE)

        self._pd(omit=True)
        self.config.model_config.enforce_eager = False
        self.config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
        self.assertIs(urma_group.resolve_prefetch_mode(self.config), urma_group.PrefetchMode.PD_MTE)

        urma_group._select_prefetch_mode.cache_clear()
        self._pd(omit=True)
        self.config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        self.probe.return_value = "Ascend 950 URMA prefetch capability unavailable"
        self.assertIs(urma_group.resolve_prefetch_mode(self.config), urma_group.PrefetchMode.PD_MTE)

    def test_dp_shared_zero_or_partial_eligible_groups_and_reprofile_isolation(self):
        # Zero eligible groups: auto succeeds with (True, N, 0); explicit true raises.
        bf16 = _leader()
        bf16.runtime.kv_dtype = torch.bfloat16
        self._pd(omit=True)
        self.config.compilation_config.static_forward_context = {"0": NS(hisparse_cache=bf16)}
        self.profile(bf16)
        self.assertEqual(urma_group.profiled_urma_bank_state(self.config), (True, 1, 0))

        self._pd(enabled=True)
        with self.assertRaisesRegex(RuntimeError, "no eligible 1\\+3 FP8 C8"):
            self.profile(bf16)

        # Bank allocation failure on all eligible groups: explicit true raises; auto records 0 ready.
        good = _leader()
        with patch.object(urma_prefetch, "allocate_descriptor_bank", side_effect=MemoryError("OOM")):
            self._pd(omit=True)
            self.config.compilation_config.static_forward_context = {"0": NS(hisparse_cache=good)}
            self.profile(good)
            self.assertEqual(urma_group.profiled_urma_bank_state(self.config), (True, 1, 0))

            self._pd(enabled=True)
            with self.assertRaisesRegex(RuntimeError, "failed to allocate AICPU descriptor banks"):
                self.profile(good)

        # Partial eligibility: 1 eligible + 1 ineligible enables only the eligible group.
        valid, draft = _leader(ptr=12), _leader(ptr=12)
        draft.draft_layer = True
        self._pd(enabled=True)
        self.config.compilation_config.static_forward_context = {
            "0": NS(hisparse_cache=valid),
            "1": NS(hisparse_cache=draft),
        }
        self.profile(valid, draft)
        self.assertEqual(urma_group.profiled_urma_bank_state(self.config), (True, 2, 1))
        self.assertIsNotNone(valid.runtime.index_group._ascend_urma_bank)
        self.assertIsNone(draft.runtime.index_group._ascend_urma_bank)

        # Separate worker's unprofiled config is not polluted by this worker's profile state.
        other_leader = _leader()
        other_cfg = NS(compilation_config=NS(static_forward_context={"0": NS(hisparse_cache=other_leader)}))
        self.assertEqual(urma_group.profiled_urma_bank_state(other_cfg), (False, 1, 0))

    def test_post_bind_all_failed_raises_for_explicit_and_warns_for_auto(self):
        for omit, should_raise in ((True, False), (False, True)):
            leader = _leader()
            leader.runtime.host_cache = None
            leader.runtime.hot = NS(cache=None)
            self._pd(enabled=True, omit=omit)
            self.profile(leader)
            ops = NS(host_mapping=NS(_urma_pool=object()), urma_group=None, urma_prefetch_workspace=None)
            with (
                patch.object(urma_group, "get_current_hardware_profile") as profile,
                patch.object(urma_group, "_cache_layout", side_effect=ValueError("bad layout")),
            ):
                profile.return_value.supports.return_value = True
                if should_raise:
                    with self.assertRaisesRegex(RuntimeError, "failed to bind any"):
                        urma_group.bind_urma_group(leader.runtime, ops)
                else:
                    urma_group.bind_urma_group(leader.runtime, ops)
                self.assertIsNone(ops.urma_group)

    def test_optional_producer_failure_marks_the_runtime_group(self):
        self._pd(omit=True)
        leader = _leader()
        outer = Mock()
        outer.cache.return_value = leader
        builder = NS(
            current_group=None,
            logical_topk_indices=torch.empty((8, 8), dtype=torch.int32),
            max_decode_rows=8,
            register_layer=Mock(return_value=(outer, 0)),
        )
        with patch.object(urma_group, "shared_copy_stream", side_effect=RuntimeError("no producer")):
            group, index = urma_group.register_prefetch_index_layer(
                builder, True, self.config, row_width=656, kv_cache_dtype="fp8"
            )
        self.assertIs(group, outer)
        self.assertEqual(index, 0)
        builder.register_layer.assert_called_once()
        self.profile(leader)
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)
        self._pd(enabled=True)
        with (
            patch.object(urma_group, "shared_copy_stream", side_effect=RuntimeError("no producer")),
            self.assertRaisesRegex(RuntimeError, "no producer"),
        ):
            urma_group.register_prefetch_index_layer(builder, True, self.config, row_width=656, kv_cache_dtype="fp8")
        builder.register_layer.assert_called_once()

    def test_follower_registration_error_is_not_retried(self):
        self._pd(omit=True)
        group = Mock()
        group.register_layer.side_effect = RuntimeError("partly registered")
        builder = NS(current_group=group, register_layer=Mock())
        with self.assertRaisesRegex(RuntimeError, "partly registered"):
            urma_group.register_prefetch_index_layer(builder, False, self.config, row_width=656, kv_cache_dtype="fp8")
        group.register_layer.assert_called_once()
        builder.register_layer.assert_not_called()

    def test_bind_round_requires_all_followers_and_resets_on_rebind(self):
        self._pd(enabled=True)
        a, b = _leader(), _leader()
        self.profile(a, b)
        pool = object()

        def bind(cache, fail_last=False):
            group = cache.runtime.index_group
            for member in (group.leader, *group.followers):
                member.index_group = group
                member.host_cache = None
                member.hot = NS(cache=None)
                mapping = NS(_urma_pool=object() if fail_last and member is group.followers[-1] else pool)
                ops = NS(host_mapping=mapping, urma_group=None, urma_prefetch_workspace=None)
                urma_group.bind_urma_group(member, ops)
                member.cache_ops = ops

        with (
            patch.object(urma_group, "get_current_hardware_profile") as profile,
            patch.object(urma_group, "_cache_layout", return_value=(656, 1, 1, 656)),
            patch.object(urma_prefetch, "prepare_prefetch", return_value=object()),
            patch.object(urma_group.logger, "info") as info,
        ):
            profile.return_value.supports.return_value = True
            bind(a, fail_last=True)
            bind(b)
            self.assertEqual(info.call_args.args[1:3], (1, 2))
            bind(b, fail_last=True)
            with self.assertRaisesRegex(RuntimeError, "failed to bind any"):
                bind(a, fail_last=True)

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
            urma_group.resolve_prefetch_mode(self.config)
        for bad in ("false", "auto", None, 0, 1):
            self._pd(enabled=bad)
            with self.assertRaisesRegex(ValueError, "JSON boolean"):
                urma_group.resolve_prefetch_mode(self.config)
        self.probe.assert_not_called()

    def _allocate_singleton(self, alias_offset, *, invalid=False):
        arena = Mock()
        arena.initialize.return_value = 0
        arena.free.return_value = 0
        arena.uninitialize.return_value = None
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
                    host_pool.AscendHiSparseOffloadManager(656, shared=False, mode=urma_group.PrefetchMode.PD_URMA)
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
