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

from vllm_ascend.feature_validation import _validate_hisparse_config, _validate_hisparse_graph_mode
from vllm_ascend.hisparse import backend, host_pool
from vllm_ascend.hisparse.config import validate_urma_prefetch_config
from vllm_ascend.hisparse.urma import group as urma_group
from vllm_ascend.hisparse.urma import prefetch as urma_prefetch
from vllm_ascend.hisparse.urma import sync as urma_sync
from vllm_ascend.hisparse.utils import is_urma_prefetch_enabled


class _Producer(nullcontext):
    def __init__(self, ptr):
        super().__init__()
        self.npu_stream = ptr


def _leader(ptr=11, rows=2048):
    plan = torch.empty((rows, 8), dtype=torch.int32)
    runtime = NS(device=plan.device, kv_dtype=torch.float8_e4m3fn, row_width=656)
    group = NS(
        leader=runtime,
        followers=[NS(**vars(runtime)) for _ in range(3)],
        copy_stream=_Producer(ptr),
        shared_topk=NS(swap_host_physical_rows=plan),
    )
    group._ascend_urma_producer_stream = group.copy_stream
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
            kv_transfer_config=NS(
                kv_connector="HiSparseConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"host_pool_gib": 1, "enable_hisparse_urma_prefetch": True},
            ),
        )
        for target, name, value in (
            (backend, "_allocate_resolver_workspace", object()),
            (backend, "_allocate_attention_lengths", None),
            (backend, "get_aux_stream", object()),
        ):
            mock = patch.object(target, name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def profile(self, *leaders):
        layers = {str(i): NS(hisparse_cache=cache) for i, cache in enumerate(leaders)}
        with patch("vllm.v1.worker.workspace.current_workspace_manager", return_value=self.manager):
            backend.prepare_hisparse_workspaces(layers, vllm_config=self.config)

    def test_urma_opt_in_is_evaluated_on_each_profile(self):
        leader = _leader()
        producer = leader.runtime.index_group.copy_stream
        self.config.kv_transfer_config.kv_connector_extra_config.pop("enable_hisparse_urma_prefetch")
        self.profile(leader)
        self.assertIsNot(leader.runtime.index_group.copy_stream, producer)
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)

        self.config.kv_transfer_config.kv_connector_extra_config["enable_hisparse_urma_prefetch"] = True
        self.profile(leader)
        self.assertIsNotNone(leader.runtime.index_group._ascend_urma_bank)
        self.assertIs(leader.runtime.index_group.copy_stream, producer)

        self.config.kv_transfer_config.kv_connector_extra_config.pop("enable_hisparse_urma_prefetch")
        self.profile(leader)
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)
        self.assertIsNot(leader.runtime.index_group.copy_stream, producer)

    def test_profile_shares_only_compatible_banks(self):
        a, b, c, d = _leader(), _leader(rows=1024), _leader(ptr=12), _leader(rows=512)
        # The descriptor bank only covers the URMA row limit, even for a larger logical plan.
        a.runtime.index_group.shared_topk.swap_host_physical_rows = torch.empty(1, dtype=torch.int32).expand(2**28, 8)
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
            patch.object(urma_prefetch, "allocate_descriptor_bank") as allocate,
        ):
            first = urma_prefetch.prepare_prefetch(runtime)
            second = urma_prefetch.prepare_prefetch(runtime)
            self.assertIs(first.descriptor_bank, runtime.index_group._ascend_urma_bank.tensor)
            self.assertIs(first.descriptor_bank, second.descriptor_bank)
            with (
                patch.object(runtime.index_group, "copy_stream", _Producer(23)),
                self.assertRaisesRegex(RuntimeError, "copy stream changed"),
            ):
                urma_prefetch.prepare_prefetch(runtime)
            runtime.index_group.shared_topk.swap_host_physical_rows = torch.empty((512, 8), dtype=torch.int32)
            with self.assertRaisesRegex(RuntimeError, "capacity changed from 8192 to 4096"):
                urma_prefetch.prepare_prefetch(runtime)
            allocate.assert_not_called()

    def test_allocation_failure_is_cached_and_reported(self):
        a, b = _leader(), _leader()
        with patch.object(urma_prefetch, "allocate_descriptor_bank", side_effect=MemoryError("OOM")) as allocate:
            with self.assertRaisesRegex(RuntimeError, "failed to allocate URMA descriptor banks"):
                self.profile(a, b)
            with self.assertRaisesRegex(RuntimeError, "failed to allocate URMA descriptor banks"):
                self.profile(a)
            self.assertIsNone(a.runtime.index_group._ascend_urma_bank)
            self.assertIsNone(b.runtime.index_group._ascend_urma_bank)
            allocate.assert_called_once()

    def test_partial_allocation_failure_is_fatal(self):
        a, b = _leader(), _leader(ptr=12)
        with (
            patch.object(urma_prefetch, "allocate_descriptor_bank", side_effect=[object(), MemoryError("OOM")]),
            self.assertRaisesRegex(RuntimeError, "1 of 2 eligible groups"),
        ):
            self.profile(a, b)

    def test_no_bank_for_ineligible_groups(self):
        draft, short, bf16 = _leader(), _leader(), _leader()
        draft.draft_layer = True
        short.runtime.index_group.followers.pop()
        bf16.runtime.kv_dtype = torch.bfloat16
        with patch.object(urma_prefetch, "allocate_descriptor_bank") as allocate:
            with self.assertRaisesRegex(RuntimeError, "no eligible"):
                self.profile(draft, short, bf16)
            with self.assertRaisesRegex(RuntimeError, "no eligible"):
                self.profile()
            allocate.assert_not_called()

    def _pd(self, role="kv_consumer", enabled=True, *, omit=False, mooncake_role="kv_consumer"):
        extra = {"host_pool_gib": 1}
        if not omit:
            extra["enable_hisparse_urma_prefetch"] = enabled
        hisparse = {"kv_connector": "HiSparseConnector", "kv_role": role, "kv_connector_extra_config": extra}
        mooncake = {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": mooncake_role,
            "kv_connector_extra_config": {"transfer_backend": "memfabric"},
        }
        children = [hisparse, mooncake]
        self.config.kv_transfer_config = NS(
            kv_connector="MultiConnector", kv_connector_extra_config={"connectors": children}
        )
        self.config.parallel_config = NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_size=8,
            data_parallel_rank=6,
        )
        return children

    def _assert_invalid(self, message):
        with self.assertRaisesRegex(ValueError, message):
            validate_urma_prefetch_config(self.config)

    def test_split_requires_pd_decode_opt_in_and_standard_c8_plan(self):
        leader = _leader(rows=4)
        group = leader.runtime.index_group
        group.shared_topk.swap_host_physical_rows = torch.empty((4, 2048), dtype=torch.int32)
        with patch.object(urma_prefetch, "_C8_SPLIT_LIMIT", 3072):
            self.profile(leader)
            self.assertIsNone(group._ascend_urma_bank.split)
            self._pd(enabled=False)
            self.profile(leader)
            self.assertIsNone(group._ascend_urma_bank)
            self._pd()
            group._ascend_gather_plan = True
            self.profile(leader)
            self.assertIsNone(group._ascend_urma_bank.split)
            group._ascend_gather_plan = False
            with patch.object(urma_prefetch, "_C8_SPLIT_BY_REQUEST", False):
                self.profile(leader)
                self.assertIsNotNone(group._ascend_urma_bank.split.owner)
            with patch.object(urma_prefetch, "_C8_SPLIT_BY_REQUEST", True):
                self.profile(leader)
                self.assertIsNone(group._ascend_urma_bank.split.owner)

    def test_request_split_uses_profiled_plan_only_for_matching_layouts(self):
        self._pd()
        leader = _leader(rows=4)
        runtime = leader.runtime
        group = runtime.index_group
        group.shared_topk.swap_host_physical_rows = torch.empty((4, 2048), dtype=torch.int32)
        with (
            patch.object(urma_prefetch, "_C8_SPLIT_LIMIT", 3072),
            patch.object(urma_prefetch, "_C8_SPLIT_BY_REQUEST", True),
        ):
            self.profile(leader)
        bank = group._ascend_urma_bank
        self.assertIsNone(bank.split.owner)
        self.assertEqual(bank.split.residual.shape, (4, 2056))
        self.assertTrue(torch.all(bank.split.residual[:, :2048] == -1))
        self.assertTrue(torch.all(bank.split.residual[:, 2048:] == 0))

        pool = NS(device=bank.tensor.device, arena=object(), zero_address=1)
        registration = NS(_urma_pool=pool, address_of=lambda host: host.data_ptr())
        for layer in (runtime, *group.followers):
            layer.registered_host_pool = NS(_hisparse_registration=registration)
            layer.host_cache = torch.empty((8, 656), dtype=torch.uint8)
            layer.hot = NS(cache=torch.empty((1, 8, 656), dtype=torch.uint8))
            layer.cache_ops = NS(overlap_host_cache=layer.host_cache)
        runtime.cache_ops.urma_prefetch_workspace = NS(pool=pool, topk=2048, capacity=bank.capacity, split=bank.split)
        producer = NS(device=pool.device, stream_id=11)
        src = group.shared_topk.swap_host_physical_rows[:2]
        dst = torch.empty_like(src)
        counts = torch.tensor([2, 1], dtype=torch.int32)
        plan = torch.empty((2, 2056), dtype=torch.int32)
        ids = torch.tensor([0, 0], dtype=torch.int32)
        valid = torch.tensor([2], dtype=torch.int32)

        def capture(ws, rows, topk, bindings, stream, build, *, limit):
            self.assertEqual(limit, 3072 if stride == 8 else None)
            build(bank.tensor, rows * topk)
            return NS(c8_plan=None, payload_events=[[i] for i in range(3)])

        def build(source, destination, selected, *args, request_split=None, row_split=None, request_trace=None):
            self.assertIsNone(row_split)
            self.assertIsNone(request_trace)
            self.assertIs(selected, counts)
            if request_split is not None:
                requests, rows, original, residual, limit = request_split
                self.assertIs(requests, ids)
                self.assertIs(rows, valid)
                self.assertIs(original, plan)
                self.assertEqual(limit, 3072)
                residual.fill_(17)

        for stride in (8, 9):
            runtime.cache_ops.attention_block_stride = stride
            bank.split.residual.zero_()
            builder = Mock(side_effect=build)
            with (
                self.subTest(stride=stride),
                patch.object(torch, "npu", NS(current_stream=lambda: producer), create=True),
                patch("vllm_ascend.hisparse.cache_ops._check_packed_cache"),
                patch.object(urma_prefetch, "capture_device", capture),
                patch("vllm_ascend.ops.triton.hisparse.build_urma_descriptors", builder),
                urma_sync.capture_scope(NS()),
            ):
                ticket = urma_prefetch.prefetch_followers(
                    runtime, group.followers, src, dst, counts, producer, c8_inputs=(plan, src, ids, valid)
                )
                self.assertEqual(ticket.payload_events, [[0], [1], [2]])
                builder.assert_called_once()
                if stride == 8:
                    self.assertEqual(ticket.c8_plan.shape, plan.shape)
                    self.assertEqual(ticket.c8_plan.data_ptr(), bank.split.residual.data_ptr())
                    self.assertTrue(torch.all(ticket.c8_plan == 17))
                    self.assertTrue(torch.all(bank.split.residual[2:] == 0))
                else:
                    self.assertIsNone(ticket.c8_plan)
                    self.assertTrue(torch.all(bank.split.residual == 0))

    def test_pd_opt_in_and_reprofile(self):
        leader = _leader()
        for role in ("kv_consumer", "kv_both"):
            with self.subTest(role=role):
                self._pd(role)
                self.profile(leader)
                self.assertIsNotNone(leader.runtime.index_group._ascend_urma_bank)

        self._pd(enabled=False)
        self.profile(leader)
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)

    def test_default_and_false_skip_urma_checks(self):
        self.config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
        self.config.kv_transfer_config.kv_connector_extra_config["enable_hisparse_urma_prefetch"] = False
        _validate_hisparse_graph_mode(self.config)
        self.assertFalse(is_urma_prefetch_enabled(self.config))
        self._pd("kv_producer", enabled=False, mooncake_role="kv_producer")
        self.assertFalse(is_urma_prefetch_enabled(self.config))
        self._pd(omit=True)
        self.config.parallel_config.tensor_parallel_size = 8
        validate_urma_prefetch_config(self.config)
        _validate_hisparse_graph_mode(self.config)
        self.assertFalse(is_urma_prefetch_enabled(self.config))

    def test_urma_graph_validation_after_compilation_setup(self):
        for mode in (CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL_AND_PIECEWISE):
            self.config.compilation_config.cudagraph_mode = mode
            _validate_hisparse_graph_mode(self.config)
        self.config.model_config.enforce_eager = True
        with self.assertRaisesRegex(ValueError, "enforce_eager"):
            _validate_hisparse_graph_mode(self.config)
        self.config.model_config.enforce_eager = False
        for mode in (None, CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE):
            self.config.compilation_config.cudagraph_mode = mode
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "FULL graph"):
                _validate_hisparse_graph_mode(self.config)

    def test_startup_validates_urma_only_with_hisparse(self):
        hi, mooncake = self._pd()
        ascend_config = NS(sparse_kv_offload_config=NS(enabled=False))
        mooncake["kv_connector_extra_config"]["enable_hisparse_urma_prefetch"] = False
        _validate_hisparse_config(self.config, ascend_config)
        self.assertTrue(is_urma_prefetch_enabled(self.config))
        hi["enable_hisparse_urma_prefetch"] = True
        with self.assertRaisesRegex(ValueError, "belongs in HiSparseConnector"):
            _validate_hisparse_config(self.config, ascend_config)
        self.config.attention_config.hisparse_config = None
        _validate_hisparse_config(self.config, ascend_config)

    def test_urma_checks_pd_children_only_on_opt_in(self):
        hi, mooncake = self._pd()
        for name in ("MooncakeConnector", "CustomConnector"):
            with self.subTest(name=name), patch.dict(mooncake, kv_connector=name):
                self._assert_invalid("requires MooncakeConnectorV2")
                with patch.dict(hi["kv_connector_extra_config"], enable_hisparse_urma_prefetch=False):
                    validate_urma_prefetch_config(self.config)
                    self.assertFalse(is_urma_prefetch_enabled(self.config))

        for child in (hi, mooncake):
            with self.subTest(name=child["kv_connector"]), patch.dict(child, kv_role="kv_producer"):
                self._assert_invalid("requires a Decode worker")
        with patch.dict(mooncake, kv_role="kv_both"):
            self._assert_invalid("kv_role=kv_consumer")
        mooncake["kv_connector_extra_config"].pop("transfer_backend")
        self._assert_invalid("transfer_backend=memfabric")

    def test_urma_rejects_ambiguous_pd_transports_and_custom_implementations(self):
        children = self._pd()
        for connector in (vars(self.config.kv_transfer_config), *children):
            with patch.dict(connector, kv_connector_module_path="example.custom"):
                self._assert_invalid("built-in")
        children.append(dict(children[1]))
        self._assert_invalid("at most one MooncakeConnectorV2")

    def test_urma_preserves_multi_connector_child_roles(self):
        children = self._pd("kv_both")
        self.config.kv_transfer_config.kv_role = "kv_producer"
        validate_urma_prefetch_config(self.config)
        self.assertTrue(is_urma_prefetch_enabled(self.config))
        self.config.kv_transfer_config.kv_role = "kv_both"
        self.config.parallel_config.tensor_parallel_size = 8
        for name in ("AscendStoreConnector", "OffloadingConnector"):
            with self.subTest(name=name):
                children[1] = {"kv_connector": name, "kv_role": "kv_both"}
                validate_urma_prefetch_config(self.config)
                self.assertTrue(is_urma_prefetch_enabled(self.config))

    def test_urma_preserves_memfabric_pd_with_store_or_offloading(self):
        for name, role, index in (("AscendStoreConnector", "kv_consumer", 2), ("OffloadingConnector", "kv_both", 1)):
            with self.subTest(name=name):
                children = self._pd(role)
                self.config.kv_transfer_config.kv_role = role
                mooncake = children[1]
                children.insert(index, {"kv_connector": name, "kv_role": role})
                for push in (False, True):
                    mooncake["kv_connector_extra_config"]["use_layerwise"] = push
                    validate_urma_prefetch_config(self.config)
                    self.assertTrue(is_urma_prefetch_enabled(self.config))
                self.config.parallel_config.tensor_parallel_size = 8
                with self.assertRaisesRegex(ValueError, "TP=PP=PCP=DCP=1"):
                    validate_urma_prefetch_config(self.config)

    def test_only_hisparse_prefetch_key_requires_boolean(self):
        extra = self.config.kv_transfer_config.kv_connector_extra_config
        for bad in ("true", "false", "auto", None, 0, 1):
            with self.subTest(value=bad):
                extra["enable_hisparse_urma_prefetch"] = bad
                self._assert_invalid("JSON boolean")
        self._pd(enabled="true")
        self._assert_invalid("JSON boolean")

        _, mooncake = self._pd(omit=True)
        extra = self.config.kv_transfer_config.kv_connector_extra_config
        for options in (extra, mooncake, mooncake["kv_connector_extra_config"]):
            with patch.dict(options, enable_hisparse_urma_prefetch="true"):
                validate_urma_prefetch_config(self.config)
                self.assertFalse(is_urma_prefetch_enabled(self.config))

    def test_pd_reprofile_clears_banks_for_ineligible_groups(self):
        self._pd()
        valid, draft = _leader(), _leader()
        self.profile(valid, draft)
        self.assertIsNotNone(draft.runtime.index_group._ascend_urma_bank)
        draft.draft_layer = True
        self.profile(valid, draft)
        self.assertIsNotNone(valid.runtime.index_group._ascend_urma_bank)
        self.assertIsNone(draft.runtime.index_group._ascend_urma_bank)
        valid.runtime.kv_dtype = torch.bfloat16
        with self.assertRaisesRegex(RuntimeError, "no eligible"):
            self.profile(valid, draft)
        self.assertIsNone(valid.runtime.index_group._ascend_urma_bank)

    def test_create_cache_ops_requires_aicpu_pool_only_for_profiled_bank(self):
        impl = backend.AscendHiSparseBackend()
        leader = _leader()
        runtime = leader.runtime
        hot = torch.empty((1, 128, 656), dtype=runtime.kv_dtype)
        runtime.hot = NS(cache=hot, attention_cache=hot, block_size=128)
        runtime.registered_host_pool = NS(_hisparse_registration=NS(_urma_pool=None))
        lengths = (torch.zeros(1, dtype=torch.int32), torch.empty(1, dtype=torch.int32))
        with patch.object(backend, "_allocate_attention_lengths", return_value=lengths):
            self.assertIsNone(impl.create_cache_ops(runtime).urma_group)
            self.profile(leader)
            with self.assertRaisesRegex(RuntimeError, "requires an AICPU host pool"):
                impl.create_cache_ops(runtime)

    def test_bind_preserves_cache_layout_error(self):
        leader = _leader()
        self.profile(leader)
        leader.runtime.host_cache = torch.empty(1)
        leader.runtime.hot = NS(cache=None)
        ops = NS(host_mapping=NS(_urma_pool=object()), urma_group=None)
        with self.assertRaisesRegex(RuntimeError, "Invalid HiSparse URMA cache layout") as caught:
            urma_group.bind_urma_group(leader.runtime, ops)
        self.assertIsInstance(caught.exception.__cause__, ValueError)
        self.assertIn("contiguous CPU", str(caught.exception.__cause__))

    def test_producer_failure_is_not_retried(self):
        builder = NS(
            current_group=None,
            logical_topk_indices=torch.empty((8, 8), dtype=torch.int32),
            max_decode_rows=8,
            register_layer=Mock(),
        )
        with (
            patch.object(urma_group, "shared_copy_stream", side_effect=RuntimeError("no producer")),
            self.assertRaisesRegex(RuntimeError, "no producer"),
        ):
            urma_group.register_urma_index_layer(builder, True, self.config, row_width=656, kv_cache_dtype="fp8")
        builder.register_layer.assert_not_called()

    def test_follower_registration_error_is_not_retried(self):
        self._pd()
        group = Mock()
        group.register_layer.side_effect = RuntimeError("partly registered")
        builder = NS(current_group=group, register_layer=Mock())
        with self.assertRaisesRegex(RuntimeError, "partly registered"):
            urma_group.register_urma_index_layer(builder, False, self.config, row_width=656, kv_cache_dtype="fp8")
        group.register_layer.assert_called_once()
        builder.register_layer.assert_not_called()

    def test_followers_share_leader_dispatcher_after_rebind(self):
        leader = _leader()
        self.profile(leader)
        group = leader.runtime.index_group
        pool = object()

        def bind(member, host_pool):
            member.index_group = group
            member.host_cache = None
            member.hot = NS(cache=None)
            ops = NS(host_mapping=NS(_urma_pool=host_pool))
            urma_group.bind_urma_group(member, ops)
            member.cache_ops = ops
            return ops.urma_group

        with (
            patch.object(urma_group, "_cache_layout"),
            patch.object(urma_prefetch, "prepare_prefetch", return_value=object()),
        ):
            group.leader.cache_ops = None
            with self.assertRaisesRegex(RuntimeError, "leader before its followers"):
                bind(group.followers[0], pool)
            first = bind(group.leader, pool)
            with self.assertRaisesRegex(RuntimeError, "follower and leader must share"):
                bind(group.followers[0], object())
            second = bind(group.leader, pool)
            self.assertIsNot(first, second)
            for follower in group.followers:
                self.assertIs(bind(follower, pool), second)

    def test_pd_parallelism_is_checked_at_startup(self):
        for field in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        ):
            self._pd()
            setattr(self.config.parallel_config, field, 2)
            with self.subTest(field=field):
                self._assert_invalid("TP=PP=PCP=DCP=1")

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

    def test_dp_shared_invalid_dva_rolls_back_without_mte(self):
        for case, alias in (
            ("missing", 0),
            ("SDK error", lambda _: -3),
            ("non-linear", lambda _: 0x10000),
        ):
            with self.subTest(case=case):
                registration, arena, backing = self._allocate_singleton(alias, invalid=True)
                self.assertIsNone(registration)
                arena.free.assert_called_once_with(ctypes.addressof(backing))
                arena.uninitialize.assert_called_once()
                arena.sparse_copy.assert_not_called()
