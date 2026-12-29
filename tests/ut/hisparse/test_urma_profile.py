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
            kv_transfer_config=NS(
                kv_connector="HiSparseConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"host_pool_gib": 1, "enable_hisparse_urma_prefetch": True},
            ),
        )
        urma_group._validate_urma_prefetch.cache_clear()
        self.addCleanup(urma_group._validate_urma_prefetch.cache_clear)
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

    def test_urma_opt_in_is_evaluated_on_each_profile(self):
        leader = _leader()
        self.config.kv_transfer_config.kv_connector_extra_config.pop("enable_hisparse_urma_prefetch")
        self.profile(leader)
        self.probe.assert_not_called()
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)

        self.config.kv_transfer_config.kv_connector_extra_config["enable_hisparse_urma_prefetch"] = True
        self.profile(leader)
        self.probe.assert_called_once_with()
        self.assertIsNotNone(leader.runtime.index_group._ascend_urma_bank)

        self.config.kv_transfer_config.kv_connector_extra_config.pop("enable_hisparse_urma_prefetch")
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
        with (
            patch.object(urma_prefetch, "allocate_descriptor_bank", side_effect=MemoryError("OOM")) as allocate,
            patch.object(urma_group, "get_current_hardware_profile") as profile,
        ):
            profile.return_value.supports.return_value = True
            with self.assertRaisesRegex(RuntimeError, "failed to allocate URMA descriptor banks"):
                self.profile(a, b)
            with self.assertRaisesRegex(RuntimeError, "failed to allocate URMA descriptor banks"):
                self.profile(a)
            for cache in (a, b, _leader()):
                ops = NS(host_mapping=NS(_urma_pool=object()), urma_group=None, urma_prefetch_workspace=None)
                urma_group.bind_urma_group(cache.runtime, ops)
                self.assertIsNone(ops.urma_group)
                self.assertIsNone(ops.urma_prefetch_workspace)
                self.assertIsNone(urma_prefetch.prepare_prefetch(cache.runtime))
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
            self.config.model_config.enforce_eager = True
            with self.assertRaisesRegex(ValueError, "enforce_eager"):
                self.profile(_leader())
            self.config.model_config.enforce_eager = False
            self.config.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
            with self.assertRaisesRegex(ValueError, "FULL graph"):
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
        self.config.kv_transfer_config = NS(
            kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [hisparse, mooncake]}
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
        for role, mooncake_role, enabled in [
            ("kv_consumer", "kv_consumer", True),
            ("kv_both", "kv_consumer", True),
            ("kv_producer", "kv_producer", False),
            ("kv_consumer", "kv_consumer", False),
        ]:
            self._pd(role, enabled, mooncake_role=mooncake_role)
            leader = _leader()
            self.assertIs(urma_group.resolve_urma_prefetch_enabled(self.config), enabled)
            self.profile(leader)
            self.assertEqual(leader.runtime.index_group._ascend_urma_bank is not None, enabled)
        self.probe.assert_called_once_with()

    def test_default_and_false_do_not_probe_urma(self):
        self.config.compilation_config.decode_cudagraph_capture_request_sizes = []
        for extra in ({}, {"enable_hisparse_urma_prefetch": False}):
            self.config.kv_transfer_config.kv_connector_extra_config = extra
            self.assertFalse(urma_group.resolve_urma_prefetch_enabled(self.config))
        for role, mooncake_role in (
            ("kv_consumer", "kv_consumer"),
            ("kv_both", "kv_consumer"),
            ("kv_producer", "kv_producer"),
        ):
            for omit in (True, False):
                self._pd(role, enabled=False, omit=omit, mooncake_role=mooncake_role)
                self.assertFalse(urma_group.resolve_urma_prefetch_enabled(self.config))
                self.config.parallel_config.tensor_parallel_size = 8
                self.assertFalse(urma_group.resolve_urma_prefetch_enabled(self.config))
        self.probe.assert_not_called()

    def test_empty_decode_capture_sizes_rejected_even_after_cached_validation(self):
        compilation = self.config.compilation_config
        compilation.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        compilation.prefill_cudagraph_capture_token_sizes = [16]
        for sizes in (None, [1]):
            compilation.decode_cudagraph_capture_request_sizes = sizes
            self.assertTrue(urma_group.resolve_urma_prefetch_enabled(self.config))
        self.probe.assert_called_once_with()

        compilation.decode_cudagraph_capture_request_sizes = []
        self.probe.reset_mock()
        for mode in (CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY):
            compilation.cudagraph_mode = mode
            with self.assertRaisesRegex(ValueError, "decode_cudagraph_capture_request_sizes"):
                urma_group.resolve_urma_prefetch_enabled(self.config)
        self.probe.assert_not_called()

    def test_urma_requires_a_usable_target_graph_after_core_clipping(self):
        compilation = self.config.compilation_config
        compilation.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        compilation.max_cudagraph_capture_size = 2048
        self.config.uniform_decode_query_len = 4
        self.config.get_decode_cudagraph_query_lens = lambda q: {q: 512}
        self.config.speculative_config = NS(enable_adaptive_verification=False)
        for sizes, cap, usable in (
            ([1], 4, True),
            ([1], 3, False),  # A draft or prefill graph cannot serve the target.
            ([257], 2048, False),  # The only target graph has 1028 tokens.
            ([257], 512, True),  # Core clips the first oversized request count.
            ([256, 257], 2048, True),
        ):
            with self.subTest(sizes=sizes, cap=cap):
                compilation.decode_cudagraph_capture_request_sizes = sizes
                compilation.max_decode_cudagraph_capture_tokens = cap
                if usable:
                    self.assertTrue(urma_group.resolve_urma_prefetch_enabled(self.config))
                else:
                    with self.assertRaisesRegex(ValueError, "FULL target decode graph"):
                        urma_group.resolve_urma_prefetch_enabled(self.config)

        self.config.speculative_config.enable_adaptive_verification = True
        self.config.get_varlen_decode_cudagraph_token_sizes = lambda q: []
        with self.assertRaisesRegex(ValueError, "FULL target decode graph"):
            urma_group.resolve_urma_prefetch_enabled(self.config)

    def test_rejects_old_key_even_if_disabled_or_combined_with_new_key(self):
        for value in (False, True, None):
            self._pd()
            extra = self.config.kv_transfer_config.kv_connector_extra_config
            for options in [
                extra,
                *extra["connectors"],
                *(c["kv_connector_extra_config"] for c in extra["connectors"]),
            ]:
                options["hisparse_shared_urma"] = value
                with self.assertRaisesRegex(
                    ValueError, "hisparse_shared_urma.*HiSparseConnector.*enable_hisparse_urma_prefetch"
                ):
                    urma_group.resolve_urma_prefetch_enabled(self.config)
                del options["hisparse_shared_urma"]
        self.config.kv_transfer_config = NS(
            kv_connector="MooncakeConnectorV2", kv_connector_extra_config={"hisparse_shared_urma": False}
        )
        with self.assertRaisesRegex(ValueError, "Remove hisparse_shared_urma"):
            urma_group.resolve_urma_prefetch_enabled(self.config)
        self.probe.assert_not_called()

    def test_startup_validates_urma_only_with_hisparse(self):
        from vllm_ascend.feature_validation import _validate_hisparse_config

        self._pd()
        ascend_config = NS(sparse_kv_offload_config=NS(enabled=False))
        _validate_hisparse_config(self.config, ascend_config)
        mooncake = self.config.kv_transfer_config.kv_connector_extra_config["connectors"][1]
        mooncake["kv_connector_extra_config"]["hisparse_shared_urma"] = False
        with self.assertRaisesRegex(ValueError, "Remove hisparse_shared_urma"):
            _validate_hisparse_config(self.config, ascend_config)
        self.config.kv_transfer_config = NS(**mooncake)
        self.config.attention_config.hisparse_config = None
        _validate_hisparse_config(self.config, ascend_config)
        self.probe.assert_not_called()

    def test_urma_checks_pd_children_only_on_opt_in(self):
        for name, role, message in (
            ("MooncakeConnector", "kv_consumer", "requires MooncakeConnectorV2"),
            ("CustomConnector", "kv_consumer", "requires MooncakeConnectorV2"),
            ("MultiConnector", "kv_consumer", "requires MooncakeConnectorV2"),
            ("MooncakePullConnector", "kv_consumer", "requires MooncakeConnectorV2"),
            ("MooncakeSFACompatibleConnector", "kv_consumer", "requires MooncakeConnectorV2"),
            ("LayerwisePoolConnector", "kv_consumer", "requires MooncakeConnectorV2"),
            ("MooncakePushConnector", "kv_producer", "requires a Decode worker"),
            ("MooncakeConnectorV2", "kv_both", "kv_role=kv_consumer"),
        ):
            with self.subTest(name=name, role=role):
                self._pd("kv_both", mooncake_role=role)
                self.config.parallel_config.tensor_parallel_size = 8
                hi, transport = self.config.kv_transfer_config.kv_connector_extra_config["connectors"]
                transport["kv_connector"] = name
                with self.assertRaisesRegex(ValueError, message):
                    urma_group.resolve_urma_prefetch_enabled(self.config)
                hi["kv_connector_extra_config"]["enable_hisparse_urma_prefetch"] = False
                self.assertFalse(urma_group.resolve_urma_prefetch_enabled(self.config))
                del hi["kv_connector_extra_config"]["enable_hisparse_urma_prefetch"]
                self.assertFalse(urma_group.resolve_urma_prefetch_enabled(self.config))
        self.probe.assert_not_called()

    def test_urma_rejects_ambiguous_pd_transports_and_custom_implementations(self):
        for name in ("MooncakeConnectorV2", "MooncakeConnector"):
            with self.subTest(name=name):
                self._pd()
                children = self.config.kv_transfer_config.kv_connector_extra_config["connectors"]
                children.append(dict(children[1], kv_connector=name))
                with self.assertRaisesRegex(ValueError, "MooncakeConnectorV2"):
                    urma_group.resolve_urma_prefetch_enabled(self.config)
        self._pd()
        transfer = self.config.kv_transfer_config
        for connector in (vars(transfer), *transfer.kv_connector_extra_config["connectors"]):
            with self.subTest(name=connector["kv_connector"]):
                connector["kv_connector_module_path"] = "example.custom"
                with self.assertRaisesRegex(ValueError, "built-in"):
                    urma_group.resolve_urma_prefetch_enabled(self.config)
                del connector["kv_connector_module_path"]
        self.probe.assert_not_called()

    def test_urma_preserves_multi_connector_child_roles(self):
        self._pd("kv_both")
        transfer = self.config.kv_transfer_config
        transfer.kv_role = "kv_producer"
        self.assertTrue(urma_group.resolve_urma_prefetch_enabled(self.config))
        transfer.kv_role = "kv_both"
        children = transfer.kv_connector_extra_config["connectors"]
        self.config.parallel_config.tensor_parallel_size = 8
        for name in ("AscendStoreConnector", "OffloadingConnector"):
            with self.subTest(name=name):
                children[1] = {"kv_connector": name, "kv_role": "kv_both"}
                self.assertTrue(urma_group.resolve_urma_prefetch_enabled(self.config))

    def test_urma_preserves_memfabric_pd_with_store_or_offloading(self):
        for name, role, index in (("AscendStoreConnector", "kv_consumer", 2), ("OffloadingConnector", "kv_both", 1)):
            with self.subTest(name=name):
                self._pd(role)
                transfer = self.config.kv_transfer_config
                transfer.kv_role = role
                children = transfer.kv_connector_extra_config["connectors"]
                mooncake = children[1]
                children.insert(index, {"kv_connector": name, "kv_role": role})
                for push in (False, True):
                    mooncake["kv_connector_extra_config"]["use_layerwise"] = push
                    self.assertTrue(urma_group.resolve_urma_prefetch_enabled(self.config))
                self.config.parallel_config.tensor_parallel_size = 8
                with self.assertRaisesRegex(ValueError, "TP=PP=PCP=DCP=1"):
                    urma_group.resolve_urma_prefetch_enabled(self.config)

    def test_new_key_requires_hisparse_and_correct_placement(self):
        for bad in ("true", None, 0, 1):
            self.config.kv_transfer_config.kv_connector_extra_config["enable_hisparse_urma_prefetch"] = bad
            with self.assertRaisesRegex(ValueError, "JSON boolean"):
                urma_group.resolve_urma_prefetch_enabled(self.config)
        self._pd(omit=True)
        extra = self.config.kv_transfer_config.kv_connector_extra_config
        for options in [extra, *extra["connectors"], extra["connectors"][1]["kv_connector_extra_config"]]:
            options["enable_hisparse_urma_prefetch"] = False
            with self.assertRaisesRegex(ValueError, "belongs in HiSparseConnector"):
                urma_group.resolve_urma_prefetch_enabled(self.config)
            del options["enable_hisparse_urma_prefetch"]
        self._pd(mooncake_role="kv_producer")
        with self.assertRaisesRegex(ValueError, "Decode worker"):
            urma_group.resolve_urma_prefetch_enabled(self.config)
        self._pd("kv_producer")
        with self.assertRaisesRegex(ValueError, "Decode worker"):
            urma_group.resolve_urma_prefetch_enabled(self.config)
        self._pd()
        self.config.attention_config.hisparse_config = None
        with self.assertRaisesRegex(ValueError, "requires HiSparse"):
            urma_group.resolve_urma_prefetch_enabled(self.config)
        self.probe.assert_not_called()

    def test_dp_shared_zero_or_partial_eligible_groups_and_reprofile_isolation(self):
        bf16 = _leader()
        bf16.runtime.kv_dtype = torch.bfloat16
        self._pd()
        self.config.compilation_config.static_forward_context = {"0": NS(hisparse_cache=bf16)}
        with self.assertRaisesRegex(RuntimeError, r"no eligible 1\+3 FP8 C8"):
            self.profile(bf16)
        self.assertEqual(urma_group.profiled_urma_bank_state(self.config), (True, 1, 0))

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
        with (
            patch.object(urma_group, "get_current_hardware_profile") as profile,
            self.assertRaisesRegex(RuntimeError, "Invalid HiSparse URMA cache layout") as caught,
        ):
            profile.return_value.supports.return_value = True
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
            bind(a)
            bind(b)
            self.assertEqual(info.call_args.args[1:3], (2, 2))
            info.reset_mock()
            bind(b)
            bind(b)
            info.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "follower and leader must share"):
                bind(a, fail_last=True)
            # Retrying in reverse order must not reuse B's earlier success.
            bind(a)
            info.assert_not_called()
            bind(b)
            info.assert_called_once_with("HiSparse URMA bound %d/%d ready groups.", 2, 2)

    def test_dp_shared_rejects_invalid_configuration_before_probe(self):
        # A missing decode grid must not mask an incompatible topology or eager mode.
        self.config.compilation_config.decode_cudagraph_capture_request_sizes = []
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
        child = self.config.kv_transfer_config.kv_connector_extra_config["connectors"][1]
        child["kv_connector_extra_config"].pop("transfer_backend")
        with self.assertRaisesRegex(ValueError, "transfer_backend=memfabric"):
            urma_group.resolve_urma_prefetch_enabled(self.config)
        for bad in ("false", "auto", None, 0, 1):
            self._pd(enabled=bad)
            with self.assertRaisesRegex(ValueError, "JSON boolean"):
                urma_group.resolve_urma_prefetch_enabled(self.config)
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
