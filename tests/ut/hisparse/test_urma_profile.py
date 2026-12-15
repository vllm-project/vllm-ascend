# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU regression tests for profile-time URMA descriptor storage."""

from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.workspace import WorkspaceManager

from vllm_ascend.hisparse import backend, urma_group, urma_prefetch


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
        probe = patch.object(urma_group, "_is_urma_runtime_available", return_value=True)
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
        self.config.kv_transfer_config = NS(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                    }
                ]
            },
        )
        self.probe.reset_mock()
        self.profile(leader)
        self.probe.assert_not_called()
        self.assertIsNone(urma_prefetch.prepare_prefetch(leader.runtime))

    def test_pd_producer_node_skips_bank_allocation(self):
        leader = _leader()
        self.config.kv_transfer_config = NS(
            kv_connector="MultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_producer",
                        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                    }
                ]
            },
        )
        with patch.object(urma_prefetch, "allocate_descriptor_bank") as allocate:
            self.profile(leader)
            allocate.assert_not_called()
        self.probe.assert_not_called()
        self.assertIsNone(leader.runtime.index_group._ascend_urma_bank)
