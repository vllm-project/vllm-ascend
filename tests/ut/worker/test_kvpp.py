# SPDX-License-Identifier: Apache-2.0
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.config import KVTransferConfig

from tests.ut.kvpp_utils import (
    ManualExecutor,
    allocate_kvpp_test_cache,
    indexer_name,
    layer_name,
    make_attention_cache_case,
    make_cache_config,
    make_dspark_kvpp_case,
    make_kvpp_config,
    make_kvpp_specs,
    make_layer_cache_configs,
)
from vllm_ascend.core.kv_cache_placement import (
    apply_kvpp_kv_cache_plan,
    create_kvpp_cache_allocation_plan,
    register_kvpp_draft_layers,
)
from vllm_ascend.distributed import kvpp as transport_module
from vllm_ascend.worker.v2 import kvpp


class TestKVPPRuntime(TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.events: list[tuple[object, ...]] = []
        self.compute = object()
        self.transfer = Mock()
        self.executor = ManualExecutor()

        def make_event():
            event = Mock()
            event.record.side_effect = lambda stream: self.events.append(("ready", event, stream))
            return event

        stack.enter_context(
            patch.multiple(
                torch.npu,
                current_device=lambda: 3,
                set_device=lambda device: self.events.append(("device", device)),
                current_stream=lambda: self.compute,
                Stream=lambda: self.transfer,
                Event=make_event,
                stream=nullcontext,
            )
        )
        stack.enter_context(patch.object(kvpp, "ThreadPoolExecutor", return_value=self.executor))
        self.group = SimpleNamespace(rank_in_group=1, ranks=[4, 9], device_group=object())
        stack.enter_context(patch.object(kvpp, "get_kvpp_group", return_value=self.group))
        self.broadcast = stack.enter_context(patch.object(transport_module.dist, "broadcast"))

    def test_broadcast_covers_only_the_contiguous_mla_and_indexer_bundle(self):
        main, indexer, mtp = layer_name(9), indexer_name(9), layer_name(17)
        for explicit in (False, True):
            with self.subTest(explicit=explicit):
                config = make_kvpp_config(2)
                _, specs, layers = make_attention_cache_case(False)
                specs = {main: specs[main], indexer: specs[indexer], mtp: make_kvpp_specs()[mtp]}
                config.model_config.hf_text_config = SimpleNamespace(index_topk=2048)
                context = config.compilation_config.static_forward_context
                context[main] = layers[main]
                context[indexer] = layers[indexer]
                context[indexer].impl = SimpleNamespace()
                context[main].impl = SimpleNamespace()
                runner = SimpleNamespace(speculator=SimpleNamespace(draft_attn_layer_names={mtp}))
                register_kvpp_draft_layers(config, runner, specs, is_last_pp_rank=True)
                # Two blocks of BF16 latent/RoPE and INT8 indexer with FP16 scales.
                backing = torch.full((124,), -1, dtype=torch.int8)
                components = (
                    backing[2:66].view(torch.bfloat16),
                    backing[66:98].view(torch.bfloat16),
                    backing[98:114],
                    backing[114:122].view(torch.float16),
                )
                caches = {main: components[:2], indexer: components[2:], mtp: (torch.zeros(192, dtype=torch.int8),)}
                if not explicit:
                    for name, parts in caches.items():
                        context[name].kv_cache = parts
                plan = create_kvpp_cache_allocation_plan(
                    config, make_layer_cache_configs(specs), self.group.rank_in_group
                )
                runtime = kvpp.KVPPRuntime.create_from_kv_cache(
                    vllm_config=config,
                    kv_cache_config=apply_kvpp_kv_cache_plan(make_cache_config(specs, 2), plan),
                    static_forward_context=context,
                    kv_caches=caches if explicit else None,
                )
                self.assertEqual(runtime.scheduler.attention_layer_names, (main,))
                self.assertFalse(hasattr(context[indexer].impl, "layerwise_kv_cache_hook"))
                self.assertFalse(hasattr(context[mtp].impl, "layerwise_kv_cache_hook"))
                self.broadcast.reset_mock()
                runtime.prepare_forward(True)
                self.executor.run_next()
                context[main].impl.layerwise_kv_cache_hook.wait_for_layer(main)
                runtime.complete_forward()
                self.assertEqual(self.broadcast.call_count, 1)
                payload = self.broadcast.call_args.args[0]
                self.assertEqual(self.broadcast.call_args.kwargs["src"], 4)
                self.assertEqual((payload.dtype, payload.shape, payload.storage_offset()), (torch.int8, (120,), 2))
                payload.copy_(torch.arange(120, dtype=torch.int8))
                for part, start, end in zip(components, (0, 64, 96, 112), (64, 96, 112, 120), strict=True):
                    torch.testing.assert_close(part.view(torch.int8), torch.arange(start, end, dtype=torch.int8))
                self.assertTrue(torch.all(backing[[0, 1, -2, -1]] == -1))
                self.assertEqual(torch.count_nonzero(caches[mtp][0]), 0)

    def test_inactive_runtime_does_not_install_hooks_or_schedule_work(self):
        for enabled, tp, draft_only in ((False, 3, False), (True, 1, False), (True, 3, True)):
            with self.subTest(enabled=enabled, tp=tp, draft_only=draft_only):
                config = make_kvpp_config(tp)
                config.additional_config["enable_kvpp"] = enabled
                context = config.compilation_config.static_forward_context
                specs = make_kvpp_specs()
                if draft_only:
                    specs = {layer_name(17): specs[layer_name(17)]}
                kv_cache_config = make_cache_config(specs)
                if enabled:
                    plan = create_kvpp_cache_allocation_plan(
                        config, make_layer_cache_configs(specs), self.group.rank_in_group
                    )
                    kv_cache_config = apply_kvpp_kv_cache_plan(kv_cache_config, plan)
                runtime = kvpp.KVPPRuntime.create_from_kv_cache(
                    vllm_config=config,
                    kv_cache_config=kv_cache_config,
                    static_forward_context=context,
                    kv_caches={},
                )
                runtime.prepare_forward(True)
                runtime.complete_forward()
                self.assertIsNone(runtime.scheduler)
                self.assertFalse(self.executor.submitted)
                self.assertFalse(any(hasattr(context[name].impl, "layerwise_kv_cache_hook") for name in specs))

    def test_single_tensor_binding_creates_contiguous_broadcast_buffer(self):
        main = layer_name(9)
        config = make_kvpp_config(2)
        _, specs, layers = make_attention_cache_case(False, mla_cache_layout="token_interleaved")
        specs = {main: specs[main]}
        context = config.compilation_config.static_forward_context
        context[main] = layers[main]
        context[main].impl = SimpleNamespace()
        runner = SimpleNamespace(speculator=SimpleNamespace(draft_attn_layer_names=set()))
        register_kvpp_draft_layers(config, runner, specs, is_last_pp_rank=True)
        backing = torch.full((100,), -1, dtype=torch.int8)
        # Single-tensor binding (e.g. FlashMLA unpacking a 1-element tuple).
        bound = backing[4:100].view(torch.bfloat16).view(2, 2, 1, 12)
        plan = create_kvpp_cache_allocation_plan(config, make_layer_cache_configs(specs), self.group.rank_in_group)
        runtime = kvpp.KVPPRuntime.create_from_kv_cache(
            vllm_config=config,
            kv_cache_config=apply_kvpp_kv_cache_plan(make_cache_config(specs, 2), plan),
            static_forward_context=context,
            kv_caches={main: bound},
        )
        self.assertEqual(runtime.scheduler.attention_layer_names, (main,))
        self.broadcast.reset_mock()
        runtime.prepare_forward(True)
        self.executor.run_next()
        context[main].impl.layerwise_kv_cache_hook.wait_for_layer(main)
        runtime.complete_forward()
        self.assertEqual(self.broadcast.call_count, 1)
        payload = self.broadcast.call_args.args[0]
        self.assertEqual((payload.dtype, payload.shape, payload.storage_offset()), (torch.int8, (96,), 4))
        payload.copy_(torch.arange(96, dtype=torch.int8))
        torch.testing.assert_close(bound.reshape(-1).view(torch.int8), torch.arange(96, dtype=torch.int8))
        self.assertTrue(torch.all(backing[:4] == -1))

    def test_create_from_kv_cache_requires_kvpp_allocation_plan(self):
        config = make_kvpp_config(2)
        specs = make_kvpp_specs()
        with self.assertRaisesRegex(ValueError, "KVPP requires an initialized KVPP allocation plan"):
            kvpp.KVPPRuntime.create_from_kv_cache(
                vllm_config=config,
                kv_cache_config=make_cache_config(specs, 2),
                static_forward_context=config.compilation_config.static_forward_context,
                kv_caches={},
            )

    def test_only_layerwise_store_defers_first_prefetch_until_attention(self):
        store = "AscendStoreConnector"
        other = "MooncakeConnectorV2"

        def multi(child):
            return {
                "connectors": [{"kv_connector": other}, {"kv_connector": store, "kv_connector_extra_config": child}]
            }

        enabled, disabled = {"use_layerwise": True}, {"use_layerwise": False}
        for name, extra, expected in (
            (store, {}, False),
            (store, disabled, False),
            (store, enabled, True),
            (other, enabled, False),
            ("MultiConnector", multi(None), False),
            ("MultiConnector", multi(disabled), False),
            ("MultiConnector", multi(enabled), True),
        ):
            with self.subTest(name=name, extra=extra):
                config = make_kvpp_config(2)
                config.kv_transfer_config = KVTransferConfig(
                    kv_connector=name, kv_role="kv_producer", kv_connector_extra_config=extra
                )
                main = layer_name(9)
                main_specs = {main: make_kvpp_specs()[main]}
                plan = create_kvpp_cache_allocation_plan(
                    config, make_layer_cache_configs(main_specs), self.group.rank_in_group
                )
                runtime = kvpp.KVPPRuntime.create_from_kv_cache(
                    vllm_config=config,
                    kv_cache_config=apply_kvpp_kv_cache_plan(make_cache_config(main_specs), plan),
                    static_forward_context=config.compilation_config.static_forward_context,
                    kv_caches={main: (torch.zeros(96, dtype=torch.int8),)},
                )
                runtime.prepare_forward(True)
                self.assertEqual(len(self.executor.pending), int(not expected))
                if not expected:
                    self.executor.run_next()
                    runtime.scheduler.wait_for_layer(main)
                runtime.complete_forward()

    def test_prefetch_one_layer_ahead_across_forwards(self):
        names = tuple(layer_name(i) for i in range(3))
        transport = Mock()
        transport.prefetch.side_effect = lambda name, ready, stream: self.events.append(
            ("prefetch", name, ready, stream)
        )
        scheduler = kvpp.KVPPScheduler(transport, names)
        for history in (False, True, False, True):
            scheduler.schedule_forward(history)
            for name in names:
                self.assertEqual(len(self.executor.pending), int(history))
                if history:
                    future, args = self.executor.submitted[-1]
                    self.assertFalse(future.done())
                    self.assertEqual(self.events[-1], ("ready", args[1], self.compute))
                    self.executor.run_next()
                    self.assertTrue(future.done())
                    self.assertEqual(self.events[-2:], [("device", 3), ("prefetch", name, args[1], self.transfer)])
                scheduler.wait_for_layer(name)
            scheduler.complete_forward()
            self.assertFalse(self.executor.pending)
        self.assertEqual(transport.prefetch.call_count, 6)

    def test_target_broadcasts_follow_physical_owners_and_preserve_drafts(self):
        # Non-consecutive device ranks expose confusion between group and global ranks.
        for tp, pcp, ranks, sources, draft_names in (
            (3, 1, [4, 9, 12], [4, 4, 4, 9, 9, 9, 12, 12], None),
            (
                3,
                1,
                [4, 9, 12],
                [4, 4, 4, 9, 9, 9, 12, 12],
                ("draft.layers.9.attn", "draft.layers.103.attn", "draft.cache"),
            ),
            (1, 2, [4, 9], [4] * 4 + [9] * 4, (layer_name(17),)),
            (2, 2, [4, 9, 12, 17], [4, 4, 9, 9, 12, 12, 17, 17], (layer_name(17),)),
        ):
            with self.subTest(tp=tp, pcp=pcp, drafts=draft_names):
                self.group.ranks = ranks
                if pcp == 1:
                    config, specs, drafts = make_dspark_kvpp_case(tp, draft_names=draft_names)
                else:
                    config, specs, drafts = make_kvpp_config(tp, pcp), make_kvpp_specs(), draft_names
                context = config.compilation_config.static_forward_context
                _, cache, caches = allocate_kvpp_test_cache(config, specs, self.group.rank_in_group, drafts=drafts)
                runtime = kvpp.KVPPRuntime.create_from_kv_cache(
                    vllm_config=config, kv_cache_config=cache, static_forward_context=context, kv_caches=caches
                )
                targets = tuple(layer_name(i) for i in range(9, 17))
                self.assertEqual(runtime.scheduler.attention_layer_names, targets)
                self.assertFalse(any(hasattr(context[name].impl, "layerwise_kv_cache_hook") for name in drafts))
                self.broadcast.reset_mock()
                self.broadcast.side_effect = self.receive_layer
                runtime.prepare_forward(True)
                for name, source in zip(targets, sources, strict=True):
                    self.executor.run_next()
                    context[name].impl.layerwise_kv_cache_hook.wait_for_layer(name)
                    payload = self.broadcast.call_args.args[0]
                    self.assertEqual(payload.data_ptr(), caches[name][0].data_ptr())
                    self.assertTrue(torch.all(caches[name][0] == source))
                    if name == layer_name(11):
                        for part in caches[indexer_name(11)]:
                            self.assertTrue(torch.all(part == source))
                runtime.complete_forward()
                self.assertEqual([call.kwargs["src"] for call in self.broadcast.call_args_list], sources)
                self.assertFalse(self.executor.pending)
                for name in drafts:
                    for part in caches[name]:
                        self.assertEqual(torch.count_nonzero(part).item(), 0)

    def receive_layer(self, tensor, *, src, group, async_op):
        self.assertIs(group, self.group.device_group)
        self.assertTrue(async_op)
        tensor.fill_(src)
        return self.broadcast.return_value

    def test_prefetch_failure_stops_the_pipeline(self):
        for layerwise in (False, True):
            with (
                self.subTest(layerwise=layerwise),
                patch.object(kvpp, "get_kv_transfer_group") as group,
                ThreadPoolExecutor(max_workers=1) as executor,
                patch.object(kvpp, "ThreadPoolExecutor", return_value=executor),
            ):
                error = RuntimeError("load failed" if layerwise else "broadcast failed")
                transport = Mock()
                scheduler = kvpp.KVPPScheduler(transport, ("first", "second"), layerwise=layerwise)
                if layerwise:
                    group.return_value.wait_for_layer_load_ready.side_effect = error
                else:
                    transport.prefetch.side_effect = error
                scheduler.schedule_forward(True)
                with self.assertRaises(RuntimeError) as raised:
                    scheduler.wait_for_layer("first")
                self.assertIs(raised.exception, error)
            self.assertEqual(transport.prefetch.call_count, int(not layerwise))
            self.assertEqual(group.return_value.wait_for_layer_load_ready.call_count, int(layerwise))

    def test_layerwise_broadcast_waits_for_each_load(self):
        entered, ready = threading.Event(), threading.Event()
        order = []

        def wait_for_load(name):
            entered.set()
            self.assertTrue(ready.wait(timeout=5))
            order.append(("load", name))

        connector = SimpleNamespace(wait_for_layer_load_ready=wait_for_load)
        transport = Mock()
        transport.prefetch.side_effect = lambda name, *_: order.append(("broadcast", name))
        names = tuple(layer_name(i) for i in range(3))
        with (
            patch.object(kvpp, "get_kv_transfer_group", return_value=connector),
            ThreadPoolExecutor(max_workers=1) as executor,
            patch.object(kvpp, "ThreadPoolExecutor", return_value=executor),
            ThreadPoolExecutor(max_workers=1) as attention,
        ):
            scheduler = kvpp.KVPPScheduler(transport, names, layerwise=True)
            for history in (True, False, True):
                entered.clear()
                ready.clear()
                order.clear()
                scheduler.schedule_forward(history)
                first = attention.submit(scheduler.wait_for_layer, names[0])
                try:
                    if history:
                        self.assertTrue(entered.wait(timeout=5))
                        self.assertFalse(first.done())
                        self.assertFalse(order)
                finally:
                    ready.set()
                first.result(timeout=5)
                for name in names[1:]:
                    scheduler.wait_for_layer(name)
                scheduler.complete_forward()
                self.assertEqual(
                    order, [(op, name) for name in names for op in ("load", "broadcast")] if history else []
                )

    def test_wait_for_layer_clears_failed_future_and_complete_forward_drains_inflight(self):
        started = threading.Event()
        release = threading.Event()
        calls: list[str] = []

        def flaky_prefetch(name, *_):
            calls.append(name)
            if len(calls) == 1:
                raise RuntimeError("transient layer0 prefetch error")
            if name == "layer1":
                started.set()
                self.assertTrue(release.wait(timeout=5))

        transport = Mock()
        transport.prefetch.side_effect = flaky_prefetch
        connector = SimpleNamespace(wait_for_layer_load_ready=lambda _: None)
        with (
            patch.object(kvpp, "get_kv_transfer_group", return_value=connector),
            ThreadPoolExecutor(max_workers=1) as executor,
            patch.object(kvpp, "ThreadPoolExecutor", return_value=executor),
        ):
            scheduler = kvpp.KVPPScheduler(transport, ("layer0", "layer1"), layerwise=True)
            scheduler.schedule_forward(True)
            with self.assertRaisesRegex(RuntimeError, "transient layer0 prefetch error"):
                scheduler.wait_for_layer("layer0")
            self.assertIsNone(scheduler._prefetch_future)

            # Next step must not replay the stale failed future.
            scheduler.complete_forward()
            scheduler.schedule_forward(True)
            scheduler.wait_for_layer("layer0")
            # layer1 prefetch is now in flight; complete_forward must drain and clear it.
            self.assertTrue(started.wait(timeout=5))
            t = threading.Thread(target=scheduler.complete_forward)
            t.start()
            release.set()
            t.join(timeout=5)
            self.assertFalse(t.is_alive())
            self.assertIsNone(scheduler._prefetch_future)
            self.assertFalse(scheduler._has_history)
            self.assertEqual(scheduler._next_attention_layer_index, 0)

    def test_wait_for_layer_returns_early_when_attention_layer_names_empty(self):
        for layerwise in (False, True):
            with (
                self.subTest(layerwise=layerwise),
                patch.object(kvpp, "get_kv_transfer_group") as group,
                ThreadPoolExecutor(max_workers=1) as executor,
                patch.object(kvpp, "ThreadPoolExecutor", return_value=executor),
            ):
                transport = Mock()
                scheduler = kvpp.KVPPScheduler(transport, (), layerwise=layerwise)
                scheduler.schedule_forward(True)
                scheduler.wait_for_layer("layer0")
                scheduler.complete_forward()
                self.assertIsNone(scheduler._prefetch_future)
                transport.prefetch.assert_not_called()
                group.return_value.wait_for_layer_load_ready.assert_not_called()
