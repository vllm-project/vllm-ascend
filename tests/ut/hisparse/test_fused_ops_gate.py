# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""The fused HiSparse decode decides on its own whether a vLLM config and its layers can take it."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.hisparse import fused_ops
from vllm_ascend.hisparse.fused_runner import _hook_plan
from vllm_ascend.hisparse.worker import AscendHiSparseConnectorWorker
from vllm_ascend.worker.v2.model_states.default import AscendModelState

HISPARSE = {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"}
MOONCAKE = {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer"}
MULTI = {
    "kv_connector": "MultiConnector",
    "kv_role": "kv_consumer",
    "kv_connector_extra_config": {"connectors": [HISPARSE, MOONCAKE]},
}
# The devices that have the fused kernels, each with the QLIH dtype of its indexer.
DEVICES = [(AscendDeviceType.A3, "int8"), (AscendDeviceType.A5, "fp8")]
KEEPS_TOPK = SimpleNamespace(num_speculative_tokens=3)
# What an MTP draft model declares when its layers reuse the target's TopK indices.
SHARES_TOPK = SimpleNamespace(
    num_speculative_tokens=3,
    method="mtp",
    draft_model_config=SimpleNamespace(hf_config=SimpleNamespace(index_share_for_mtp_iteration=True)),
)
# Stands in for the forward context a plan is primed with.
CTX = object()


def _config(dtype="int8", connector=None, **overrides):
    """A vLLM config the fused decode supports, with `overrides` replacing top-level fields."""
    fields = dict(
        attention_config=SimpleNamespace(hisparse_config={}, indexer_kv_dtype=dtype),
        cache_config=SimpleNamespace(cache_dtype=dtype, block_size=128),
        kv_transfer_config=KVTransferConfig(**(connector if connector is not None else HISPARSE)),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1
        ),
        speculative_config=KEEPS_TOPK,
    )
    return SimpleNamespace(**(fields | overrides))


def _unfit_configs(dtype):
    """Overrides of a supported config that it cannot serve, each with what the reason must say."""
    other = "fp8" if dtype == "int8" else "int8"
    parallel = SimpleNamespace(
        prefill_context_parallel_size=2, decode_context_parallel_size=1, pipeline_parallel_size=1
    )
    other_connector = KVTransferConfig(kv_connector="SharedStorageConnector", kv_role="kv_consumer")
    return [
        (dict(attention_config=SimpleNamespace(hisparse_config=None)), "HiSparse"),
        (dict(kv_transfer_config=None), "HiSparseConnector"),
        (dict(kv_transfer_config=other_connector), "HiSparseConnector"),
        (dict(parallel_config=parallel), "PCP=DCP=PP=1"),
        (dict(cache_config=SimpleNamespace(cache_dtype=other, block_size=128)), "kv cache and indexer KV dtype"),
        (dict(attention_config=SimpleNamespace(hisparse_config={}, indexer_kv_dtype=other)), "kv cache and indexer KV"),
        (dict(cache_config=SimpleNamespace(cache_dtype=dtype, block_size=16)), "block_size 128"),
        (dict(speculative_config=SimpleNamespace(num_speculative_tokens=14)), "at most 13 speculative tokens"),
    ]


def _impl(**overrides):
    """What an SFA layer the fused kernels fit holds, without building a model around it."""
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8, impl.topk, impl.qk_rope_head_dim = True, 2048, 64
    for name, value in overrides.items():
        setattr(impl, name, value)
    return impl


def _layer(impl=None, *, draft=False):
    """A HiSparse layer around `impl`, a fitting one unless given."""
    return SimpleNamespace(
        hisparse_cache=SimpleNamespace(), impl=_impl() if impl is None else impl, is_draft_layer=draft
    )


def _fused_enabled(layers):
    """What the HiSparse SFA layers among `layers` were left with."""
    return [layer.impl._fused_enabled for layer in layers.values() if isinstance(layer.impl, AscendHiSparseImpl)]


def _model_state(config):
    """An AscendModelState without a model, holding only what the fused decode's hooks touch."""
    state = AscendModelState.__new__(AscendModelState)
    state.vllm_config, state.model = config, None
    state.mm_prefix_ranges = state.rope_state = state.prompt_embeds_state = None
    state._hisparse_new_rows = []
    return state


# Layers a worker builds that the kernels do not all fit: the speculative config, the layers, and
# what keeps every one of them on upstream's decode.
UNFIT_LAYERS = [
    (SHARES_TOPK, {"target": _layer(), "other": _layer(SimpleNamespace())}, "an Ascend HiSparse SFA layer"),
    (SHARES_TOPK, {"target": _layer(_impl(enable_sparse_sfa_c8=False))}, "a C8 sparse SFA layer"),
    (SHARES_TOPK, {"target": _layer(_impl(topk=1024))}, "TopK 2048"),
    (SHARES_TOPK, {"target": _layer(_impl(qk_rope_head_dim=32))}, "qk_rope_head_dim 64"),
    (KEEPS_TOPK, {"target": _layer(), "draft": _layer(draft=True)}, "a draft model that shares its TopK indices"),
    (SHARES_TOPK, {"draft": _layer(draft=True), "draft.1": _layer(draft=True)}, "one HiSparse draft layer"),
]


class FusedOpsGateTest(unittest.TestCase):
    def setUp(self):
        # The decision is memoized per worker: start every test with it unsettled and leave it so.
        fused_ops._decode_reason = fused_ops._UNRESOLVED
        self.addCleanup(setattr, fused_ops, "_decode_reason", fused_ops._UNRESOLVED)

    def test_supported_config_and_layers_take_the_fused_decode(self):
        # vLLM hands each sub-connector of a MultiConnector a config that lists only itself.
        layers = {"target": _layer(), "draft": _layer(draft=True)}
        for device, dtype in DEVICES:
            profile = get_hardware_profile(device)
            with patch.object(fused_ops, "get_current_hardware_profile", return_value=profile):
                for connector in (HISPARSE, MULTI, MOONCAKE):
                    config = _config(dtype, connector, speculative_config=SHARES_TOPK)
                    with self.subTest(device=device, connector=connector["kv_connector"]):
                        self.assertIsNone(fused_ops.resolve_fused_decode(config, layers))
                        self.assertTrue(fused_ops.fused_decode_enabled())
                        self.assertEqual(_fused_enabled(layers), [True, True])

        # The model state binds it once the KV cache exists, and drives it for every step.
        without = dict(attention_config=SimpleNamespace(hisparse_config=None))
        with patch("vllm_ascend.hisparse.fused_runner.bind_fused_hisparse_decode") as bind:
            _model_state(_config(dtype, **without)).initialize_kv_cache(None, ())
            bind.assert_not_called()
            state = _model_state(_config(dtype))
            state.initialize_kv_cache(None, ())
            bind.assert_called_once_with(state, set())
            fused = state.hisparse_fused_decode
            self.assertIs(fused, bind.return_value)
        fused.plan_pipeline.finish.side_effect = RuntimeError("undrained")
        state.add_request(3, None)
        state.add_request(5, None)
        state.apply_staged_writes()
        state.apply_staged_writes()
        fused.invalidate_new_requests.assert_called_once_with([3, 5])
        with patch.object(DefaultModelState, "prepare_inputs", return_value={}):
            state.prepare_inputs(SimpleNamespace(is_dummy=True), None)
            state.prepare_inputs(SimpleNamespace(is_dummy=False), None)
        fused.prepare_dummy.assert_called_once_with()
        state.device_metadata = SimpleNamespace(finish=Mock())
        with self.assertRaises(RuntimeError):
            state.finish_execution(failed=True)
        fused.plan_pipeline.finish.assert_called_once_with(failed=True)
        state.device_metadata.finish.assert_called_once_with()

        # Nothing wraps the models under graphs: their own forwards start and drain the plan.
        plan = SimpleNamespace(draft=None, prime=Mock(), finish=Mock())
        order = Mock()
        order.attach_mock(plan.prime, "prime")
        order.attach_mock(plan.finish, "finish")
        fused.plan_pipeline = plan
        model = torch.nn.Identity()
        _hook_plan(model, state)
        _hook_plan(model, state)  # Every KV layout binds again; the hooks must not pile up.
        draft_model = torch.nn.Identity()
        _hook_plan(draft_model, state, draft=True)
        plan.draft = SimpleNamespace(prime=Mock(), finish=Mock())
        with patch("vllm_ascend.hisparse.fused_runner.get_forward_context", return_value=CTX):
            model(torch.zeros(1))
            draft_model(torch.zeros(1))
            with patch.object(model, "forward", side_effect=RuntimeError("boom")), self.assertRaises(RuntimeError):
                model(torch.zeros(1))
        self.assertEqual(
            order.mock_calls,
            [call.prime(CTX), call.finish(failed=False), call.prime(CTX), call.finish(failed=True)],
        )
        self.assertEqual(plan.draft.prime.call_args_list, [call(CTX)])
        self.assertEqual(plan.draft.finish.call_args_list, [call(failed=False)])
        state.hisparse_fused_decode = None
        model(torch.zeros(1))
        self.assertEqual(len(order.mock_calls), 4)

        # Core resets the connector once the graphs are captured; that drops their dummy history.
        worker = AscendHiSparseConnectorWorker.__new__(AscendHiSparseConnectorWorker)
        worker.leader_runtimes = [
            SimpleNamespace(cache_ops=None),
            SimpleNamespace(cache_ops=SimpleNamespace(fused=None)),
            SimpleNamespace(cache_ops=SimpleNamespace(fused=SimpleNamespace(qlih_fe=None))),
            SimpleNamespace(cache_ops=SimpleNamespace(fused=SimpleNamespace(qlih_fe=Mock()))),
        ]
        with patch.object(HiSparseConnectorWorker, "reset_hot_state") as reset:
            worker.reset_hot_state()
        reset.assert_called_once_with()
        worker.leader_runtimes[-1].cache_ops.fused.qlih_fe.invalidate.assert_called_once_with()

    def test_what_does_not_fit_keeps_upstreams_decode(self):
        for device, dtype in DEVICES:
            profile = get_hardware_profile(device)
            with patch.object(fused_ops, "get_current_hardware_profile", return_value=profile):
                for overrides, reason in _unfit_configs(dtype):
                    with self.subTest(device=device, field=next(iter(overrides))):
                        self.assertIn(reason, fused_ops.fused_ops_unsupported_reason(_config(dtype, **overrides)))
                for speculative, layers, reason in UNFIT_LAYERS:
                    with self.subTest(device=device, reason=reason):
                        config = _config(dtype, speculative_config=speculative)
                        self.assertEqual(fused_ops.resolve_fused_decode(config, layers), reason)
                        self.assertFalse(fused_ops.fused_decode_enabled())
                        self.assertFalse(any(_fused_enabled(layers)))

        # A device without the fused kernels keeps the default path whatever the config says.
        profile = get_hardware_profile(AscendDeviceType.A2)
        with patch.object(fused_ops, "get_current_hardware_profile", return_value=profile):
            self.assertIn("an A3 or A5 device", fused_ops.fused_ops_unsupported_reason(_config()))
